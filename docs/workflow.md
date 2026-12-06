# Grounded-answer workflow (LangGraph)

`src/assistant/workflow.py` answers a question **only** when sufficient, authorized, verifiable
evidence exists. It reuses the existing retrieval stack; it adds control flow, not new retrieval.

```
validate_request -> retrieve -> evaluate_evidence -> generate_answer -> validate_citations -> complete
                       ^               |                    ^                   |
                       +- rewrite_query+ (once)             +--- (once) --------+
Any node may instead end in `refuse` (standardized refusal) or `fail` (controlled error).
```

| Node                | What it does                                                                                           |
| ------------------- | ------------------------------------------------------------------------------------------------------ |
| `validate_request`  | Requires a server-issued `AuthContext`; validates and normalizes the question.                         |
| `retrieve`          | `EvidenceRetriever`: authorization filter inside the vector query, dedup, cross-encoder rerank.        |
| `evaluate_evidence` | Deterministic sufficiency decision (`EVIDENCE_FOUND` and at least one item).                           |
| `rewrite_query`     | One model rewrite; the output is untrusted and re-validated like any query.                            |
| `generate_answer`   | Model sees only the authorized evidence passages (never tools, never other documents).                 |
| `validate_citations`| Every `[N]` must be one of the N passages retrieved for this request; at least one is required.        |

Authorization and reranking are one component (`EvidenceRetriever`), so the reranker can only ever
see candidates that already passed the authorization filter. Evidence is re-checked against the
central policy before it reaches the model; a violation is a controlled error, not a silent drop.

## Bounds (why it always terminates)

- Query rewrites: at most **1** (`MAX_QUERY_REWRITES`). The counter is incremented before the call.
- Answer generations: at most **2** (`MAX_ANSWER_ATTEMPTS`): one regeneration after invalid citations.
  Citation retries never re-run retrieval.
- Model calls per request: at most 3. Retrieval runs at most twice.
- The only loops are those two bounded ones; `RECURSION_LIMIT` is a backstop for future bugs.

## Outcomes

| Status     | When                                                         | `reason`                                                                                  | HTTP (service) |
| ---------- | ------------------------------------------------------------ | ----------------------------------------------------------------------------------------- | -------------- |
| `answered` | Evidence sufficient and citations valid                      | -                                                                                         | 200            |
| `refused`  | Insufficient evidence after the retry; ambiguous question; bad request; untrusted context; citations invalid twice | `insufficient_evidence`, `ambiguous_query`, `invalid_request`, `unauthorized`, `citation_validation_failed` | 200 |
| `error`    | Retrieval backend/filter failure, generation failure, unexpected exception | `retrieval_failed`, `generation_failed`, `internal_error` (logged, never sent to clients) | 500 generic   |

Refusals use fixed messages and never reveal whether restricted documents exist.

## Citation convention

The model receives passages in a fixed order and cites them as `[1]`, `[2]`, `[1, 2]`. The service
response lists each validated citation with `document_id`, `title`, `version` and `section_id`.
Model-proposed tool calls are not executed on this path.

## Using it

```python
workflow = GroundedAnswerWorkflow(evidence_retriever, model)       # model: AssistantModel
service = KnowledgeAssistantService(..., workflow=workflow)         # opt-in; default unchanged
```

Without `workflow=`, `KnowledgeAssistantService` behaves exactly as before.

## Operational notes

- State (including `AuthContext` and document text) stays in-process: no checkpointer is used.
  Do not enable LangSmith tracing (`LANGSMITH_TRACING`) for this graph, as it would export
  document text.
- Evidence sufficiency currently relies on the retrieval thresholds (`RETRIEVAL_MIN_SIMILARITY`,
  `RERANK_MIN_SCORE`). Tune them with `scripts/run_retrieval_eval.py`.
- Citation validation is structural (a citation points at real retrieved evidence). It does not
  prove the cited passage semantically supports the claim; that needs an entailment check.
