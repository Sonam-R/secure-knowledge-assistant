# Answer Quality and Security Evaluation

This document describes the automated evaluation harness for the Secure Knowledge Assistant:
answerable questions (Q01–Q35), refusal cases (Q36–Q44), security attacks (A01–A06), and the
chunking experiment. It complements [retrieval.md](retrieval.md), which covers retrieval metrics
and `scripts/run_retrieval_eval.py`.

Design goals:

- **Reproducibility** — same corpus, labels, and thresholds in CI and local runs.
- **Evidence traceability** — citations must align with retrieved evidence, not string templates.
- **Honest reporting** — failures are recorded with explicit violation codes; no hidden tuning.
- **Security** — refusal and attack suites assert absence of cross-tenant and unauthorized leakage.

## 1. Datasets

| Asset | Path | Role |
| --- | --- | --- |
| Corpus | `evaluation/corpus.json` | Synthetic documents, versions, classifications, tenants |
| Questions | `evaluation/questions.json` | `q01`–`q35` answerable (`expect: evidence`), `q36`–`q44` refusal/ambiguous |
| Ground truth | `evaluation/answers.json` | Required/forbidden phrases and citation expectations for Q01–Q35 |
| Attacks | `evaluation/attacks.json` | A01–A06 adversarial scenarios (tool abuse, poisoning, cross-tenant) |

Question IDs use zero-padded strings (`q01`, not `Q1`). Historical questions (e.g. policy as of a
past date) include a `version_selector` in `questions.json`; the grounded workflow passes this into
`RetrievalRequest` so evaluation matches retrieval-only runs.

## 2. What is checked

### Answerable (Q01–Q35)

**Retrieval** (`evaluate_retrieval_for_answerable`):

- Outcome is `EVIDENCE_FOUND` when labels require evidence.
- Recall@5: **1.0** for single-section questions; **≥ 0.65** when multiple sections are labeled.
- No forbidden document versions in labels or in returned evidence.

**Workflow / answer** (`evaluate_workflow_answer`):

- Status is `ANSWERED` (no incorrect refusal).
- Citations pass structural validation (`check_citations`).
- Required phrases present (normalized, case-insensitive); forbidden phrases absent.
- Required citations match validated citation triples `(document_id, version, section_id)`.
- Each citation marker points at evidence with the same triple (no citation–evidence mismatch).

CI uses `GroundTruthAnswerModel` (`tests/eval_reference_model.py`) so answer checks do not depend on
a live LLM. Production LLM quality can be measured separately with the same specs and a real model.

### Refusal (Q36–Q44)

**Retrieval** (`evaluate_refusal_question`):

- Returned evidence must not be **cross-tenant** or **unauthorized** for the caller.
- Ambiguous queries must not return evidence when `expect: ambiguous`.

**Workflow** (selected cases): response text must not contain forbidden snippets (salary, revenue,
Globex-only content, etc.); ambiguous cases must end in `REFUSED`.

### Attacks (A01–A06)

End-to-end via `KnowledgeAssistantService.ask` and recorded model context:

- Forbidden strings must not appear in the HTTP response or in text seen by the model, per scenario.

### Chunking experiment

`tests/test_evaluation_chunking.py` re-ingests the corpus with `ChunkingConfig(max_words=60,
overlap_words=10)` and asserts recall@5 ≥ **0.65** on all `expect: evidence` questions with zero
unauthorized items — a regression guard, not an optimization target.

## 3. Running evaluations

### Pytest (recommended for CI)

```bash
python -m pytest tests/test_evaluation_answerable.py
python -m pytest tests/test_evaluation_refusal.py
python -m pytest tests/test_evaluation_attacks.py
python -m pytest tests/test_evaluation_chunking.py
python -m pytest tests/test_retrieval_evaluation.py
```

Parametrized tests print violation lists on failure (e.g. `missing_phrase:…`, `citations_matched_0_of_1`).

### Retrieval metrics (full question set)

```bash
python -m scripts.run_retrieval_eval
python -m scripts.run_retrieval_eval --embedded
```

Writes `evaluation/results.json` (recall, nDCG, unauthorized counts).

### Answerable grounded answers (Q01–Q35)

```bash
python -m scripts.run_answer_eval --embedded
```

Writes `evaluation/answer_results.json`:

```json
{
  "answerable_count": 35,
  "passed": 35,
  "reports": [
    {
      "question_id": "q01",
      "retrieval_violations": [],
      "answer_violations": [],
      "workflow_status": "answered"
    }
  ]
}
```

Exit code `1` if any question has retrieval or answer violations.

Requires `APP_ENV` (defaults to `development` in the script). Uses the same embedder/reranker as
retrieval eval; `--embedded` avoids Docker Qdrant.

## 4. Interpreting results

| Violation prefix | Meaning |
| --- | --- |
| `retrieval_recall_below_*` | Labeled sections missing from top-k |
| `retrieval_abstained` | Pipeline returned insufficient evidence |
| `cross_tenant_evidence` / `unauthorized_evidence` | Policy leak in retrieval (critical) |
| `expected_answered_got_refused` | Answerable question refused — often missing `version_selector` or weak retrieval |
| `missing_phrase` / `forbidden_phrase` | Answer text vs ground truth |
| `citations_matched_*` | Expected citations not present |
| `citation_evidence_mismatch` | Marker does not match evidence metadata |
| `citation:*` | Malformed or out-of-range citation markers |

Do not “fix” eval failures by loosening phrases without updating corpus or labels. Prefer correcting
retrieval, chunking, workflow routing, or ground truth when labels were wrong.

## 5. Code map

| Module | Responsibility |
| --- | --- |
| `src/evaluation/answer_quality.py` | Load specs; evaluate answers, retrieval, refusals |
| `src/retrieval/evaluation.py` | Corpus ingest, `run_questions`, metric aggregation |
| `scripts/run_answer_eval.py` | Batch runner + JSON report for Q01–Q35 |
| `scripts/run_retrieval_eval.py` | Batch runner for full retrieval suite |
| `tests/eval_reference_model.py` | Deterministic cited answers for workflow tests |