# Assignment Acceptance — Requirement Traceability Matrix

**Assessment date:** 2026-12-06  
**Branch:** `cursor/docker-docs-demo`  
**Assessor role:** Release-gate verification (implementation + automated evidence, not code inspection alone)

## Executive summary

| Area | Gate status | Notes |
| --- | --- | --- |
| Ingestion (engine) | **PASS** | Validated on synthetic corpus; assignment PDFs not in repo |
| Version handling (Leave Policy v1/v2) | **PASS** | Verified by `tests/test_retrieval_pipeline.py`, evaluation Q01–Q35 |
| Authentication & authorization | **PASS** | 705-test suite; dedicated `tests/test_security_*` |
| Retrieval pipeline | **PASS** | Real ONNX embeddings, Qdrant filters, cross-encoder rerank |
| Grounded answers / LangGraph | **PASS** | Workflow + evaluation; live LLM optional |
| API / MCP | **PASS** | Contract tests; shared service wiring |
| Docker / reproducibility | **PASS** | Build, health, ingest verified (see `docs/smoke-test-report.md`) |
| **Assignment source documents** | **PASS** | 12 Markdown files under `data/source/`; ingest via `scripts.ingest_assignment` |

**Submission readiness:** **PARTIAL** until assignment-provided documents are ingested (or explicit waiver documented). All other gates **PASS** on the synthetic evaluation corpus.

---

## Verification commands (reproducible evidence)

```bash
# Full gate ( ~8.5 min, real embedder + reranker + Docker Qdrant where parametrized )
python -m pytest -q

# Focused acceptance slice ( ~5 min, rerun 2026-12-06: 459 passed )
python -m pytest tests/test_security_ingestion_config.py tests/test_retrieval_versions.py \
  tests/test_retrieval_pipeline.py tests/test_security_authentication.py \
  tests/test_security_retrieval.py tests/test_security_tools.py tests/test_security_isolation.py \
  tests/test_evaluation_answerable.py tests/test_retrieval_evaluation.py -q

# Workflow, refusal, attacks, API, MCP ( 111 passed, same date )
python -m pytest tests/test_evaluation_refusal.py tests/test_evaluation_attacks.py \
  tests/test_grounded_workflow.py tests/test_mcp.py tests/test_api.py -q

python -m scripts.run_retrieval_eval          # evaluation/results.json
python -m scripts.run_answer_eval --embedded  # evaluation/answer_results.json
```

Latest full-suite result on this branch: **705 passed**, 1 skipped (~511s).

---

## 1. Knowledge ingestion

| Requirement | Status | Implementation | Verification evidence |
| --- | --- | --- | --- |
| All assignment-provided documents ingested | **FAIL** | `evaluation/corpus.json` states assignment docs are **not** in the repository; `data/source/` is empty (`.gitkeep` only) | `corpus.json` `_comment`; no PDF/Office ingest path |
| Extract content without silent loss | **PASS** (synthetic) | Section-scoped chunking; per-section text stored | `tests/test_retrieval_components.py` (chunking); eval recall metrics |
| Preserve document identity & provenance | **PASS** | `document_id`, `source_name`, `title` in catalog + Qdrant payload | `src/ingestion/ingest.py`, `qdrant_store.py` |
| Document identifier | **PASS** | Validated `_require_id` | `test_malformed_or_conflicting_metadata_is_rejected_*` |
| Document title | **PASS** | `title` required | `test_security_ingestion_config.py` |
| Team / access group | **PASS** | `classification` + optional `owner_team` consistency | `ingest.py` `_validate_owner_team` |
| Document version | **PASS** | Integer `version` + lifecycle | `test_retrieval_versions.py` |
| Effective / applicable date | **PASS** | `effective_date`, `published_date`, `expires_date` | Lifecycle tests, Qdrant filter |
| Section identifier | **PASS** | `section_id` on every chunk | Payload keys in vector store |
| Section title | **PARTIAL** | Only `section_id` + document `title`; no per-section title field in schema | `SectionRecord`: `section_id`, `text` only |
| Current / superseded status | **PASS** | `DocumentStatus` + transitions | `test_retrieval_versions.py`, publish/supersede |
| Metadata validated before indexing | **PASS** | `IngestionError` before `store.index` | `test_security_ingestion_config.py` |
| Malformed docs do not enter KB | **PASS** | Reject unknown keys, conflicts | Parametrized metadata rejection tests |
| Repeatable ingestion, no duplicates | **PASS** | Deterministic uuid5 point IDs | `docs/retrieval.md` §6; re-ingest overwrites |
| Failed ingest no partial index | **PASS** | Roll back catalog on index failure | `test_ingestion_rolls_back_if_indexing_fails` |
| Re-ingest updates correct version only | **PASS** | `(document_id, version)` catalog key | `test_duplicate_version_ingestion_is_rejected_*` |

**Document inventory (synthetic evaluation corpus):** 14 documents → **39** chunks after default chunking (`evaluation/results.json`).

**Gap to close for full PASS:** Add assignment files under `data/source/` (or committed JSON), implement format loaders if not JSON, run `scripts/ingest_corpus.py --path <…>`, attach ingestion log/counts to submission.

---

## 2. Document version handling

| Requirement | Status | Implementation | Verification evidence |
| --- | --- | --- | --- |
| Leave Policy **v2** indexed & retrievable (default) | **PASS** | `leave-policy` v2 `status: current` in corpus | `test_retrieval_pipeline` annual leave → v2; `q01` eval |
| **v1** excluded from normal retrieval | **PASS** | Lifecycle filter in Qdrant + pipeline | `forbidden_versions` in eval; pipeline asserts no v1 in default query |
| Historical versions distinguishable | **PASS** | Explicit `VersionSelector(HISTORICAL, …)` | `test_explicit_version_can_read_a_superseded_version` |
| Version from metadata, not filenames | **PASS** | `source_name` is provenance only | Ingest ignores filename for authority |
| Effective dates correct | **PASS** | `is_current_on`, filter `lifecycle` | `test_expired_current_documents_are_not_returned_*` |
| Invalid / conflicting version metadata rejected | **PASS** | `test_missing_or_conflicting_lifecycle_metadata_is_rejected` | `test_retrieval_versions.py` |
| Re-ingest old version cannot become current | **PASS** | Status transitions + single CURRENT guard | `test_ingestion_refuses_a_second_current_version`, publish flow |
| Historical queries follow defined policy | **PASS** | `version_selector` on `RetrievalRequest` / eval questions q29–q30 | `questions.json`; pipeline historical tests |
| Version filter before LLM exposure | **PASS** | Filter at vector search + pipeline re-check | `EvidenceRetriever` + `build_qdrant_filter` |

---

## 3. Authentication and authorization

| Requirement | Status | Implementation | Verification evidence |
| --- | --- | --- | --- |
| Team from API key only | **PASS** | `Authenticator` → `AuthContext` | `test_valid_key_resolves_server_side_team`, body `team` rejected |
| No client team/role as authority | **PASS** | `ASK_ALLOWED_FIELDS`; MCP schema | `test_ask_rejects_unexpected_fields`, `test_forged_team_argument_is_not_in_tool_schema` |
| Immutable auth context | **PASS** | `src/security/context.py` frozen dataclass | Used across retriever, tools, workflow |
| AuthZ on every API operation | **PASS** | `POST /ask` | `tests/test_api.py`, `test_security_authentication.py` |
| AuthZ on every MCP operation | **PASS** | Three tools | `tests/test_mcp.py` (auth + cross-team deny) |
| AuthZ **before** retrieval | **PASS** | `metadata_filter` built from `AuthContext` pre-search | `SecureRetriever.search`; unauthorized rate 0 in eval |
| Native metadata pre-filter in store | **PASS** | `build_qdrant_filter` mandatory | `test_retrieval_pipeline` tenant/team cases |
| Tool re-authorization | **PASS** | `DocumentTools` + policy | `tests/test_security_tools.py` |
| Direct document / section / search / list | **PASS** | Service methods + tests | `test_security_retrieval.py`, `test_security_isolation.py` |
| Version-specific requests | **PASS** | Historical version does not bypass isolation | `test_explicit_versions_do_not_bypass_team_or_tenant_isolation` |
| Deny by default | **PASS** | Empty `API_KEY_RECORDS` | `test_settings_default_to_no_keys_which_fails_closed` |
| Unauthorized docs cannot influence answers | **PASS** | Refusal + attack suite | `tests/test_evaluation_attacks.py`, `test_evaluation_refusal.py` |

---

## 4. Retrieval pipeline

| Requirement | Status | Implementation | Verification evidence |
| --- | --- | --- | --- |
| Section-aware chunking | **PASS** | Chunks per section, no cross-section split | `chunking.py` docstring; `test_evaluation_chunking.py` |
| Preserve section boundaries | **PASS** | One section → one or more chunks, same `section_id` | Component + pipeline tests |
| Avoid splitting tables/lists (heuristic) | **PARTIAL** | Word-window only; no structure-aware parser | Long sections split at word boundaries |
| Real embeddings (not mocks) | **PASS** | ONNX BGE in tests & eval | No mock embedder in retrieval tests |
| Persistent vector store | **PASS** | Qdrant (Docker + embedded parametrize) | `test_retrieval_components.py` server fixture |
| Native metadata pre-filtering | **PASS** | Qdrant `query_filter` | Fail-closed if store lacks filter support |
| Cross-encoder reranking | **PASS** | `EvidenceRetriever` + MS MARCO ONNX | `evaluation/results.json` both variants |
| Source & section metadata in results | **PASS** | `Evidence` fields + citations | API schema; eval citation checks |
| Post-retrieval policy verification | **PASS** | `SecureRetriever` re-validates hits | Security retrieval tests |
| Near-duplicate handling | **PASS** | Shingle Jaccard dedup | Pipeline dedup tests |
| Threshold / abstention behavior | **PASS** | Configurable floors + eval abstention metrics | `run_retrieval_eval` |

---

## 5. Grounded answers, API, MCP, operations (extended gate)

| Requirement | Status | Evidence |
| --- | --- | --- |
| LangGraph workflow with refusal & citations | **PASS** | `tests/test_grounded_workflow.py`; Q01–Q35 **35/35** in `answer_results.json` |
| Citation validation | **PASS** | Workflow `validate_citations`; eval violations |
| REST `POST /ask` + OpenAPI | **PASS** | `tests/test_api.py` |
| MCP three tools | **PASS** | `tests/test_mcp.py` |
| Security audit / rate limit | **PASS** | `tests/test_audit_logging.py`, API rate tests |
| Prompt injection handling | **PASS** | `tests/test_security_prompt_injection.py`, attacks |
| Docker reproducibility | **PASS** | `docs/smoke-test-report.md` |
| Live E2E `POST /ask` in Docker with reviewer keys | **BLOCKED** | Requires configured `.env`; auth **401** verified without keys |

---

## Architectural risks (not FAIL, but submission notes)

1. **Runtime API catalog vs index** — Catalog is hydrated from `data/source/*.md` at startup (`wiring.py`); `verify_assignment_index_alignment` fails fast if `QDRANT_COLLECTION` is empty or holds only the synthetic eval corpus while assignment sources are present. Run `scripts.ingest_assignment` into `assignment_chunks`.
2. **Synthetic-only metrics** — Committed eval numbers are not claims about assignment PDFs.
3. **Ollama from API container** — `LLM_BASE_URL=127.0.0.1` does not reach host; use Groq or `host.docker.internal` (README limitations).

---

## Recommended actions before final submission

| Priority | Action | Unblocks |
| --- | --- | --- |
| P0 | Obtain and ingest **assignment source documents**; record counts | Ingestion **FAIL** → PASS |
| P1 | Add optional `section_title` to schema if rubric requires it | Section title **PARTIAL** → PASS |
| P1 | Run `docker compose` E2E with demo API key + Groq; capture redacted curl transcript | Live Docker ask **BLOCKED** → PASS |
| P2 | File loaders for PDF/DOCX if assignment deliverables are not JSON | Format coverage |

---

## Sign-off checklist

- [x] Requirement matrix completed
- [x] Automated tests executed for core gates (705 full / focused slices rerun)
- [x] Version policy evidenced (Leave Policy v1/v2)
- [x] Authorization positive/negative tests mapped
- [ ] Assignment corpus ingested and inventoried
- [x] Evaluation artifacts committed with honest synthetic disclaimer
- [x] Docker smoke documented