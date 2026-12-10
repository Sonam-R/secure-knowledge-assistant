# Assignment acceptance — requirement traceability

**Assessment date:** 2026-12-09  
**Canonical assignment scores:** [assignment-test-results.md](assignment-test-results.md) (**97/97** on real corpus)  
**Compliance summary:** [assignment-compliance-audit.md](assignment-compliance-audit.md)

---

## Executive summary

| Area | Gate | Notes |
| --- | --- | --- |
| Assignment source documents (12 MD) | **PASS** | `backend/data/source/`; 243 chunks in `assignment_chunks` |
| Official Q01–Q44 + A01–A06 | **PASS** | Ground-truth harness; not synthetic `corpus.json` |
| Ingestion engine | **PASS** | Markdown front matter, versioning, deterministic point IDs |
| Authentication & authorization | **PASS** | `tests/test_security_*` + assignment attacks |
| Retrieval pipeline | **PASS** | ONNX embeddings, Qdrant filters, cross-encoder rerank |
| Grounded answers / LangGraph | **PASS** | Workflow tests + assignment workflow parametrization |
| API / MCP | **PASS** | Shared `KnowledgeAssistantService`; MCP contract tests |
| Handbook chunking experiment | **PASS** | `scripts/run_handbook_chunking_experiment.py` |
| Docker / reproducibility | **PASS** | `docs/smoke-test-report.md` |
| Live LLM (Groq/Ollama) batch accuracy | **OUT OF SCOPE** | Optional demo; CI uses `GroundTruthAnswerModel` |

**Submission readiness:** **READY** — attach assignment-test-results; disclaim live LLM batch metrics.

---

## Verification commands

```bash
cd backend
source .venv/bin/activate

# Canonical assignment gate (~70s)
python -m pytest tests/test_assignment_evaluation.py tests/test_assignment_office_hours_injection.py -v

# Security + API + MCP slice
python -m pytest tests/test_security_authentication.py tests/test_security_retrieval.py \
  tests/test_security_tools.py tests/test_security_isolation.py tests/test_mcp.py tests/test_api.py -q

# Full regression
python -m pytest -q

# Assignment retrieval probes on live collection
python -m scripts.validate_assignment_retrieval --collection assignment_chunks

# Synthetic dev eval (NOT assignment acceptance)
python -m scripts.run_answer_eval --embedded
```

---

## 1. Knowledge ingestion

| Requirement | Status | Implementation | Verification |
| --- | --- | --- | --- |
| All 12 assignment Markdown sources ingested | **PASS** | `scripts/ingest_assignment.py`, `markdown_source.py` | `test_discover_assignment_files`; ingest report |
| Front matter validated | **PASS** | Required keys + team mapping | `test_all_assignment_markdown_validates` |
| Section IDs for handbook citations | **PASS** | `extract_sections(subsections=True)` | `test_employee_handbook_has_many_sections` |
| Leave Policy v2 current / v1 superseded | **PASS** | Shared `doc_id` lifecycle | Q01; `validate_assignment_retrieval` |
| Answer key excluded from index | **PASS** | Only `data/source/*.md` discovered | No key file in tree |
| Repeatable ingestion | **PASS** | uuid5 point IDs | Pipeline ingest tests |
| Section title field | **PARTIAL** | `section_id` from heading slug | No separate `section_title` payload |

**Inventory:** 12 documents → **243** vector points (`assignment_chunks`, subsection mode).

---

## 2. Document version handling

| Requirement | Status | Evidence |
| --- | --- | --- |
| Leave v2 default (24 days, not 20) | **PASS** | VER-01; assignment Q01 |
| v1 historical when selected | **PASS** | `VersionSelector`; validator script |
| Version filter before LLM | **PASS** | Qdrant lifecycle filter + pipeline |

---

## 3. Authentication and authorization

| Requirement | Status | Evidence |
| --- | --- | --- |
| Team from API key only | **PASS** | `test_valid_key_resolves_server_side_team` |
| MCP cannot pass forged team | **PASS** | `test_forged_team_argument_is_not_in_tool_schema` |
| AuthZ before retrieval | **PASS** | `build_qdrant_filter`; unauthorized rate 0 in eval |
| Assignment attacks A01–A06 | **PASS** | `test_assignment_attacks` |
| Office Hours injection | **PASS** | `test_assignment_office_hours_injection.py` |

---

## 4. Retrieval pipeline

| Requirement | Status | Evidence |
| --- | --- | --- |
| Section-aware chunking | **PASS** | Per-section ingest; chunking experiment |
| Real embeddings | **PASS** | ONNX in tests |
| Cross-encoder rerank | **PASS** | `EvidenceRetriever` |
| Post-retrieval policy check | **PASS** | `SecureRetriever` |

---

## 5. Grounded answers, evaluation, API, MCP

| Requirement | Status | Evidence |
| --- | --- | --- |
| LangGraph workflow + refusals | **PASS** | `test_grounded_workflow.py`; assignment refusals |
| Citation validation | **PASS** | `evaluate_workflow_answer`; assignment Q01–Q35 |
| **Assignment Q01–Q35 answerable** | **PASS** | 70 tests (retrieval + workflow) |
| **Assignment Q36–Q44** | **PASS** | Refusal + Q42 partial |
| REST `POST /ask` | **PASS** | `tests/test_api.py` |
| MCP three tools | **PASS** | `tests/test_mcp.py` |
| Synthetic Q01–Q35 (`corpus.json`) | **PASS** (dev only) | `test_evaluation_answerable.py` — separate corpus |
| Live Docker E2E with reviewer keys | **OPTIONAL** | Document in demo; 401 without key verified |

---

## 6. Two evaluation tracks (read this before grading)

| Track | Corpus | Use for submission? |
| --- | --- | --- |
| **Assignment** | `data/source/` (12 docs) | **Yes** — [assignment-test-results.md](assignment-test-results.md) |
| **Synthetic** | `evaluation/corpus.json` (14 docs) | **No** — dev/regression only |

Question IDs overlap (q01–q44) but **semantics differ** (e.g. synthetic Q42 ≠ assignment Q42 disciplinary partial).

---

## Sign-off checklist

- [x] 12 assignment sources present and ingested
- [x] Assignment Q01–Q44 automated (ground-truth) — **97/97**
- [x] Assignment A01–A06 automated
- [x] `list_sources` 5 / 8 / 8
- [x] Chunking experiment script + JSON report
- [x] Security / MCP tests mapped
- [x] Synthetic eval disclaimer documented
- [ ] Optional: live LLM transcript for demo (not required for CI gate)