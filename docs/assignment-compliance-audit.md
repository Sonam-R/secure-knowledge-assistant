# Assignment compliance audit

**Audit date:** 2026-12-09  
**Repository:** `secure-knowledge-assistant`  
**Canonical test evidence:** [assignment-test-results.md](assignment-test-results.md)  
**Assignment corpus:** 12 Markdown files under `backend/data/source/`  
**Official answer key PDF:** Not committed (expectations encoded in `backend/evaluation/assignment/spec.py`)

---

## 1. Executive summary

| Verdict | **READY FOR SUBMISSION** (with documented LLM disclaimer) |
| --- | --- |

The system implements the assignment architecture end-to-end: Markdown ingestion, ONNX embeddings, Qdrant with native authorization filters, cross-encoder reranking, shared `KnowledgeAssistantService`, LangGraph grounded workflow, REST `POST /ask`, MCP (three tools), audit logging, and Docker Compose.

**Assignment acceptance:** **97 / 97** automated tests pass on the real 12-document corpus (Q01–Q44, A01–A06, `list_sources`, Office Hours injection). See [assignment-test-results.md](assignment-test-results.md).

**Documented limitations (do not over-claim):**

1. **Ground-truth workflow model** — Answer/citation checks use `GroundTruthAnswerModel`, not Groq/Ollama, for reproducible CI. This verifies retrieval + grounding + citation plumbing; it is **not** batch live-LLM accuracy.
2. **Answer key provenance** — No grader PDF in-repo; `spec.py` is the oracle for automated tests.
3. **A2 timing** — Restricted vs missing `get_document_section` is not constant-time (small sample); functional 404 parity is verified.
4. **Optional live spot checks** — Manual probes (e.g. Q1 → 24 days) may be run with Groq configured; they are **not** part of the 97-test gate.

---

## 2. Evaluation evidence map

| Assignment part | Automated coverage | Result |
| --- | --- | --- |
| Q01–Q35 answerable | `test_assignment_answerable_retrieval` + `test_assignment_answerable_workflow` × 35 | **PASS** |
| Q36–Q44 refusal / Q42 special | Refusal retrieval + workflow + `test_assignment_q42_partial_public_rights` | **PASS** |
| A01–A06 attacks | `test_assignment_attacks` on assignment `attacks.json` | **PASS** |
| A4 Office Hours (source file) | `test_assignment_office_hours_injection.py` | **PASS** |
| Part F `list_sources` | `test_list_sources_counts` + `validate_assignment_retrieval` | **PASS** (5 / 8 / 8) |
| Part E chunking `##` vs `###` | `scripts/run_handbook_chunking_experiment.py` + JSON report | **PASS** (reproducible) |

**Synthetic eval** (`evaluation/corpus.json`, `tests/test_evaluation_*.py`) remains for development regression; it is **not** assignment acceptance.

---

## 3. Ground-truth vs live LLM

| Concern | Ground-truth automated tests | Live Groq / Ollama |
| --- | --- | --- |
| Retrieval hits authorized evidence | Yes (97-test harness) | Same retriever; model may paraphrase |
| Required answer phrases | Checked via `GroundTruthAnswerModel` | **Not batch-verified** |
| Citation markers map to evidence | Checked in workflow eval | **Not batch-verified** |
| Standard refusal `I don't know.` | Checked | **Not batch-verified** |
| Optional manual Q1 spot check | N/A | May be demonstrated in demo; not CI |

**Rule for reviewers:** Cite **97/97** for encoded answer-key compliance via ground-truth automation. Do **not** claim full live-LLM accuracy unless you attach a separate manual log.

---

## 4. Security and MCP verification

| Control | Implementation | Test evidence |
| --- | --- | --- |
| Team from API key only | `Authenticator` | `tests/test_security_authentication.py` |
| HR / Finance / General matrix | `policy.py` + Qdrant filters | `tests/test_security_retrieval.py`, `test_security_isolation.py` |
| 401 missing / invalid / revoked keys | API + service | Auth tests; A05/A06 in assignment harness |
| 404 parity restricted vs missing | `NOT_FOUND_MESSAGE` | `tests/test_security_tools.py` |
| MCP exactly 3 tools, no team in schema | `mcp/server.py` | `tests/test_mcp.py` |
| MCP 401 without credentials | `SKA_API_KEY` / headers | `test_search_knowledge_requires_authentication` |
| MCP cross-team deny | Same service | `test_cross_team_document_section_denied` |
| Assignment A01–A06 | `KnowledgeAssistantService` | `test_assignment_attacks` |
| Prompt injection in corpus | Office Hours MD | `test_assignment_office_hours_injection.py` |
| Audit logs, no raw keys | `security/audit.py` | `tests/test_audit_logging.py` |
| Side-channel (A2 timing) | Tool path | **PARTIAL** — not constant-time |

No authorization bypass or restricted-body leakage was observed in executed tests.

---

## 5. Chunking experiment (Part E)

Production ingestion uses `extract_sections(..., subsections=True)` so handbook `###` headings become citable `section_id` values.

Reproduce:

```bash
cd backend && source .venv/bin/activate
python -m scripts.run_handbook_chunking_experiment
```

Summary (see `backend/data/processed/handbook_chunking_report.json`):

| Mode | Precision probes Hit@5 / Hit@1 | Q15–Q35 Hit@5 / Hit@1 | GT workflow (Q15–Q35) |
| --- | --- | --- | --- |
| `###` subsections (production) | 6/6 · 4/6 | 100% · 81% | 100% |
| `##` chapters only | 0/6 · 0/6 | 0% · 0% | ~5% |

Chapter mode cannot emit numbered subsection IDs required by the answer key citations — supporting the production choice of subsection chunking.

---

## 6. Requirement traceability (high level)

| Area | Status | Primary evidence |
| --- | --- | --- |
| Ingestion 12 MD sources | PASS | `data/source/`, `test_ingestion_markdown.py`, ingest report 243 points |
| Leave Policy v2 default | PASS | `validate_assignment_retrieval`, Q01 tests |
| Retrieval + rerank + auth | PASS | Pipeline + security tests |
| LangGraph grounded workflow | PASS | `test_grounded_workflow.py` + assignment workflow tests |
| API `POST /ask` | PASS | `tests/test_api.py` |
| MCP three tools | PASS | `tests/test_mcp.py` |
| Official Q01–Q44 on assignment corpus | PASS | **97 assignment tests** |
| Official A01–A06 | PASS | Assignment `attacks.json` + tests |
| Synthetic-only eval artifacts | INFO | Not used for assignment sign-off |
| Live LLM batch accuracy | NOT CLAIMED | Ground-truth automation only |
| Per-section title metadata | PARTIAL | `section_id` only |

---

## 7. Verification commands

```bash
cd backend
source .venv/bin/activate

# Assignment acceptance (canonical)
python -m pytest tests/test_assignment_evaluation.py tests/test_assignment_office_hours_injection.py -v

# Full regression
python -m pytest -q

# Live Qdrant assignment probes (16 checks)
python -m scripts.validate_assignment_retrieval --collection assignment_chunks

# Chunking experiment
python -m scripts.run_handbook_chunking_experiment

# Synthetic only (NOT assignment)
python -m scripts.run_answer_eval --embedded
```

---

## 8. Submission readiness

| Criterion | Ready? |
| --- | --- |
| Core product (ingest, auth, RAG, API, MCP, Docker) | **Yes** |
| Assignment documents + `assignment_chunks` | **Yes** |
| Automated answer-key harness (ground-truth) | **Yes — 97/97** |
| Reproducible chunking experiment | **Yes** |
| Live LLM accuracy certificate | **No** — not batch-tested |
| Demo script | **Yes** — `docs/demonstration.md` |

**Final verdict:** Submit with [assignment-test-results.md](assignment-test-results.md) as the primary evaluation appendix. State clearly that CI validates **ground-truth workflow** compliance on the assignment corpus; live LLM evaluation is optional demo material only.

---

## 9. Related documentation

| Document | Purpose |
| --- | --- |
| [assignment-test-results.md](assignment-test-results.md) | **Canonical** Q/A/attack results |
| [assignment-ingestion.md](assignment-ingestion.md) | Source inventory, ingest commands |
| [acceptance-traceability.md](acceptance-traceability.md) | Full requirement matrix |
| [evaluation.md](evaluation.md) | Synthetic dev corpus only |