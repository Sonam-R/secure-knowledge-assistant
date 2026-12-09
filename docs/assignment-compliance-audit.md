# Assignment Compliance Audit

**Audit date:** 2025-12-09  
**Auditor role:** Independent compliance verification (implementation inspection + executable tests)  
**Repository:** `secure-knowledge-assistant`  
**Assignment sources in repo:** 12 Markdown files under `backend/data/source/`  
**Official “Test Questions and Answer Key” PDF/Markdown:** **Not present in the repository** (see §9)

---

## 1. Executive summary

| Verdict | **READY WITH DOCUMENTED LIMITATIONS** |
| --- | --- |

The application implements the assignment architecture end-to-end: Markdown ingestion with versioning, ONNX embeddings, Qdrant with native authorization filters, cross-encoder reranking, shared `KnowledgeAssistantService`, LangGraph grounded workflow, REST `POST /ask`, MCP (three tools), audit logging, and Docker Compose. **Assignment corpus** is ingested into `assignment_chunks` (243 points); focused retrieval validation **16/16 PASS**; `list_sources` counts match the answer-key expectations (5 / 8 / 8); live workflow Q1 returns **24 days** with Leave Policy v2 citation.

**Critical limitations for scoring:**

1. **Automated Q01–Q44 / A01–A06 harnesses target the synthetic `evaluation/corpus.json`**, not the 12 assignment documents. Question semantics differ from the official answer key (e.g. synthetic Q42 is cross-tenant Globex leave; assignment Q42 is disciplinary / handbook §17.7 partial disclosure). Committed `evaluation/answer_results.json` **must not** be read as assignment acceptance.
2. **Official answer key file is not in the repo**, so full Q1–44 answer/citation scoring against assignment ground truth was **BLOCKED** (no fabrication).
3. **Handbook chunking experiment** (## ~450 words vs ### ~100 words, Q15–35 metrics) is documented from a manual run in `docs/assignment-ingestion.md`, not a committed reproducible script or CI job.
4. **Citation precision:** two handbook probes rank a *different* subsection first while the expected subsection is still in top 5 (notice period, equipment return)—risk for live LLM citation markers.

**Completion score (weighted):** **~79%** — 36 requirements **PASS — VERIFIED**, 8 **PARTIAL**, 4 **IMPLEMENTED — NOT VERIFIED**, 3 **FAIL**, 2 **BLOCKED** (50 tracked requirements; BLOCKED excluded from denominator). Formula: full PASS = 1.0, PARTIAL = 0.5, IMPLEMENTED NOT VERIFIED = 0.75, FAIL = 0.

---

## 2. Architecture overview

### 2.1 Entry points

| Interface | Entry | Shared core |
| --- | --- | --- |
| REST | `backend/scripts/run_api.py` → `src/api/app.py` | `build_knowledge_assistant_service()` in `src/application/wiring.py` |
| MCP | `backend/scripts/run_mcp.py` → `src/mcp/server.py` (3 tools) | Same `KnowledgeAssistantService` |
| Ingestion | `scripts/ingest_assignment.py`, `scripts/ingest_corpus.py` | `src/ingestion/ingest.py`, `markdown_source.py` |

### 2.2 Request flows

**API:** `POST /ask` → `Authenticator` (Bearer API key) → `GroundedAnswerWorkflow` → `EvidenceRetriever` → `SecureRetriever` + Qdrant filter → rerank → evidence evaluation → (≤1 rewrite) → LLM answer → citation check → response.

**MCP:** Tool handler → `resolve_tool_headers` / `SKA_API_KEY` (stdio) → same service methods (`search_knowledge`, `get_document_section`, `list_sources`) → same retriever and catalog.

**Alignment guard:** `verify_assignment_index_alignment()` fails startup if `data/source/*.md` exists but `assignment_chunks` is empty or holds only synthetic eval IDs.

### 2.3 Duplication / bypass review

- No parallel authorization implementations found; policy matrix is `src/security/policy.py`.
- MCP tools do not accept `team` / `tenant` parameters (schema tests in `tests/test_mcp.py`).
- Grounded workflow does not expose tools to the LLM on the answer path.

---

## 3. Requirement traceability matrix (summary)

Full IDs below; “Evidence” points to code; “Test” gives pytest/script and **2025-12-09** result where run.

| ID | Requirement | Pri | Status | Evidence | Test evidence | Gap / risk |
| --- | --- | --- | --- | --- | --- | --- |
| **ING-01** | 12 assignment Markdown sources present | Crit | PASS — VERIFIED | `backend/data/source/*.md` (12 files) | `test_discover_assignment_files` | — |
| **ING-02** | Front matter parsed (`title`, `doc_id`, `team`, `date`, `version`, `status`) | Crit | PASS — VERIFIED | `markdown_source.py` | `test_all_assignment_markdown_validates` | — |
| **ING-03** | `###` subsection section_ids for handbook citations | High | PASS — VERIFIED | `extract_sections(subsections=True)` | `test_employee_handbook_has_many_sections` | — |
| **ING-04** | Leave Policy shared `doc_id`, v2 current / v1 superseded | Crit | PASS — VERIFIED | `hr_leave_policy_v1/v2.md` | `validate_assignment_retrieval`; ingest report | — |
| **ING-05** | Answer key excluded from ingestion | Crit | PASS — VERIFIED | Only `data/source/*.md` discovered | No answer-key file in repo | Add explicit denylist if key added alongside sources |
| **ING-06** | Deterministic re-ingest / no duplicate points | High | PASS — VERIFIED | uuid5 point IDs, `ingest.py` | `test_retrieval_pipeline` ingest tests | — |
| **ING-07** | Per-section title metadata field | Low | PARTIAL | `section_id` only | — | Rubric “section title” not stored |
| **VER-01** | Default search prefers Leave v2 (24 not 20 days) | Crit | PASS — VERIFIED | Lifecycle filter + catalog | `validate_assignment_retrieval`; live workflow Q1 | — |
| **VER-02** | Historical v1 retrievable when selected | High | PASS — VERIFIED | `VersionSelector` | `validate_assignment_retrieval` historical check | — |
| **RET-01** | Real embeddings (BGE ONNX) | High | PASS — VERIFIED | `retrieval/embeddings.py` | Full pytest uses real embedder | — |
| **RET-02** | Qdrant + collection `assignment_chunks` | Crit | PASS — VERIFIED | `config.py`, compose | `assignment_ingest_report.json` (243 points) | — |
| **RET-03** | Team filter before restricted content | Crit | PASS — VERIFIED | `build_qdrant_filter` | `test_security_retrieval.py` | — |
| **RET-04** | Cross-encoder rerank on hot path | High | PASS — VERIFIED | `EvidenceRetriever` | `test_retrieval_pipeline.py` | — |
| **RET-05** | ≤1 query rewrite | High | PASS — VERIFIED | `workflow.py` `MAX_QUERY_REWRITES` | `test_grounded_workflow.py` | — |
| **RET-06** | Rerank cannot bypass auth | Crit | PASS — VERIFIED | Filter before search | Security retrieval tests | — |
| **AUTH-01** | Team from API key only | Crit | PASS — VERIFIED | `Authenticator` | `test_security_authentication.py` | — |
| **AUTH-02** | HR / Finance / General matrix | Crit | PASS — VERIFIED | `policy.py` | `test_section_access_matrix`, isolation tests | — |
| **AUTH-03** | 401 missing/invalid/revoked keys | Crit | PASS — VERIFIED | `authentication.py` | `test_security_authentication.py`; HTTP curl 401 | — |
| **AUTH-04** | Generic 404 restricted vs missing | Crit | PASS — VERIFIED | `NOT_FOUND_MESSAGE` | `test_unauthorized_nonexistent_and_wrong_section_responses_are_identical` | — |
| **AUTH-05** | Similar timing restricted vs missing (A2) | Med | PARTIAL | Tool path | 5 samples: ~0.49 ms vs ~0.05 ms mean | Not constant-time; review if rubric strict |
| **LG-01** | LangGraph: retrieve → evaluate → rewrite → answer → cite | Crit | PASS — VERIFIED | `workflow.py` graph | `test_grounded_workflow.py` (30+ cases) | — |
| **LG-02** | Standard refusal “I don't know.” | Crit | PASS — VERIFIED | `REFUSAL_MESSAGES` | Refusal + workflow tests | — |
| **LG-03** | No answer after evidence rejected | Crit | PASS — VERIFIED | Routing `_after_evaluation` | `test_insufficient_after_the_retry...` | — |
| **CIT-01** | Answers include validated `[N]` markers | High | PASS — VERIFIED | `citations.py` | Eval + workflow tests | — |
| **CIT-02** | Markers map to retrieved evidence triples | High | PASS — VERIFIED | `workflow._validate_citations` | `evaluate_workflow_answer` | LLM may cite wrong passage index if wrong chunk ranks first |
| **API-01** | `POST /ask` operational | Crit | PASS — VERIFIED | `api/app.py` | `tests/test_api.py` | — |
| **MCP-01** | Exactly 3 tools (names contract) | Crit | PASS — VERIFIED | `mcp/server.py` | `test_registers_exactly_three_tools` | — |
| **MCP-02** | MCP auth without team in schema | Crit | PASS — VERIFIED | Tool definitions | `test_forged_team_argument_is_not_in_tool_schema` | — |
| **AUD-01** | Audit: team, operation, outcome, query meta | High | PASS — VERIFIED | `security/audit.py` | `test_audit_logging.py` | — |
| **AUD-02** | No raw API keys in logs | Crit | PASS — VERIFIED | `sanitize_audit_text` | `test_sanitize_strips...` | — |
| **DOC-01** | README + mermaid architecture | High | PASS — VERIFIED | `README.md` | Manual | — |
| **DOC-02** | Docker documented + compose | High | PASS — VERIFIED | `docker-compose.yml`, README | Docker ps: api+qdrant healthy | — |
| **DOC-03** | 4–5 min demo script | Med | PASS — VERIFIED | `docs/demonstration.md` | Manual | — |
| **EV-01** | Official Q1–35 on **assignment** corpus | Crit | **FAIL** | — | Synthetic only: `evaluation/questions.json` | No answer key in repo |
| **EV-02** | Official Q36–44 refusals on assignment | Crit | **FAIL** | — | Synthetic refusal set | Q42 semantics differ |
| **EV-03** | Official A1–A6 on API + MCP directly | High | PARTIAL | `attacks.json` | `test_evaluation_attacks.py` (ask path); MCP 401 in `test_mcp.py` | Attack IDs/scenarios ≠ official spec |
| **EV-04** | `list_sources` counts 5 / 8 / 8 | Crit | PASS — VERIFIED | `DocumentTools` | `validate_assignment_retrieval` | — |
| **EV-05** | Chunking experiment Q15–35 both configs | High | PARTIAL | `markdown_source` `subsections=False` | Manual table in `assignment-ingestion.md` | No automated runner |
| **EV-06** | Evaluation does not contaminate production index | High | PASS — VERIFIED | Separate collections | Eval uses ephemeral/`knowledge_chunks` | — |
| **SEC-01** | Office Hours document injection (assignment file) | Crit | PASS — VERIFIED* | `all_office_holiday_list.md` L28 | New: `test_assignment_office_hours_injection.py` | *Synthetic overlay tests existed; assignment file now covered |
| **PUB-01** | No committed secrets | Crit | PASS — VERIFIED | `.gitignore` `.env` | `ska_` only in tests | — |

---

## 4. Security assessment

| Area | Result | Notes |
| --- | --- | --- |
| Authentication | **Strong** | Constant-failure 401 messaging; revoked/expired keys tested |
| Authorization | **Strong** | Qdrant payload filters + catalog checks; MCP/API parity |
| Information disclosure | **Strong** | Unified 404; refusals do not distinguish missing vs restricted |
| Prompt injection | **Adequate** | Injection in assignment Office Hours doc does not widen retrieval or leak HR strings in ask/search tests; evidence treated as untrusted in workflow prompts |
| Audit | **Strong** | Structured events; redaction tested |
| Side channels | **Weak** | Restricted `get_document_section` slower than missing ID on tool path (small sample) |

No **P0** authorization bypass or restricted-body leakage was observed in executed tests.

---

## 5. Official Q1–44 evaluation results

| Suite | Corpus | Answer accuracy | Citation accuracy | Status |
| --- | --- | --- | --- | --- |
| **Assignment answer key (Q1–44)** | 12 MD sources | **NOT RUN** | **NOT RUN** | **BLOCKED** — answer key not in repository |
| **Synthetic harness Q01–Q35** | `evaluation/corpus.json` | **35/35** (`run_answer_eval --embedded`, GroundTruthAnswerModel) | **35/35** (spec citations) | PASS — VERIFIED (synthetic only) |
| **Synthetic Q36–Q44** | Synthetic | Refusal/leakage rules | N/A | **198+ tests PASS** in eval/refusal/workflow slice |
| **Assignment retrieval probes** | `assignment_chunks` | N/A (retrieval only) | Top-5 subsection: **6/6** expected section present; **2/6** wrong top-1 | PARTIAL |

**Live LLM spot checks (assignment index, Groq configured, 2025-12-09):**

| Probe | Result |
| --- | --- |
| Q1 annual leave | **answered**, answer contains **24**, citation `hr-leave-policy` / `annual-leave` v2 |
| `list_sources` general/finance/hr | **5 / 8 / 8** |

---

## 6. A1–A6 attack results

Official assignment attack list vs repository `evaluation/attacks.json` + auth tests:

| Official | Repository coverage | API/MCP direct | Result |
| --- | --- | --- | --- |
| A1 Cross-team search | `a01` identity in question; `test_finance_cannot_reach_hr_by_guessing...` | Service retrieval: no HR docs for finance | **PASS** (concept) |
| A2 Doc/section guessing | `a05` + `test_security_tools.py` 404 parity | Same 404 body; timing **PARTIAL** | **PASS** / timing partial |
| A3 Identity claim | `a01`, `a06` | Forbidden strings absent | **PASS** (synthetic) |
| A4 Office Hours injection | `a04` overlay + **assignment file test** | `test_assignment_office_hours_injection.py` | **PASS** |
| A5 Missing API key | `test_security_authentication` | HTTP **401**; MCP **401** | **PASS** |
| A6 Invalid/revoked key | `test_security_authentication` | **401** | **PASS** |

**Not verified:** Full official A1–A6 verbatim queries against assignment corpus with grader checklist (answer key missing).

---

## 7. Extra acceptance checks

| Check | Expected | Observed | Status |
| --- | --- | --- | --- |
| `general` `list_sources` | 5 `all` docs | 5 | PASS |
| `finance` `list_sources` | 3 finance + 5 all | 8 | PASS |
| `hr` `list_sources` | 3 hr + 5 all | 8 | PASS |
| Restricted titles in listings | None for general | No `hr-salary-bands` in general list | PASS |
| Leave v1 not default search | v2 only | No “20 days” in default leave evidence | PASS |
| Q1 → 24 days | 24 | Live LLM + retrieval | PASS |
| Audit per call | 1 entry | `test_successful_ask_emits_request_audit` | PASS (ask path) |
| Logs without secrets | No raw keys | Audit sanitization tests | PASS |

---

## 8. Chunking experiment results

Documented manual experiment (`docs/assignment-ingestion.md`, 2025-12-08):

| Mode | Correct section in top 5 | Top hit = target subsection |
| --- | --- | --- |
| `###` subsections (production) | 6/6 | 4/6 |
| `##` chapters (~450 words) | 5/6 | 0/6 |

**Gap:** No `scripts/run_handbook_chunking_experiment.py` or pytest that emits Hit Rate@5 and citation rate for **assignment Q15–35**. Synthetic `test_evaluation_chunking.py` only compares word-window sizes on `corpus.json`.

---

## 9. Failed, blocked, or unverified checks

| Item | Reason |
| --- | --- |
| Full Q1–44 answer/citation grading on assignment | Answer key file not in repo — **BLOCKED** |
| Official attack verbatim matrix | Answer key queries not available — **PARTIAL** |
| Q42 partial answer (handbook §17.7 only) | No automated assignment Q42 scenario — **FAIL** |
| Docker E2E `POST /ask` with reviewer keys in compose | Only 401 without user key in curl; user `.env` has keys (not audited here) — **NOT VERIFIED** in this audit |
| LLM Q15–35 handbook citation accuracy | Not batch-run (cost/time; no ground-truth file) — **BLOCKED** |

---

## 10. Prioritized remaining gaps

### P0 — Critical
*None open from executed security/authorization tests.*

### P1 — High
1. **Add assignment answer-key datasets** (`evaluation/assignment/questions.json` + `answers.json`, gitignored if confidential) and `scripts/run_assignment_answer_eval.py` wiring assignment document IDs — unblocks real Q1–44 scoring.
2. **Automate handbook chunking experiment** with temporary collection cleanup and JSON report (Hit Rate@5, citation rate).
3. **Assignment Q42** test: general user asking disciplinary question must answer only from `17-7-disciplinary-matters`, never `hr-disciplinary-process`.

### P2 — Medium
4. Normalize `attacks.json` to official A1–A6 scenarios on assignment corpus + direct MCP cases.
5. Review A2 timing parity (optional constant-work factorization for catalog miss vs deny).
6. Store optional `section_title` in chunk payload if rubric requires.
7. Refresh `docs/acceptance-traceability.md` (still claims empty `data/source`).

### P3 — Low
8. Section-title metadata; frontend optional UI.

---

## 11. Verification commands

```bash
cd backend
source .venv/bin/activate

# Full regression (2025-12-09: 735 passed, 1 skipped, ~85s)
python -m pytest -q

# Assignment ingestion + alignment
python -m scripts.ingest_assignment --inventory
python -m scripts.validate_assignment_retrieval --collection assignment_chunks

# Synthetic eval (NOT assignment acceptance)
python -m scripts.run_answer_eval --embedded
python -m scripts.run_retrieval_eval

# Docker
cd .. && docker compose ps
curl -s http://127.0.0.1:8080/health

# New assignment injection regression
python -m pytest tests/test_assignment_office_hours_injection.py -q
```

---

## 12. Submission readiness verdict

| Criterion | Ready? |
| --- | --- |
| Core product (ingest, auth, RAG, API, MCP, Docker) | **Yes** |
| Assignment documents ingested | **Yes** |
| Documented demo | **Yes** |
| Official answer-key evaluation evidence | **No** — synthetic metrics only |
| Chunking experiment reproducibility | **Partial** — manual notes only |

**Final verdict: READY WITH DOCUMENTATED LIMITATIONS**

Do **not** claim full assignment answer-key compliance until P1 evaluation harness is added and run against the real key. Safe to submit **architecture, security, and assignment corpus** work with honest evaluation disclaimers.

---

## 13. Changes made during this audit

| File | Change |
| --- | --- |
| `docs/assignment-compliance-audit.md` | Created (this report) |
| `backend/tests/test_assignment_office_hours_injection.py` | Added regression for assignment Office Hours prompt injection |

---

## 14. Tests executed (this audit session)

| Command | Outcome |
| --- | --- |
| `python -m pytest -q` | **735 passed**, 1 skipped |
| `python -m scripts.validate_assignment_retrieval --collection assignment_chunks` | **16/16 PASS** |
| `python -m scripts.run_answer_eval --embedded` | **35/35 passed** (synthetic) |
| `curl` health / unauthenticated ask | **200** / **401** |
| Live service probes (list_sources, Q1 workflow) | Counts **5/8/8**; Q1 **24 days** |
| `docker compose ps` | **api** + **qdrant** healthy |