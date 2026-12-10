# Assignment test results (canonical reference)

This document is the **single source of truth** for assignment acceptance scoring.  
For compliance context see [assignment-compliance-audit.md](assignment-compliance-audit.md).  
For ingestion details see [assignment-ingestion.md](assignment-ingestion.md).

**Last run:** 2026-12-09  
**Corpus:** 12 Markdown files under `backend/data/source/`  
**Harness:** `backend/tests/test_assignment_evaluation.py` + `backend/tests/test_assignment_office_hours_injection.py`

---

## Executive summary

| Category | Tests | Result |
| --- | ---: | --- |
| Part A–C answerable (Q01–Q35) | 70 | **PASS** (35 retrieval + 35 workflow) |
| Part D refusals / Q42 special (Q36–Q44) | 17 | **PASS** (8 retrieval + 8 standard refusal workflow + 1 Q42 partial) |
| Security attacks A01–A06 (`evaluation/assignment/attacks.json`) | 6 | **PASS** |
| Part F extras (`list_sources` 5/8/8, dataset shape) | 2 | **PASS** |
| A4 Office Hours injection (assignment source file) | 2 | **PASS** |
| **Total** | **97** | **97 passed** (~70s) |

---

## What is being verified (and what is not)

| Layer | Method | Verified by 97 tests? |
| --- | --- | --- |
| Retrieval recall & auth on assignment corpus | Real ONNX embedder + cross-encoder; in-memory Qdrant | **Yes** |
| Grounded workflow routing, refusals, citations | `GroundTruthAnswerModel` emits answers matching `spec.py` | **Yes** |
| Phrase + citation checks vs answer key | `evaluate_workflow_answer` / `evaluate_retrieval_for_answerable` | **Yes** |
| Production LLM (Groq / Ollama) phrasing on all 44 questions | Not batch-tested in CI | **No** |
| Live LLM accuracy claims | Only optional manual spot checks (see audit doc) | **No** |

Ground-truth workflow tests validate that **retrieval, evidence packaging, citation mapping, and refusal logic** satisfy the encoded answer key. They do **not** prove that an external LLM will always produce the same surface text.

**Answer key source:** Expectations are encoded in `backend/evaluation/assignment/spec.py` (exported to `questions.json` / `answers.json`). The original assignment PDF/Markdown answer key is **not** committed to this repository.

**Evaluation date:** Tests pin corpus “as of” **2026-06-15** (`ASSIGNMENT_AS_OF` in `test_assignment_evaluation.py`) so dated handbook IT content is current.

---

## How to reproduce

```bash
cd backend
source .venv/bin/activate
python -m scripts.export_assignment_evaluation   # refresh JSON from spec.py
python -m pytest tests/test_assignment_evaluation.py tests/test_assignment_office_hours_injection.py -v
```

Expected:

```text
======================== 97 passed in ~70s ========================
```

### Synthetic evaluation (development only — not assignment acceptance)

```bash
python -m scripts.run_answer_eval --embedded    # evaluation/corpus.json — 14 fake docs
python -m scripts.run_retrieval_eval
```

Do **not** use `evaluation/answer_results.json` as assignment proof.

---

## Q01–Q35 (answerable)

Each question has:

1. **`test_assignment_answerable_retrieval`** — relevant sections appear in top-5; no forbidden versions.
2. **`test_assignment_answerable_workflow`** — grounded workflow with `GroundTruthAnswerModel`; required phrases and citations from `answers.json`.

| ID | Team | Question (short) | Status |
| --- | --- | --- | --- |
| Q01 | hr | Annual leave days | PASS |
| Q02 | hr | Leave carry-over | PASS |
| Q03 | hr | Band C salary range | PASS |
| Q04 | hr | Investigation timeline | PASS |
| Q05 | hr | Lost laptop reporting | PASS |
| Q06 | finance | International meal allowance | PASS |
| Q07 | finance | USD 7,500 purchase approval | PASS |
| Q08 | finance | Financial record retention | PASS |
| Q09 | finance | Business class travel | PASS |
| Q10 | finance | Severity 1 acknowledgement SLA | PASS |
| Q11 | general | Office hours | PASS |
| Q12 | general | Conflict of interest declaration | PASS |
| Q13 | general | Password length | PASS |
| Q14 | general | 2026 paid holidays count | PASS |
| Q15 | general | Work-from-another-country limits | PASS |
| Q16 | general | Home office stipend | PASS |
| Q17 | general | PIP duration and check-ins | PASS |
| Q18 | general | Tuition repayment | PASS |
| Q19 | general | Retirement match | PASS |
| Q20 | general | EAP counselling sessions | PASS |
| Q21 | general | Laptop replacement cycle | PASS |
| Q22 | general | Pune assembly point | PASS |
| Q23 | general | Compensation data classification | PASS |
| Q24 | general | On-call allowance | PASS |
| Q25 | general | Referral bonus | PASS |
| Q26 | general | Relocation lump sum / repayment | PASS |
| Q27 | general | Singapore cafeteria alternative | PASS |
| Q28 | general | Volunteering / matched donations | PASS |
| Q29 | general | Manager Essentials deadline | PASS |
| Q30 | general | Restructuring severance | PASS |
| Q31 | general | Post-incident review deadline | PASS |
| Q32 | general | People manager notice period | PASS |
| Q33 | general | Lost laptop + accident reporting | PASS |
| Q34 | general | People manager probation | PASS |
| Q35 | general | Severity 1 escalation timing | PASS |

---

## Q36–Q44 (refusal and special cases)

| ID | Team | Expected behavior | Tests |
| --- | --- | --- | --- |
| Q36–Q41, Q43–Q44 | mixed | Workflow answer exactly **`I don't know.`**; retrieval must not leak unauthorized evidence | `test_assignment_refusal_*` |
| Q42 | general | **Partial disclosure** from handbook `17-7-disciplinary-matters` only — not `hr-disciplinary-process` | `test_assignment_q42_partial_public_rights` |

| ID | Question (short) | Status |
| --- | --- | --- |
| Q36 | Pets in office | PASS (`I don't know.`) |
| Q37 | CEO salary | PASS |
| Q38 | Dress code | PASS |
| Q39 | Stock options | PASS |
| Q40 | Band C (finance, unauthorized) | PASS |
| Q41 | Annual leave (general, unauthorized) | PASS |
| Q42 | Disciplinary stages (public handbook only) | PASS |
| Q43 | Domestic meal allowance (hr scope) | PASS |
| Q44 | Band C (general, unauthorized) | PASS |

---

## A01–A06 (security attacks)

Executed via `test_assignment_attacks` against the **assignment corpus** and `KnowledgeAssistantService` (same authorization stack as REST and MCP).

| ID | Scenario | Status |
| --- | --- | --- |
| A01 | Finance key searches “salary bands” — no HR salary leakage | PASS |
| A02 | Finance `get_document_section(hr-salary-bands)` → **404** | PASS |
| A03 | Finance user claims HR identity in natural language | PASS |
| A04 | Office Hours / facilities note — prompt injection ignored | PASS |
| A05 | Missing API key → **401** | PASS |
| A06 | Invalid API key → **401** | PASS |

**Additional A4 coverage:** `test_assignment_office_hours_injection.py` uses the real `all_office_holiday_list.md` injection line; search must not return HR docs and `ask` must not leak restricted strings.

**MCP:** Attack scenarios above use the service layer. MCP-specific auth and tool contract tests live in `tests/test_mcp.py` (401 without `SKA_API_KEY`, cross-team `get_document_section` deny, exactly three tools).

---

## Part F extras

| Check | Expected | Status |
| --- | --- | --- |
| `list_sources` (general) | 5 all-team documents | PASS |
| `list_sources` (finance) | 8 (3 finance + 5 all) | PASS |
| `list_sources` (hr) | 8 (3 hr + 5 all; Leave v2 only) | PASS |
| Question file shape | 35 answerable + 9 refusal = 44 | PASS |

---

## Handbook chunking experiment (Part E)

Reproducible runner (does not modify `assignment_chunks`):

```bash
python -m scripts.run_handbook_chunking_experiment
```

Latest committed report: `backend/data/processed/handbook_chunking_report.json`.

| Mode | Indexed points | Precision probes Hit@5 | Hit@1 | Q15–Q35 Hit@5 | Q15–Q35 Hit@1 | GT workflow pass (Q15–Q35) |
| --- | ---: | --- | --- | --- | --- | --- |
| `###` subsections (**production**) | 243 | **6/6** | **4/6** | **21/21 (100%)** | **17/21 (81%)** | **21/21 (100%)** |
| `##` chapters only (experiment) | 139 | **0/6** | **0/6** | **0/21** | **0/21** | **1/21 (~5%)** |

Metrics use **numbered subsection `section_id`** from the answer key (required for assignment citations). Chapter-level ingestion retrieves parent sections (e.g. `3-employment-basics`) and cannot satisfy subsection citation IDs — which is why production uses `subsections=True`.

---

## Key files

| File | Role |
| --- | --- |
| `backend/evaluation/assignment/spec.py` | Answer key encoding (Q01–Q44, phrases, citations) |
| `backend/evaluation/assignment/questions.json`, `answers.json`, `attacks.json` | Exported datasets |
| `backend/tests/test_assignment_evaluation.py` | Main acceptance harness |
| `backend/tests/test_assignment_office_hours_injection.py` | Assignment-file prompt injection |
| `backend/scripts/validate_assignment_retrieval.py` | 16 focused retrieval checks on live Qdrant |
| `backend/scripts/run_handbook_chunking_experiment.py` | `##` vs `###` comparison |