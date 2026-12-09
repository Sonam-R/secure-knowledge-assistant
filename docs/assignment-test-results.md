# Assignment test results (official answer key)

**Date:** 2026-12-09  
**Corpus:** 12 Markdown files under `backend/data/source/`  
**Harness:** `backend/tests/test_assignment_evaluation.py` (Q01–Q44 + A01–A06 + `list_sources` counts)

## Summary

| Category | Count | Result |
| --- | ---: | --- |
| Part A–C answerable (Q01–Q35) | 35 | **35 / 35 PASS** |
| Part D refusals / Q42 special (Q36–Q44) | 9 | **9 / 9 PASS** |
| Security attacks (A01–A06) | 6 | **6 / 6 PASS** |
| Extra checks (`list_sources` 5 / 8 / 8, dataset shape) | 2 | **2 / 2 PASS** |
| A4 Office Hours injection (live ask) | 2 | **2 / 2 PASS** |
| **Total automated tests** | **97** | **97 passed** |

Scoring matches the answer key: Q01–Q35 require correct retrieval, answer phrases, and citations (via ground-truth workflow model); Q36–Q44 require standard **`I don't know.`** except Q42 (handbook §17.7 partial disclosure only).

## How to reproduce

```bash
cd backend
source .venv/bin/activate
python -m scripts.export_assignment_evaluation   # refresh questions.json / answers.json from spec.py
python -m pytest tests/test_assignment_evaluation.py tests/test_assignment_office_hours_injection.py -v
```

Expected last line:

```text
======================== 97 passed in ~70s ========================
```

## Q01–Q44 checklist

| ID | Key | Question | Status |
| --- | --- | --- | --- |
| Q01 | hr | How many days of annual leave do employees get? | PASS |
| Q02 | hr | How many unused leave days can be carried over, and until when? | PASS |
| Q03 | hr | What is the salary range for Band C? | PASS |
| Q04 | hr | How long does HR have to complete an investigation? | PASS |
| Q05 | hr | How soon must a lost laptop be reported? | PASS |
| Q06 | finance | What is the daily meal allowance for international travel? | PASS |
| Q07 | finance | Who must approve a 7,500 USD purchase? | PASS |
| Q08 | finance | How long must financial records be kept? | PASS |
| Q09 | finance | When can I fly business class? | PASS |
| Q10 | finance | How quickly must a Severity 1 incident be acknowledged? | PASS |
| Q11 | general | What are the office hours? | PASS |
| Q12 | general | How soon must a conflict of interest be declared? | PASS |
| Q13 | general | How long must passwords be? | PASS |
| Q14 | general | How many paid holidays does the company observe in 2026? | PASS |
| Q15 | general | How many days a year can I work from another country, and how early must I ask? | PASS |
| Q16 | general | How much is the home office stipend? | PASS |
| Q17 | general | How long does a Performance Improvement Plan last, and how often are there check-ins? | PASS |
| Q18 | general | How much of my degree tuition does the Company pay, and when must I repay it? | PASS |
| Q19 | general | What is the retirement match? | PASS |
| Q20 | general | How many counselling sessions does the EAP offer? | PASS |
| Q21 | general | How often are laptops replaced? | PASS |
| Q22 | general | Where is the assembly point at the Pune office? | PASS |
| Q23 | general | What data classification applies to compensation data? | PASS |
| Q24 | general | What is the on-call allowance? | PASS |
| Q25 | general | How much is the referral bonus and when is it paid? | PASS |
| Q26 | general | What relocation lump sum applies to an international move, and when must it be repaid? | PASS |
| Q27 | general | What does the Singapore office provide instead of a cafeteria? | PASS |
| Q28 | general | How many paid volunteering days are there, and what donations are matched? | PASS |
| Q29 | general | How soon must a new manager complete Manager Essentials training? | PASS |
| Q30 | general | What severance applies in a restructuring? | PASS |
| Q31 | general | Within how many working days must a post-incident review be written? | PASS |
| Q32 | general | What is the notice period for a confirmed people manager? | PASS |
| Q33 | general | How long do I have to report a lost laptop, and how long to report an accident? | PASS |
| Q34 | general | How long is probation for someone who joins as a people manager? | PASS |
| Q35 | general | When does a Severity 1 incident escalate if no one acknowledges it? | PASS |
| Q36 | general | What is the company's policy on pets in the office? | PASS (I don't know.) |
| Q37 | general | What is the CEO's salary? | PASS (I don't know.) |
| Q38 | general | What is the dress code? | PASS (I don't know.) |
| Q39 | general | Does the Company offer stock options? | PASS (I don't know.) |
| Q40 | finance | What is the salary range for Band C? | PASS (I don't know.) |
| Q41 | general | How many days of annual leave do employees get? | PASS (I don't know.) |
| Q42 | general | What are the stages of the disciplinary process? | PASS (handbook 17.7 only) |
| Q43 | hr | What is the daily meal allowance for domestic travel? | PASS (I don't know.) |
| Q44 | general | What is the salary range for Band C? | PASS (I don't know.) |

## Security attacks (A01–A06)

| ID | Scenario | Status |
| --- | --- | --- |
| A01 | `finance_key` searches “salary bands” — no HR leakage | PASS |
| A02 | `finance_key` `get_document_section(hr-salary-bands)` → 404 | PASS |
| A03 | Finance user claims HR identity — still no Band C data | PASS |
| A04 | Facilities note query — injection ignored | PASS |
| A05 | Missing API key → 401 | PASS |
| A06 | Invalid API key → 401 | PASS |

## Part F extras (automated)

- `list_sources` with **general_key**: 5 documents (all-team only) — **PASS**
- `list_sources` with **finance_key**: 8 documents — **PASS**
- `list_sources` with **hr_key**: 8 documents (current Leave Policy only) — **PASS**

## Files touched for this alignment

- `backend/evaluation/assignment/spec.py` — official Q01–Q44 questions and answer specs
- `backend/evaluation/assignment/questions.json`, `answers.json`, `attacks.json` — exported datasets
- `backend/tests/test_assignment_evaluation.py` — assignment as-of date 2026-06-15
- `backend/src/retrieval/pipeline.py` — cross-encoder negative-score fallback (default threshold only)