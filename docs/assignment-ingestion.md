# Assignment Markdown ingestion

## Source inventory (`data/source/`)

| File | Title | Team | Version | Status | Sections |
| --- | --- | --- | --- | --- | ---: |
| `all_code_of_conduct.md` | Code of Conduct | all | 3.0 | current | 4 |
| `all_incident_runbook.md` | Incident Response Runbook | all | 2.0 | current | 5 |
| `all_it_security_handbook.md` | IT Security Handbook | all | 2.2 | current | 4 |
| `all_office_holiday_list.md` | Office Hours and Holiday List 2026 | all | 1.0 | current | 4 |
| `employee_handbook.md` | Employee Handbook 2026 | all | 4.0 | current | 27 |
| `finance_audit_checklist.md` | Internal Audit Checklist | finance | 1.0 | current | 4 |
| `finance_budget_approval.md` | Budget and Purchase Approval Guideline | finance | 1.4 | current | 4 |
| `finance_expense_policy.md` | Travel and Expense Policy | finance | 2.0 | current | 4 |
| `hr_disciplinary_process.md` | Disciplinary Process | hr | 1.2 | current | 4 |
| `hr_leave_policy_v1.md` | Leave Policy | hr | 1.0 | superseded by v2 | 4 |
| `hr_leave_policy_v2.md` | Leave Policy | hr | 2.0 | **current** | 4 |
| `hr_salary_bands.md` | Salary Bands and Compensation | hr | 3.1 | current | 4 |

**Metadata notes**

- `team: all` maps to classification **`general`** (company-wide documents).
- `team: hr` / `finance` map to matching classification and `owner_team`.
- `date` in front matter is used for both `effective_date` and `published_date` (no separate published field in sources).
- `confidentiality` on some HR/finance files is **informational only**; enforcement uses classification (not stored as a separate field).
- **No per-section title field** in sources; section identity is the `##` heading slug (`section_id`).
- **Leave Policy:** `hr-leave-policy` v2 **current**, v1 **superseded** (explicit in front matter).

## Mapping rules

Implemented in `src/ingestion/markdown_source.py` (see module docstring). Versions such as `1.2` → integer `102`, `3.1` → `301`; `2.0` → `2`.

## Commands

```bash
# Validate only (no Qdrant writes)
python -m scripts.ingest_assignment --inventory

# Clean assignment index (does not touch knowledge_chunks synthetic eval data)
python -m scripts.ingest_assignment --reset-collection --collection assignment_chunks

# Point the API at assignment data
# QDRANT_COLLECTION=assignment_chunks in .env, then restart API

python -m scripts.validate_assignment_retrieval --collection assignment_chunks
```

Latest ingest summary: `data/processed/assignment_ingest_report.json`.

### Verified ingest run (2026-12-06)

| Metric | Value |
| --- | --- |
| Markdown files | 12 |
| Documents ingested | 12 |
| Documents rejected | 0 |
| Sections | 72 |
| Vector chunks indexed | 139 |
| Collection | `assignment_chunks` |
| Status counts | 11 `current`, 1 `superseded` |

Focused retrieval validation: **PASS** (`python -m scripts.validate_assignment_retrieval --collection assignment_chunks`).

The legacy `knowledge_chunks` collection (39 synthetic eval points) was **not** modified.

## Isolation from synthetic evaluation

- Default eval scripts still use `evaluation/corpus.json` and often a ephemeral collection name.
- The prior synthetic demo index in **`knowledge_chunks`** (39 points) is **unchanged** unless you run ingest with `--reset-collection` on that collection.
- Use collection **`assignment_chunks`** for assignment demos and retrieval validation.