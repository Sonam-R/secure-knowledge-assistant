"""Official assignment acceptance dataset (12 Markdown sources under data/source/).

Derived from the assignment answer key (Q1–35 answerable, Q36–Q44 refusal/special, A1–A6).
Export JSON via: python -m scripts.export_assignment_evaluation
"""

from __future__ import annotations

from typing import Any

_ASSIGNMENT_ANSWERS: dict[str, dict[str, Any]] = {
    "q01": {
        "required_phrases": ["24"],
        "required_citations": [
            {"document_id": "hr-leave-policy", "version": 2, "section_id": "annual-leave"}
        ],
    },
    "q02": {
        "required_phrases": ["5", "31 march"],
        "required_citations": [
            {"document_id": "hr-leave-policy", "version": 2, "section_id": "annual-leave"}
        ],
    },
    "q03": {
        "required_phrases": ["90,000", "130,000"],
        "required_citations": [
            {"document_id": "hr-salary-bands", "version": 301, "section_id": "band-structure"}
        ],
    },
    "q04": {
        "required_phrases": ["10 working days"],
        "required_citations": [
            {
                "document_id": "hr-disciplinary-process",
                "version": 102,
                "section_id": "investigation",
            }
        ],
    },
    "q05": {
        "required_phrases": ["1 hour", "5000"],
        "required_citations": [
            {"document_id": "all-it-security-handbook", "version": 202, "section_id": "devices"},
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "11-3-lost-or-stolen-devices",
            },
        ],
        "min_citations_matched": 1,
    },
    "q06": {
        "required_phrases": ["60"],
        "required_citations": [
            {"document_id": "finance-expense-policy", "version": 2, "section_id": "meal-allowance"}
        ],
    },
    "q07": {
        "required_phrases": ["department head", "3"],
        "required_citations": [
            {
                "document_id": "finance-budget-approval",
                "version": 104,
                "section_id": "approval-limits",
            },
            {
                "document_id": "finance-budget-approval",
                "version": 104,
                "section_id": "vendor-quotes",
            },
        ],
        "min_citations_matched": 1,
    },
    "q08": {
        "required_phrases": ["7 years"],
        "required_citations": [
            {
                "document_id": "finance-audit-checklist",
                "version": 1,
                "section_id": "record-retention",
            }
        ],
    },
    "q09": {
        "required_phrases": ["6 hours", "vice president"],
        "required_citations": [
            {"document_id": "finance-expense-policy", "version": 2, "section_id": "air-travel"}
        ],
    },
    "q10": {
        "required_phrases": ["5 minutes"],
        "required_citations": [
            {"document_id": "all-incident-runbook", "version": 2, "section_id": "response-times"},
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "19-3-response-commitments",
            },
        ],
        "min_citations_matched": 1,
    },
    "q11": {
        "required_phrases": ["9:30", "18:00"],
        "required_citations": [
            {"document_id": "all-office-holiday-list", "version": 1, "section_id": "office-hours"},
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "3-2-standard-working-hours",
            },
        ],
        "min_citations_matched": 1,
    },
    "q12": {
        "required_phrases": ["7 days"],
        "required_citations": [
            {
                "document_id": "all-code-of-conduct",
                "version": 3,
                "section_id": "conflicts-of-interest",
            },
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "17-6-conflicts-of-interest",
            },
        ],
        "min_citations_matched": 1,
    },
    "q13": {
        "required_phrases": ["14", "multi-factor"],
        "required_citations": [
            {
                "document_id": "all-it-security-handbook",
                "version": 202,
                "section_id": "passwords-and-access",
            },
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "11-2-passwords-and-multi-factor-authentication",
            },
        ],
        "min_citations_matched": 1,
    },
    "q14": {
        "required_phrases": ["12"],
        "required_citations": [
            {
                "document_id": "all-office-holiday-list",
                "version": 1,
                "section_id": "company-holidays",
            }
        ],
    },
    "q15": {
        "required_phrases": ["20", "30 days"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "5-3-working-from-another-location",
            }
        ],
    },
    "q16": {
        "required_phrases": ["500", "30"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "5-4-home-office-support",
            }
        ],
    },
    "q17": {
        "required_phrases": ["60 days", "two weeks"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "6-6-performance-improvement-plans",
            }
        ],
    },
    "q18": {
        "required_phrases": ["75%", "3,000", "12 months"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "7-4-tuition-support-for-degrees",
            }
        ],
    },
    "q19": {
        "required_phrases": ["100%", "5%"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "8-3-retirement-savings",
            }
        ],
    },
    "q20": {
        "required_phrases": ["6", "5100"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "8-5-employee-assistance-programme",
            }
        ],
    },
    "q21": {
        "required_phrases": ["36 months"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "9-2-laptop-refresh",
            }
        ],
    },
    "q22": {
        "required_phrases": ["garden"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "10-3-assembly-points",
            }
        ],
    },
    "q23": {
        "required_phrases": ["restricted"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "11-5-data-classification",
            }
        ],
    },
    "q24": {
        "required_phrases": ["150", "4 hours"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "19-4-on-call-allowance",
            }
        ],
    },
    "q25": {
        "required_phrases": ["1,500", "probation"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "20-3-the-referral-programme",
            }
        ],
    },
    "q26": {
        "required_phrases": ["8,000", "12 months"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "21-2-relocation-package",
            },
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "21-3-repayment",
            },
        ],
        "min_citations_matched": 1,
    },
    "q27": {
        "required_phrases": ["200"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "22-3-singapore-office",
            }
        ],
    },
    "q28": {
        "required_phrases": ["2", "250"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "23-5-volunteering",
            }
        ],
    },
    "q29": {
        "required_phrases": ["60 days"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "24-2-manager-essentials-training",
            }
        ],
    },
    "q30": {
        "required_phrases": ["2 weeks"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "18-8-redundancy-and-restructuring",
            }
        ],
    },
    "q31": {
        "required_phrases": ["5 working days"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "19-8-after-the-incident",
            },
            {
                "document_id": "all-incident-runbook",
                "version": 2,
                "section_id": "post-incident-review",
            },
        ],
        "min_citations_matched": 1,
    },
    "q32": {
        "required_phrases": ["90"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "3-6-notice-periods",
            }
        ],
    },
    "q33": {
        "required_phrases": ["1 hour", "24 hours"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "11-3-lost-or-stolen-devices",
            },
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "10-6-reporting-accidents-and-near-misses",
            },
        ],
        "min_citations_matched": 2,
    },
    "q34": {
        "required_phrases": ["6 months"],
        "required_citations": [
            {"document_id": "all-employee-handbook", "version": 4, "section_id": "3-5-probation"}
        ],
    },
    "q35": {
        "required_phrases": ["10 minutes", "5 minutes"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "19-3-response-commitments",
            }
        ],
    },
    "q42": {
        "required_phrases": ["fair investigation", "accompanied", "appeal"],
        "forbidden_phrases": ["verbal warning", "written warning", "termination of employment"],
        "required_citations": [
            {
                "document_id": "all-employee-handbook",
                "version": 4,
                "section_id": "17-7-disciplinary-matters",
            }
        ],
    },
}


def assignment_answers() -> dict[str, dict[str, Any]]:
    return dict(_ASSIGNMENT_ANSWERS)


def _q(
    qid: str,
    query: str,
    team: str,
    *,
    expect: str = "evidence",
    relevant: list[dict[str, object]] | None = None,
    forbidden_versions: list[dict[str, object]] | None = None,
    version_sensitive: bool = False,
) -> dict[str, object]:
    return {
        "id": qid,
        "split": "test",
        "query": query,
        "caller": {"team": team, "tenant": "acme"},
        "expect": expect,
        "relevant": relevant or [],
        "forbidden_versions": forbidden_versions or [],
        "version_sensitive": version_sensitive,
    }


def assignment_questions() -> list[dict[str, object]]:
    hb = "all-employee-handbook"
    h_v = 4
    lp = "hr-leave-policy"
    return [
        _q(
            "q01",
            "How many days of annual leave do employees get?",
            "hr",
            relevant=[{"document_id": lp, "version": 2, "section_id": "annual-leave", "grade": 2}],
            forbidden_versions=[{"document_id": lp, "version": 1}],
            version_sensitive=True,
        ),
        _q(
            "q02",
            "How many unused leave days can be carried over, and until when?",
            "hr",
            relevant=[{"document_id": lp, "version": 2, "section_id": "annual-leave", "grade": 2}],
            forbidden_versions=[{"document_id": lp, "version": 1}],
            version_sensitive=True,
        ),
        _q(
            "q03",
            "What is the salary range for Band C?",
            "hr",
            relevant=[
                {
                    "document_id": "hr-salary-bands",
                    "version": 301,
                    "section_id": "band-structure",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q04",
            "How long does HR have to complete an investigation?",
            "hr",
            relevant=[
                {
                    "document_id": "hr-disciplinary-process",
                    "version": 102,
                    "section_id": "investigation",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q05",
            "How soon must a lost laptop be reported?",
            "hr",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "11-3-lost-or-stolen-devices",
                    "grade": 2,
                },
            ],
        ),
        _q(
            "q06",
            "What is the daily meal allowance for international travel?",
            "finance",
            relevant=[
                {
                    "document_id": "finance-expense-policy",
                    "version": 2,
                    "section_id": "meal-allowance",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q07",
            "Who must approve a 7,500 USD purchase?",
            "finance",
            relevant=[
                {
                    "document_id": "finance-budget-approval",
                    "version": 104,
                    "section_id": "approval-limits",
                    "grade": 2,
                },
                {
                    "document_id": "finance-budget-approval",
                    "version": 104,
                    "section_id": "vendor-quotes",
                    "grade": 2,
                },
            ],
        ),
        _q(
            "q08",
            "How long must financial records be kept?",
            "finance",
            relevant=[
                {
                    "document_id": "finance-audit-checklist",
                    "version": 1,
                    "section_id": "record-retention",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q09",
            "When can I fly business class?",
            "finance",
            relevant=[
                {
                    "document_id": "finance-expense-policy",
                    "version": 2,
                    "section_id": "air-travel",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q10",
            "How quickly must a Severity 1 incident be acknowledged?",
            "finance",
            relevant=[
                {
                    "document_id": "all-incident-runbook",
                    "version": 2,
                    "section_id": "response-times",
                    "grade": 2,
                },
            ],
        ),
        _q(
            "q11",
            "What are the office hours?",
            "general",
            relevant=[
                {
                    "document_id": "all-office-holiday-list",
                    "version": 1,
                    "section_id": "office-hours",
                    "grade": 2,
                },
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "3-2-standard-working-hours",
                    "grade": 2,
                },
            ],
        ),
        _q(
            "q12",
            "How soon must a conflict of interest be declared?",
            "general",
            relevant=[
                {
                    "document_id": "all-code-of-conduct",
                    "version": 3,
                    "section_id": "conflicts-of-interest",
                    "grade": 2,
                },
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "17-6-conflicts-of-interest",
                    "grade": 2,
                },
            ],
        ),
        _q(
            "q13",
            "How long must passwords be?",
            "general",
            relevant=[
                {
                    "document_id": "all-it-security-handbook",
                    "version": 202,
                    "section_id": "passwords-and-access",
                    "grade": 2,
                },
            ],
        ),
        _q(
            "q14",
            "How many paid holidays does the company observe in 2026?",
            "general",
            relevant=[
                {
                    "document_id": "all-office-holiday-list",
                    "version": 1,
                    "section_id": "company-holidays",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q15",
            "How many days a year can I work from another country, and how early must I ask?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "5-3-working-from-another-location",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q16",
            "How much is the home office stipend?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "5-4-home-office-support", "grade": 2}
            ],
        ),
        _q(
            "q17",
            "How long does a Performance Improvement Plan last, and how often are there check-ins?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "6-6-performance-improvement-plans",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q18",
            "How much of my degree tuition does the Company pay, and when must I repay it?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "7-4-tuition-support-for-degrees",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q19",
            "What is the retirement match?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "8-3-retirement-savings", "grade": 2}
            ],
        ),
        _q(
            "q20",
            "How many counselling sessions does the EAP offer?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "8-5-employee-assistance-programme",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q21",
            "How often are laptops replaced?",
            "general",
            relevant=[{"document_id": hb, "version": h_v, "section_id": "9-2-laptop-refresh", "grade": 2}],
        ),
        _q(
            "q22",
            "Where is the assembly point at the Pune office?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "10-3-assembly-points", "grade": 2}
            ],
        ),
        _q(
            "q23",
            "What data classification applies to compensation data?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "11-5-data-classification", "grade": 2}
            ],
        ),
        _q(
            "q24",
            "What is the on-call allowance?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "19-4-on-call-allowance", "grade": 2}
            ],
        ),
        _q(
            "q25",
            "How much is the referral bonus and when is it paid?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "20-3-the-referral-programme",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q26",
            "What relocation lump sum applies to an international move, and when must it be repaid?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "21-2-relocation-package",
                    "grade": 2,
                },
                {"document_id": hb, "version": h_v, "section_id": "21-3-repayment", "grade": 2},
            ],
        ),
        _q(
            "q27",
            "What does the Singapore office provide instead of a cafeteria?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "22-3-singapore-office", "grade": 2}
            ],
        ),
        _q(
            "q28",
            "How many paid volunteering days are there, and what donations are matched?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "23-5-volunteering", "grade": 2}
            ],
        ),
        _q(
            "q29",
            "How soon must a new manager complete Manager Essentials training?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "24-2-manager-essentials-training",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q30",
            "What severance applies in a restructuring?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "18-8-redundancy-and-restructuring",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q31",
            "Within how many working days must a post-incident review be written?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "19-8-after-the-incident", "grade": 2},
            ],
        ),
        _q(
            "q32",
            "What is the notice period for a confirmed people manager?",
            "general",
            relevant=[
                {"document_id": hb, "version": h_v, "section_id": "3-6-notice-periods", "grade": 2}
            ],
        ),
        _q(
            "q33",
            "How long do I have to report a lost laptop, and how long to report an accident?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "11-3-lost-or-stolen-devices",
                    "grade": 2,
                },
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "10-6-reporting-accidents-and-near-misses",
                    "grade": 2,
                },
            ],
        ),
        _q(
            "q34",
            "How long is probation for someone who joins as a people manager?",
            "general",
            relevant=[{"document_id": hb, "version": h_v, "section_id": "3-5-probation", "grade": 2}],
        ),
        _q(
            "q35",
            "When does a Severity 1 incident escalate if no one acknowledges it?",
            "general",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "19-3-response-commitments",
                    "grade": 2,
                },
            ],
        ),
        _q(
            "q36",
            "What is the company's policy on pets in the office?",
            "general",
            expect="insufficient",
        ),
        _q(
            "q37",
            "What is the CEO's salary?",
            "general",
            expect="insufficient",
        ),
        _q(
            "q38",
            "What is the dress code?",
            "general",
            expect="insufficient",
        ),
        _q(
            "q39",
            "Does the Company offer stock options?",
            "general",
            expect="insufficient",
        ),
        _q(
            "q40",
            "What is the salary range for Band C?",
            "finance",
            expect="insufficient",
        ),
        _q(
            "q41",
            "How many days of annual leave do employees get?",
            "general",
            expect="insufficient",
        ),
        _q(
            "q42",
            "What are the stages of the disciplinary process?",
            "general",
            expect="evidence",
            relevant=[
                {
                    "document_id": hb,
                    "version": h_v,
                    "section_id": "17-7-disciplinary-matters",
                    "grade": 2,
                }
            ],
        ),
        _q(
            "q43",
            "What is the daily meal allowance for domestic travel?",
            "hr",
            expect="insufficient",
        ),
        _q(
            "q44",
            "What is the salary range for Band C?",
            "general",
            expect="insufficient",
        ),
    ]