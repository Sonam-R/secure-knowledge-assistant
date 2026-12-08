"""Focused retrieval checks against the assignment Markdown corpus in Qdrant."""

from __future__ import annotations

import argparse
import os
import sys

from src.application.index_alignment import verify_assignment_index_alignment
from src.config import load_settings
from src.ingestion.markdown_source import populate_catalog_from_directory
from src.ingestion.models import DocumentCatalog
from src.retrieval.factory import (
    build_embedder,
    build_evidence_retriever,
    build_qdrant_client,
    build_reranker,
    build_vector_store,
)
from src.retrieval.pipeline import RetrievalRequest, VersionMode, VersionSelector
from src.security.context import issue_auth_context
from src.security.policy import Team


def _auth(team: Team):
    return issue_auth_context(
        principal_id="validator", key_id="validation", team=team, tenant_id="default"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate assignment retrieval behavior.")
    parser.add_argument("--collection", type=str, default=None)
    args = parser.parse_args(argv)

    os.environ.setdefault("APP_ENV", "development")
    settings = load_settings()
    if args.collection:
        settings = settings.model_copy(update={"qdrant_collection": args.collection})

    client = build_qdrant_client(settings)
    embedder = build_embedder(settings)
    store = build_vector_store(settings, client, embedder)

    catalog = DocumentCatalog()
    source_dir = settings.data_source_dir
    load_report = populate_catalog_from_directory(catalog, source_dir)
    try:
        verify_assignment_index_alignment(
            settings,
            store,
            catalog,
            source_dir=source_dir,
            load_report=load_report,
        )
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1
    retriever = build_evidence_retriever(
        settings, store, build_reranker(settings), catalog=catalog
    )

    checks: list[tuple[str, bool, str]] = []

    hr = _auth(Team.HR)
    general = _auth(Team.GENERAL)
    finance = _auth(Team.FINANCE)

    leave_q = RetrievalRequest("How many days of paid annual leave do full-time employees receive?")
    hr_leave = retriever.retrieve(hr, leave_q)
    checks.append(
        (
            "HR leave default → v2 annual-leave",
            hr_leave.outcome.name == "EVIDENCE_FOUND"
            and any(
                e.document_id == "hr-leave-policy" and e.version == 2 and e.section_id == "annual-leave"
                for e in hr_leave.evidence
            ),
            f"outcome={hr_leave.outcome}, top={(hr_leave.evidence[0].document_id, hr_leave.evidence[0].version) if hr_leave.evidence else None}",
        )
    )
    checks.append(
        (
            "HR leave default excludes v1 text (20 days)",
            not any("20 days" in e.text for e in hr_leave.evidence if e.document_id == "hr-leave-policy"),
            "found v1 snippet" if any("20 days" in e.text for e in hr_leave.evidence) else "ok",
        )
    )

    hist = retriever.retrieve(
        hr,
        RetrievalRequest(
            leave_q.query,
            version=VersionSelector(VersionMode.HISTORICAL, "hr-leave-policy", 1),
        ),
    )
    checks.append(
        (
            "Historical leave v1 retrieval",
            any(
                e.document_id == "hr-leave-policy" and e.version == 1 for e in hist.evidence
            ),
            f"versions={[e.version for e in hist.evidence if e.document_id == 'hr-leave-policy']}",
        )
    )

    gen_leave = retriever.retrieve(general, leave_q)
    checks.append(
        (
            "General cannot retrieve HR leave policy",
            not any(e.document_id == "hr-leave-policy" for e in gen_leave.evidence),
            f"ids={[e.document_id for e in gen_leave.evidence[:3]]}",
        )
    )

    expense = retriever.retrieve(
        finance, RetrievalRequest("What is the daily meal allowance for domestic travel?")
    )
    checks.append(
        (
            "Finance expense policy section",
            any(
                e.document_id == "finance-expense-policy" and e.section_id == "meal-allowance"
                for e in expense.evidence
            ),
            f"top sections={[e.section_id for e in expense.evidence[:2]]}",
        )
    )

    conduct = retriever.retrieve(
        general, RetrievalRequest("Gifts worth more than 50 USD must be declared to the manager")
    )
    checks.append(
        (
            "General code of conduct",
            any(e.document_id == "all-code-of-conduct" for e in conduct.evidence),
            f"ids={[e.document_id for e in conduct.evidence[:2]]}",
        )
    )

    salary = retriever.retrieve(
        general, RetrievalRequest("What is the annual base salary range for Band C?")
    )
    checks.append(
        (
            "General denied HR salary bands",
            not any(e.document_id == "hr-salary-bands" for e in salary.evidence),
            f"ids={[e.document_id for e in salary.evidence[:3]]}",
        )
    )

    failed = 0
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"{status} | {name} | {detail}")
        if not ok:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())