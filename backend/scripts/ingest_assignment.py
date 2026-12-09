"""Ingest assignment Markdown from data/source into Qdrant.

Usage:
    python -m scripts.ingest_assignment --inventory          # validate only
    python -m scripts.ingest_assignment --reset-collection  # drop + rebuild index
    python -m scripts.ingest_assignment --collection assignment_chunks

Default source directory: DATA_SOURCE_DIR or data/source.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path

from src.config import PROJECT_ROOT, load_settings
from src.ingestion.ingest import IngestionError, ingest_document
from src.ingestion.markdown_source import (
    duplicate_document_keys,
    discover_markdown_files,
    load_assignment_markdown,
)
from src.ingestion.models import DocumentCatalog, DocumentStatus
from src.retrieval.factory import (
    build_embedder,
    build_qdrant_client,
    build_vector_store,
    chunking_config,
)

logger = logging.getLogger(__name__)


def _print_inventory(report) -> None:
    print(f"Markdown files discovered: {report.markdown_file_count}")
    print(f"{'File':<40} {'doc_id':<28} {'team':<8} {'ver':<6} {'status':<12} {'sections':>8}")
    print("-" * 110)
    for row in report.rows:
        name = row.path.name[:39]
        doc = (row.document_id or "-")[:27]
        team = (row.team or "-")[:7]
        ver = row.version or "-"
        status = (row.status or "-")[:11]
        sec = row.section_count if row.section_count else "-"
        flag = " REJECT" if row.errors else ""
        print(f"{name:<40} {doc:<28} {team:<8} {ver:<6} {status:<12} {sec:>8}{flag}")
        for err in row.errors:
            print(f"    ERROR: {err}")
        for warn in row.warnings:
            print(f"    WARN: {warn}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest assignment Markdown into Qdrant.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="directory of *.md files (default: settings.data_source_dir)",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Qdrant collection name (default: settings.qdrant_collection)",
    )
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="print validation inventory and exit (no indexing)",
    )
    parser.add_argument(
        "--reset-collection",
        action="store_true",
        help="delete the target collection before ingest (removes prior synthetic data in that collection)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "assignment_ingest_report.json",
        help="write JSON summary",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    os.environ.setdefault("APP_ENV", "development")
    settings = load_settings()
    source_dir = args.source_dir or settings.data_source_dir
    if args.collection:
        settings = settings.model_copy(update={"qdrant_collection": args.collection})

    md_files = discover_markdown_files(source_dir)
    if not md_files:
        print(f"No Markdown files under {source_dir}", file=sys.stderr)
        return 1

    report = load_assignment_markdown(source_dir, tenant_id=settings.knowledge_tenant_id)
    _print_inventory(report)

    dupes = duplicate_document_keys(report.accepted_documents)
    if dupes:
        print(f"Duplicate document keys in source: {dupes}", file=sys.stderr)
        return 1

    if report.rejected_files:
        print(f"\nRejected: {len(report.rejected_files)} file(s). Fix errors before ingest.", file=sys.stderr)
        return 1 if not args.inventory else 2

    leave_versions = [
        (int(d["version"]), str(d["status"]))
        for d in report.accepted_documents
        if d["document_id"] == "hr-leave-policy"
    ]
    print(f"\nLeave Policy versions in corpus: {leave_versions}")

    if args.inventory:
        return 0

    embedder = build_embedder(settings)
    client = build_qdrant_client(settings)
    store = build_vector_store(settings, client, embedder)

    prior_count: int | None = None
    if hasattr(store, "count"):
        try:
            store.ensure_collection()
            prior_count = store.count()
        except Exception:
            prior_count = None

    if args.reset_collection:
        logger.warning(
            "Resetting collection %s (prior vector points: %s)",
            settings.qdrant_collection,
            prior_count,
        )
        store.delete_collection()
    store.ensure_collection()

    catalog = DocumentCatalog()
    chunking = chunking_config(settings)
    ingested = 0
    sections_total = 0
    failures: list[dict[str, str]] = []

    before = store.count() if hasattr(store, "count") else None

    for raw in report.accepted_documents:
        try:
            record = ingest_document(raw, catalog, store, chunking)
            ingested += 1
            sections_total += len(record.sections)
        except (IngestionError, Exception) as error:
            failures.append(
                {
                    "source_name": str(raw.get("source_name")),
                    "document_id": str(raw.get("document_id")),
                    "error": str(error),
                }
            )

    # Chunk count from store delta
    after = store.count() if hasattr(store, "count") else None
    chunk_indexed = (after - before) if (after is not None and before is not None) else after

    status_counts = Counter(
        str(doc["status"]) for doc in report.accepted_documents if "status" in doc
    )
    summary = {
        "source_dir": str(source_dir),
        "collection": settings.qdrant_collection,
        "markdown_files": report.markdown_file_count,
        "documents_accepted": len(report.accepted_documents),
        "documents_ingested": ingested,
        "documents_failed": len(failures),
        "sections_total": sections_total,
        "vector_points_before": prior_count,
        "vector_points_after": after,
        "vector_points_added": chunk_indexed,
        "status_counts": dict(status_counts),
        "leave_policy_versions": leave_versions,
        "failures": failures,
        "rejected_files": [
            {"path": str(path), "reason": reason} for path, reason in report.rejected_files
        ],
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    if failures:
        return 1
    logger.info("Ingest report written to %s", args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())