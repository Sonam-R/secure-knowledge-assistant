"""Ensure the Qdrant collection matches the assignment document catalog at startup.

The API hydrates its catalog from ``data/source/*.md`` while vectors live in the
configured Qdrant collection. A common failure mode is indexing assignment Markdown into
``knowledge_chunks`` (synthetic eval corpus) while the API points at ``assignment_chunks``,
or leaving ``assignment_chunks`` empty after ``ensure_collection()`` creates it.
"""

from __future__ import annotations

from pathlib import Path

from src.config import Settings
from src.ingestion.markdown_source import MarkdownLoadReport, discover_markdown_files
from src.ingestion.models import DocumentCatalog
from src.retrieval.qdrant_store import QdrantVectorStore

# Document IDs that appear only in evaluation/corpus.json (synthetic regression corpus).
EVAL_CORPUS_DOCUMENT_IDS = frozenset(
    {
        "leave-policy",
        "expense-policy",
        "salary-bands",
        "performance-review",
        "employee-handbook",
        "remote-work-policy",
        "it-security-policy",
        "budget-2026",
        "travel-safety-guidelines",
        "benefits-guide",
        "legacy-benefits",
        "globex-leave-policy",
    }
)


class IndexAlignmentError(RuntimeError):
    """The vector index and document catalog cannot be used together."""


def assignment_sources_present(source_dir: Path) -> bool:
    return bool(discover_markdown_files(source_dir))


def verify_assignment_index_alignment(
    settings: Settings,
    store: QdrantVectorStore,
    catalog: DocumentCatalog,
    *,
    source_dir: Path,
    load_report: MarkdownLoadReport | None = None,
) -> None:
    """Fail fast when assignment Markdown is configured but the index is missing or wrong."""
    if not assignment_sources_present(source_dir):
        return
    records = list(catalog.all_records())
    if not records:
        if load_report and load_report.rejected_files:
            sample = load_report.rejected_files[0]
            raise IndexAlignmentError(
                f"Assignment sources under {source_dir} did not load into the catalog: "
                f"{sample[0].name}: {sample[1]}"
            )
        return

    catalog_ids = {record.document_id for record in records}
    try:
        vector_count = store.count()
        indexed_ids = store.sample_document_ids()
        indexed_tenants = store.sample_tenant_ids()
    except Exception as error:
        raise IndexAlignmentError(
            f"Could not inspect Qdrant collection {settings.qdrant_collection!r}: {error}"
        ) from error

    problems: list[str] = []

    if vector_count == 0:
        problems.append(
            f"Qdrant collection {settings.qdrant_collection!r} is empty but the catalog lists "
            f"{len(records)} assignment document(s). Run:\n"
            f"  python -m scripts.ingest_assignment --reset-collection "
            f"--collection {settings.qdrant_collection}"
        )

    overlap = catalog_ids & indexed_ids
    missing = sorted(catalog_ids - indexed_ids)
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        problems.append(
            f"Catalog document IDs missing from {settings.qdrant_collection!r}: {preview}{suffix}"
        )

    catalog_tenants = {record.tenant_id for record in records}
    if indexed_tenants and catalog_tenants and indexed_tenants != catalog_tenants:
        problems.append(
            f"Collection {settings.qdrant_collection!r} tenant ids {sorted(indexed_tenants)} "
            f"do not match the catalog {sorted(catalog_tenants)}. "
            f"Re-ingest with the same KNOWLEDGE_TENANT_ID "
            f"({settings.knowledge_tenant_id}):\n"
            f"  python -m scripts.ingest_assignment --reset-collection "
            f"--collection {settings.qdrant_collection}"
        )

    eval_ids = indexed_ids & EVAL_CORPUS_DOCUMENT_IDS
    if eval_ids and not overlap:
        sample_eval = ", ".join(sorted(eval_ids)[:4])
        problems.append(
            f"Collection {settings.qdrant_collection!r} contains synthetic evaluation documents "
            f"({sample_eval}) but none of the assignment catalog IDs. "
            f"Run ingest_assignment into {settings.qdrant_collection!r}, or point "
            f"QDRANT_COLLECTION at {settings.evaluation_qdrant_collection!r} only for eval demos."
        )

    if problems:
        raise IndexAlignmentError("\n".join(problems))


__all__ = [
    "EVAL_CORPUS_DOCUMENT_IDS",
    "IndexAlignmentError",
    "assignment_sources_present",
    "verify_assignment_index_alignment",
]