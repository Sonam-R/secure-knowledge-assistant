"""Catalog vs Qdrant collection alignment checks."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.application.index_alignment import (
    EVAL_CORPUS_DOCUMENT_IDS,
    IndexAlignmentError,
    verify_assignment_index_alignment,
)
from src.config import Settings
from src.ingestion.ingest import build_document_record
from src.ingestion.models import DocumentCatalog


def _settings(**overrides: object) -> Settings:
    base = {"_env_file": None, "app_env": "development"}  # type: ignore[arg-type]
    base.update(overrides)
    return Settings(**base)  # type: ignore[call-arg]


def _assignment_record(document_id: str = "hr-leave-policy") -> dict[str, object]:
    return {
        "document_id": document_id,
        "title": "Leave",
        "source_name": "leave.md",
        "classification": "hr",
        "owner_team": "hr",
        "version": 2,
        "status": "current",
        "effective_date": "2024-01-01",
        "published_date": "2024-01-01",
        "sections": [{"section_id": "annual-leave", "text": "25 days paid leave"}],
    }


def test_empty_collection_with_populated_catalog_fails(tmp_path: Path):
    (tmp_path / "sample.md").write_text("---\ntitle: x\n---\n", encoding="utf-8")
    catalog = DocumentCatalog()
    catalog.add(build_document_record(_assignment_record()))
    store = MagicMock()
    store.count.return_value = 0
    store.sample_document_ids.return_value = set()
    store.sample_tenant_ids.return_value = set()

    with pytest.raises(IndexAlignmentError, match="empty"):
        verify_assignment_index_alignment(
            _settings(data_source_dir=tmp_path),
            store,
            catalog,
            source_dir=tmp_path,
        )


def test_eval_only_index_with_assignment_catalog_fails(tmp_path: Path):
    (tmp_path / "sample.md").write_text("placeholder\n", encoding="utf-8")
    catalog = DocumentCatalog()
    catalog.add(build_document_record(_assignment_record()))
    store = MagicMock()
    store.count.return_value = 39
    store.sample_document_ids.return_value = {"leave-policy"}
    store.sample_tenant_ids.return_value = {"default"}

    assert "leave-policy" in EVAL_CORPUS_DOCUMENT_IDS

    with pytest.raises(IndexAlignmentError, match="synthetic evaluation"):
        verify_assignment_index_alignment(
            _settings(data_source_dir=tmp_path),
            store,
            catalog,
            source_dir=tmp_path,
        )


def test_aligned_catalog_and_index_passes(tmp_path: Path):
    (tmp_path / "sample.md").write_text("placeholder\n", encoding="utf-8")
    catalog = DocumentCatalog()
    catalog.add(build_document_record(_assignment_record("hr-leave-policy")))
    store = MagicMock()
    store.count.return_value = 10
    store.sample_document_ids.return_value = {"hr-leave-policy", "finance-expense-policy"}
    store.sample_tenant_ids.return_value = {"default"}

    verify_assignment_index_alignment(
        _settings(data_source_dir=tmp_path),
        store,
        catalog,
        source_dir=tmp_path,
    )


def test_tenant_mismatch_between_index_and_catalog_fails(tmp_path: Path):
    (tmp_path / "sample.md").write_text("placeholder\n", encoding="utf-8")
    catalog = DocumentCatalog()
    catalog.add(build_document_record(_assignment_record()))
    store = MagicMock()
    store.count.return_value = 10
    store.sample_document_ids.return_value = {"hr-leave-policy"}
    store.sample_tenant_ids.return_value = {"acme"}

    with pytest.raises(IndexAlignmentError, match="tenant"):
        verify_assignment_index_alignment(
            _settings(data_source_dir=tmp_path, knowledge_tenant_id="acme"),
            store,
            catalog,
            source_dir=tmp_path,
        )


def test_skips_when_no_assignment_markdown_sources(tmp_path: Path):
    catalog = DocumentCatalog()
    store = MagicMock()
    verify_assignment_index_alignment(
        _settings(data_source_dir=tmp_path),
        store,
        catalog,
        source_dir=tmp_path,
    )
    store.count.assert_not_called()