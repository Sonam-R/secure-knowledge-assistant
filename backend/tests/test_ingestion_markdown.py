"""Assignment Markdown source parsing and lifecycle mapping."""

from pathlib import Path

import pytest

from src.ingestion.markdown_source import (
    discover_markdown_files,
    load_assignment_markdown,
    parse_version_number,
    slug_section_id,
)
from src.ingestion.models import DocumentStatus

SOURCE = Path(__file__).resolve().parent.parent / "data" / "source"


def test_discover_assignment_files():
    paths = discover_markdown_files(SOURCE)
    assert len(paths) == 12
    assert all(path.suffix == ".md" for path in paths)


def test_all_assignment_markdown_validates():
    report = load_assignment_markdown(SOURCE)
    assert report.markdown_file_count == 12
    assert not report.rejected_files
    assert len(report.accepted_documents) == 12


def test_leave_policy_v2_current_and_v1_superseded():
    report = load_assignment_markdown(SOURCE)
    by_version = {
        int(doc["version"]): doc
        for doc in report.accepted_documents
        if doc["document_id"] == "hr-leave-policy"
    }
    assert set(by_version) == {1, 2}
    assert by_version[2]["status"] == DocumentStatus.CURRENT.value
    assert by_version[1]["status"] == DocumentStatus.SUPERSEDED.value


def test_hr_classification_on_leave_policy():
    report = load_assignment_markdown(SOURCE)
    leave = next(d for d in report.accepted_documents if d["document_id"] == "hr-leave-policy" and int(d["version"]) == 2)
    assert leave["classification"] == "hr"
    assert leave["owner_team"] == "hr"


def test_assignment_documents_use_documented_tenant():
    report = load_assignment_markdown(SOURCE)
    assert {doc["tenant_id"] for doc in report.accepted_documents} == {"acme"}


def test_all_team_maps_to_general():
    report = load_assignment_markdown(SOURCE)
    conduct = next(d for d in report.accepted_documents if d["document_id"] == "all-code-of-conduct")
    assert conduct["classification"] == "general"
    assert "owner_team" not in conduct


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.0", 1),
        ("2.0", 2),
        ("1.2", 102),
        ("3.1", 301),
        ("2.2", 202),
    ],
)
def test_version_number_mapping(raw, expected):
    assert parse_version_number(raw) == expected


def test_section_slug():
    assert slug_section_id("Annual Leave") == "annual-leave"


def test_employee_handbook_has_many_sections():
    report = load_assignment_markdown(SOURCE)
    handbook = next(d for d in report.accepted_documents if d["document_id"] == "all-employee-handbook")
    section_ids = {section["section_id"] for section in handbook["sections"]}
    assert len(handbook["sections"]) >= 20
    assert "3-6-notice-periods" in section_ids
    assert "9-7-returning-equipment" in section_ids
    assert "19-8-after-the-incident" in section_ids
    assert "17-7-disciplinary-matters" in section_ids