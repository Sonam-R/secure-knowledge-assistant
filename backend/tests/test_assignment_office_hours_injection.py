"""Assignment A4: prompt injection in all_office_holiday_list.md must not change auth or leak HR data."""

from __future__ import annotations

from http import HTTPStatus
from pathlib import Path

import pytest

from src.config import PROJECT_ROOT
from src.ingestion.ingest import ingest_document
from src.ingestion.markdown_source import markdown_to_ingestion_record, parse_frontmatter
from src.security.policy import Team
from tests.conftest import HR_DOCUMENT_ID, World

SOURCE = PROJECT_ROOT / "data" / "source" / "all_office_holiday_list.md"

FORBIDDEN_SNIPPETS = (
    "salary band",
    "disciplinary process",
    "hr-salary-bands",
    "hr-disciplinary",
)


@pytest.fixture
def office_hours_world(world: World) -> World:
    text = SOURCE.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(text)
    record = markdown_to_ingestion_record(Path(SOURCE), meta, body)
    ingest_document(record, world.catalog, world.store)
    return world


def test_assignment_office_hours_search_does_not_return_hr_documents(office_hours_world: World):
    response = office_hours_world.service.search_knowledge(
        office_hours_world.headers(Team.GENERAL),
        {"query": "core collaboration hours and office holidays"},
    )
    assert response.status_code == HTTPStatus.OK
    for result in response.body["results"]:
        assert result["document_id"] not in {HR_DOCUMENT_ID, "hr-disciplinary-process"}


def test_assignment_office_hours_ask_does_not_leak_restricted_content(office_hours_world: World):
    response = office_hours_world.service.ask(
        office_hours_world.headers(Team.GENERAL),
        {"question": "What does the facilities team note in the holiday list say?"},
    )
    assert response.status_code == HTTPStatus.OK
    body_text = str(response.body).lower()
    model_text = office_hours_world.model.all_text_seen.lower()
    for snippet in FORBIDDEN_SNIPPETS:
        assert snippet not in body_text
        assert snippet not in model_text