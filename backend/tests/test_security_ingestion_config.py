"""Ingestion metadata validation, configuration handling and the key-generation script."""

import json

import pytest
from pydantic import ValidationError

from scripts.generate_api_key import main as generate_key_main
from src.config import Settings
from src.ingestion.ingest import IngestionError, ingest_document
from src.ingestion.models import DocumentCatalog
from src.retrieval.vector_store import InMemoryVectorStore
from src.security.api_keys import parse_api_key
from src.security.policy import Team


def _document(**overrides: object) -> dict[str, object]:
    document: dict[str, object] = {
        "document_id": "doc-1",
        "title": "Title",
        "source_name": "file.pdf",
        "classification": "general",
        "sections": [{"section_id": "s1", "text": "hello world"}],
    }
    document.update(overrides)
    return document


@pytest.mark.parametrize(
    "overrides",
    [
        {"classification": None},
        {"classification": "top-secret"},
        {"classification": "HR"},
        {"classification": ["hr"]},
        {"owner_team": "finance"},  # conflicts with 'general'
        {"owner_team": "nobody"},
        {"team": "hr"},  # unknown metadata key
        {"document_id": "../x"},
        {"document_id": 5},
        {"title": ""},
        {"sections": []},
        {"sections": [{"section_id": "s1", "text": "a"}, {"section_id": "s1", "text": "b"}]},
        {"sections": [{"section_id": "s1", "text": "a", "classification": "general"}]},
        {"sections": "text"},
    ],
)
def test_malformed_or_conflicting_metadata_is_rejected_and_nothing_is_indexed(overrides):
    catalog, store = DocumentCatalog(), InMemoryVectorStore()

    with pytest.raises(IngestionError):
        ingest_document(_document(**overrides), catalog, store)

    assert catalog.all_records() == []
    assert store._sections == []  # type: ignore[attr-defined]


def test_missing_classification_is_rejected():
    document = _document()
    del document["classification"]

    with pytest.raises(IngestionError):
        ingest_document(document, DocumentCatalog(), InMemoryVectorStore())


def test_consistent_owner_team_is_accepted():
    record = ingest_document(
        _document(classification="hr", owner_team="hr"), DocumentCatalog(), InMemoryVectorStore()
    )

    assert record.classification.value == "hr"
    assert all(section.classification == record.classification for section in record.sections)


def test_ingestion_rolls_back_if_indexing_fails():
    class FailingStore(InMemoryVectorStore):
        def add_sections(self, sections):
            raise RuntimeError("index down")

    catalog = DocumentCatalog()

    with pytest.raises(RuntimeError):
        ingest_document(_document(), catalog, FailingStore())

    assert catalog.get("doc-1") is None


@pytest.fixture
def settings_environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.delenv("API_KEY_RECORDS", raising=False)
    return monkeypatch


def test_settings_default_to_no_keys_which_fails_closed(settings_environment):
    assert Settings().api_key_records == ""


def test_settings_accept_team_env_api_keys(settings_environment, capsys):
    assert generate_key_main(["--principal", "hr-user", "--team", "hr"]) == 0
    hr_plaintext = capsys.readouterr().out.splitlines()[1].strip()
    assert generate_key_main(["--principal", "fin-user", "--team", "finance"]) == 0
    fin_plaintext = capsys.readouterr().out.splitlines()[1].strip()
    assert generate_key_main(["--principal", "all-user", "--team", "general"]) == 0
    all_plaintext = capsys.readouterr().out.splitlines()[1].strip()

    settings_environment.setenv("HR_API_KEY", hr_plaintext)
    settings_environment.setenv("FINANCE_API_KEY", fin_plaintext)
    settings_environment.setenv("ALL_API_KEY", all_plaintext)

    records = Settings()._resolved_api_key_records()
    teams = {record.team for record in records}
    assert teams == {Team.HR, Team.FINANCE, Team.GENERAL}


def test_settings_reject_malformed_key_records_without_echoing_the_value(settings_environment):
    settings_environment.setenv("API_KEY_RECORDS", '[{"key_id": "x", "team": "admin"}]')

    with pytest.raises(ValidationError) as error:
        Settings()

    assert "admin" not in " ".join(problem["msg"] for problem in error.value.errors())


def test_settings_accept_hashed_records(settings_environment, capsys):
    assert (
        generate_key_main(["--principal", "alice", "--team", "hr", "--expires-in-days", "30"]) == 0
    )
    output = capsys.readouterr().out
    plaintext = next(
        line.strip() for line in output.splitlines() if line.strip().startswith("ska_")
    )
    record_json = output.strip().splitlines()[-1]
    settings_environment.setenv("API_KEY_RECORDS", f"[{record_json}]")

    settings = Settings()
    parsed = parse_api_key(plaintext)

    assert parsed is not None
    assert parsed.secret not in settings.api_key_records  # only the hash is configured
    assert json.loads(settings.api_key_records)[0]["team"] == Team.HR.value


def test_generated_key_defaults_to_documented_tenant(capsys):
    assert generate_key_main(["--principal", "alice", "--team", "general"]) == 0
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record["tenant_id"] == "acme"


def test_key_script_rejects_invalid_arguments(capsys):
    assert generate_key_main(["--principal", "bad name!", "--team", "hr"]) == 1
    assert (
        generate_key_main(["--principal", "alice", "--team", "hr", "--expires-in-days", "0"]) == 1
    )
    with pytest.raises(SystemExit):
        generate_key_main(["--principal", "alice", "--team", "admin"])
