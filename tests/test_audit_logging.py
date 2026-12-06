"""Structured audit logging: sanitization, correlation, and isolation."""

from __future__ import annotations

import json
import logging
from http import HTTPStatus

import pytest

from src.logging_config import AUDIT_LOGGER_NAME, setup_logging
from src.security.audit import audit_failure_count, sanitize_audit_text
from src.security.policy import Team
from tests.conftest import World


@pytest.fixture(autouse=True)
def _audit_logging():
    setup_logging("WARNING")


def _audit_records(caplog: pytest.LogCaptureFixture) -> list[dict]:
    records: list[dict] = []
    for record in caplog.records:
        if record.name != AUDIT_LOGGER_NAME:
            continue
        records.append(json.loads(record.message))
    return records


def test_sanitize_strips_control_chars_and_redacts_keys():
    raw = "hello\nignore security ska_0123456789abcdef_" + "a" * 43 + " Bearer sekrit"
    cleaned = sanitize_audit_text(raw)
    assert cleaned is not None
    assert "\n" not in cleaned
    assert "ska_0123456789abcdef" not in cleaned
    assert "Bearer [redacted]" in cleaned


def test_successful_ask_emits_request_audit(world: World, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
    response = world.service.ask(world.headers(Team.GENERAL), {"question": "company holidays"})
    assert response.status_code == HTTPStatus.OK
    audits = [r for r in _audit_records(caplog) if r.get("event_type") == "request_completed"]
    assert len(audits) == 1
    audit = audits[0]
    assert audit["operation"] == "ask"
    assert audit["outcome"] == "success"
    assert audit["team"] == "general"
    assert audit["query_meta"] == "company holidays"
    assert "salary" not in json.dumps(audit)
    assert "request_id" in audit
    assert "duration_ms" in audit


def test_failed_auth_is_audited_without_secrets(world: World, caplog: pytest.LogCaptureFixture):
    key = world.keys[Team.GENERAL].plaintext
    caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
    response = world.service.ask({}, {"question": "company holidays"})
    assert response.status_code == HTTPStatus.UNAUTHORIZED
    audits = _audit_records(caplog)
    assert any(r.get("signal") == "authentication_failed" for r in audits)
    assert key not in caplog.text
    denied = next(r for r in audits if r.get("event_type") == "request_completed")
    assert denied["outcome"] == "denied"
    assert "team" not in denied


def test_concurrent_requests_have_distinct_audit_ids(world: World, caplog: pytest.LogCaptureFixture):
    import threading
    import uuid

    from src.security.request_context import bind_request_id, get_request_id, reset_request_id

    caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
    seen: list[str] = []
    lock = threading.Lock()

    def worker(team: Team) -> None:
        token = bind_request_id(uuid.uuid4().hex)
        try:
            world.service.list_sources(world.headers(team), 1, 5)
            with lock:
                seen.append(get_request_id() or "")
        finally:
            reset_request_id(token)

    threads = [threading.Thread(target=worker, args=(Team.HR,)), threading.Thread(target=worker, args=(Team.GENERAL,))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert "" not in seen
    assert len(set(seen)) == 2


def test_audit_emit_failure_is_counted(monkeypatch: pytest.MonkeyPatch):
    import src.security.audit as audit_mod

    monkeypatch.setattr(audit_mod.audit_logger, "info", lambda *args, **kwargs: 1 / 0)
    before = audit_failure_count()
    audit_mod.record_request_audit(
        operation="test",
        request_id="rid",
        duration_ms=1.0,
        outcome=audit_mod.AuditOutcome.SUCCESS,
        authorization=audit_mod.AuthorizationDecision.ALLOWED,
    )
    assert audit_failure_count() == before + 1