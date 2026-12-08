"""Structured security audit logging (JSON, allow-listed fields, sanitized metadata).

Operational application logs use the default format from `logging_config.py`.
Security audit records use the `src.security.audit` logger with JSON lines.

Failure policy: if emitting an audit record fails, a minimal fallback line is written to
stderr and an in-process failure counter is incremented. Audit failures never skip
authorization and never raise into request handlers.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
import unicodedata
from datetime import UTC, datetime
from enum import StrEnum

from src.security.context import AuthContext

audit_logger = logging.getLogger("src.security.audit")

MAX_AUDIT_QUERY_LENGTH = 200
_BEARER_PATTERN = re.compile(r"bearer\s+\S+", re.IGNORECASE)
_API_KEY_PATTERN = re.compile(r"ska_[0-9a-f]{16}_[A-Za-z0-9_-]{10,}", re.IGNORECASE)
_CONTROL_PATTERN = re.compile(r"[\x00-\x1f\x7f-\x9f]")

_audit_failure_lock = threading.Lock()
_audit_failure_count = 0

# Legacy allow-list for point-in-time security signals (no query text).
_LEGACY_ALLOWED_FIELDS = frozenset({"reason", "principal_id", "key_id", "team", "operation", "status"})


class SecurityEvent(StrEnum):
    AUTHENTICATION_FAILED = "authentication_failed"
    AUTHENTICATION_SUCCEEDED = "authentication_succeeded"
    ACCESS_DENIED = "access_denied"
    FAIL_CLOSED = "fail_closed"
    KEY_REVOKED = "key_revoked"
    KEY_ROTATED = "key_rotated"
    REQUEST_REJECTED = "request_rejected"


class AuditOutcome(StrEnum):
    SUCCESS = "success"
    DENIED = "denied"
    VALIDATION_FAILURE = "validation_failure"
    SYSTEM_FAILURE = "system_failure"


class AuthorizationDecision(StrEnum):
    ALLOWED = "allowed"
    DENIED = "denied"
    NOT_APPLICABLE = "not_applicable"


def audit_failure_count() -> int:
    with _audit_failure_lock:
        return _audit_failure_count


def sanitize_audit_text(value: object) -> str | None:
    """Redact secrets and make untrusted text safe for audit metadata fields."""
    if not isinstance(value, str):
        return None
    normalized = unicodedata.normalize("NFKC", value)
    without_controls = _CONTROL_PATTERN.sub(" ", normalized)
    redacted = _API_KEY_PATTERN.sub("[redacted_api_key]", without_controls)
    redacted = _BEARER_PATTERN.sub("Bearer [redacted]", redacted)
    collapsed = " ".join(redacted.split())
    if not collapsed:
        return None
    if len(collapsed) > MAX_AUDIT_QUERY_LENGTH:
        return collapsed[: MAX_AUDIT_QUERY_LENGTH - 3] + "..."
    return collapsed


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _emit_record(record: dict[str, object]) -> None:
    global _audit_failure_count
    try:
        audit_logger.info("%s", json.dumps(record, ensure_ascii=True, sort_keys=True))
    except Exception:  # noqa: BLE001 — audit must not break callers
        with _audit_failure_lock:
            _audit_failure_count += 1
        try:
            fallback = {
                "timestamp": _utc_timestamp(),
                "event_type": "audit_emit_failed",
                "request_id": record.get("request_id"),
                "operation": record.get("operation"),
            }
            sys.stderr.write(json.dumps(fallback, ensure_ascii=True) + "\n")
        except Exception:  # noqa: BLE001
            pass


def record_request_audit(
    *,
    operation: str,
    request_id: str,
    duration_ms: float,
    outcome: AuditOutcome,
    authorization: AuthorizationDecision,
    auth: AuthContext | None = None,
    error_code: str | None = None,
    query: object = None,
) -> None:
    """End-of-request audit record for service operations."""
    record: dict[str, object] = {
        "timestamp": _utc_timestamp(),
        "event_type": "request_completed",
        "request_id": request_id,
        "operation": operation,
        "outcome": outcome.value,
        "authorization": authorization.value,
        "duration_ms": round(max(0.0, duration_ms), 2),
    }
    if auth is not None:
        record["team"] = auth.team.value
        record["tenant_id"] = auth.tenant_id
        record["principal_id"] = auth.principal_id
        record["key_id"] = auth.key_id
    sanitized_query = sanitize_audit_text(query)
    if sanitized_query is not None:
        record["query_meta"] = sanitized_query
    if error_code is not None:
        record["error_code"] = error_code
    _emit_record(record)


def log_security_event(event: SecurityEvent, **fields: str) -> None:
    """Legacy point-in-time security signal (structured JSON, allow-listed fields only)."""
    safe = {
        name: value
        for name, value in fields.items()
        if name in _LEGACY_ALLOWED_FIELDS and value is not None
    }
    record: dict[str, object] = {
        "timestamp": _utc_timestamp(),
        "event_type": "security_signal",
        "signal": event.value,
        **safe,
    }
    _emit_record(record)


def monotonic_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0