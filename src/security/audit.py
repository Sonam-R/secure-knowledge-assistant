"""Safe security-event logging.

Only an allow-list of non-sensitive fields can be logged. API keys, document content,
questions and document titles/IDs are never accepted here.
"""

import logging
from enum import StrEnum

audit_logger = logging.getLogger("src.security.audit")

# Fields that are safe to log. Anything else is silently dropped.
_ALLOWED_FIELDS = frozenset({"reason", "principal_id", "key_id", "team", "operation", "status"})


class SecurityEvent(StrEnum):
    AUTHENTICATION_FAILED = "authentication_failed"
    AUTHENTICATION_SUCCEEDED = "authentication_succeeded"
    ACCESS_DENIED = "access_denied"
    FAIL_CLOSED = "fail_closed"
    KEY_REVOKED = "key_revoked"
    KEY_ROTATED = "key_rotated"
    REQUEST_REJECTED = "request_rejected"


def log_security_event(event: SecurityEvent, **fields: str) -> None:
    """Log an event using only allow-listed fields."""
    safe = {name: value for name, value in fields.items() if name in _ALLOWED_FIELDS}
    details = " ".join(f"{name}={value}" for name, value in sorted(safe.items()))
    level = logging.INFO if event == SecurityEvent.AUTHENTICATION_SUCCEEDED else logging.WARNING
    audit_logger.log(level, "security_event=%s %s", event.value, details)
