"""Authentication: turn an `Authorization: Bearer <key>` header into a trusted AuthContext.

Authentication answers "who is calling?". It never decides what they may read; that is the
job of src/security/policy.py. The key comes ONLY from the Authorization header; this API
has no parameter through which a query string, body, tool argument or prompt could supply one.
"""

import hmac
from collections.abc import Callable, Mapping
from datetime import UTC, datetime

from src.security.api_keys import ApiKeyStore, hash_secret, parse_api_key
from src.security.audit import SecurityEvent, log_security_event
from src.security.context import AuthContext, issue_auth_context
from src.security.errors import AuthenticationError, InternalSecurityError
from src.security.policy import parse_team, parse_tenant

AUTHORIZATION_HEADER = "authorization"
BEARER_SCHEME = "bearer"
MAX_HEADER_LENGTH = 512

# Compared against when the key_id is unknown, so lookups of valid and invalid IDs cost the same.
_DUMMY_HASH = hash_secret("unknown-key-placeholder")


def _extract_bearer_token(headers: Mapping[str, str]) -> str:
    """Case-insensitive header lookup; returns the token or raises AuthenticationError."""
    values = [value for name, value in headers.items() if name.lower() == AUTHORIZATION_HEADER]
    if len(values) != 1:  # missing, or ambiguous duplicates
        raise AuthenticationError("missing_or_duplicate_authorization_header")
    header = values[0]
    if not isinstance(header, str) or len(header) > MAX_HEADER_LENGTH:
        raise AuthenticationError("malformed_authorization_header")
    scheme, separator, token = header.partition(" ")
    if not separator or scheme.lower() != BEARER_SCHEME or not token or " " in token:
        raise AuthenticationError("malformed_authorization_header")
    return token


class Authenticator:
    """Validates API keys against server-side storage and issues trusted contexts."""

    def __init__(
        self,
        store: ApiKeyStore,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._store = store
        self._clock = clock

    def authenticate(self, headers: Mapping[str, str]) -> AuthContext:
        """Return a trusted context or raise AuthenticationError (HTTP 401).

        Every failure mode raises the same exception type with the same public message; the
        specific `reason` is only for audit logs. Storage failures fail closed (HTTP 500).
        """
        try:
            return self._authenticate(headers)
        except AuthenticationError as error:
            log_security_event(SecurityEvent.AUTHENTICATION_FAILED, reason=error.reason)
            raise
        except InternalSecurityError:
            raise
        except Exception as error:
            log_security_event(SecurityEvent.FAIL_CLOSED, reason="authentication_backend_failure")
            raise InternalSecurityError("authentication_backend_failure") from error

    def _authenticate(self, headers: Mapping[str, str]) -> AuthContext:
        parsed = parse_api_key(_extract_bearer_token(headers))
        if parsed is None:
            raise AuthenticationError("malformed_key")

        record = self._store.get_by_key_id(parsed.key_id)
        expected_hash = record.key_hash if record is not None else _DUMMY_HASH
        hash_matches = hmac.compare_digest(hash_secret(parsed.secret), expected_hash)
        if record is None or not hash_matches:
            raise AuthenticationError("unknown_or_invalid_key")
        if record.revoked:
            raise AuthenticationError("revoked_key")
        if record.expires_at is not None and record.expires_at <= self._clock():
            raise AuthenticationError("expired_key")

        # The team is read from the stored record only, and re-validated against the policy.
        context = issue_auth_context(
            principal_id=record.principal_id,
            key_id=record.key_id,
            team=parse_team(record.team),
            tenant_id=parse_tenant(record.tenant_id),
        )
        log_security_event(
            SecurityEvent.AUTHENTICATION_SUCCEEDED,
            principal_id=record.principal_id,
            key_id=record.key_id,
            team=context.team.value,
        )
        return context
