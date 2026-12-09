"""API-key generation, hashing, storage records, revocation and rotation.

Key format:  ska_<key_id>_<secret>
  - key_id : 16 hex chars, a NON-secret lookup handle (safe to log)
  - secret : 43 URL-safe chars (256 bits from `secrets`), shown once at generation time

Only SHA-256(secret) is stored. The secret has 256 bits of entropy, so a fast hash is
appropriate (slow password hashes protect low-entropy secrets, which these are not).
"""

import hashlib
import json
import re
import secrets
import threading
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Protocol

from src.security.audit import SecurityEvent, log_security_event
from src.security.policy import DEFAULT_TENANT_ID, Team, parse_team, parse_tenant

KEY_PREFIX = "ska"
_KEY_PATTERN = re.compile(r"^ska_([0-9a-f]{16})_([A-Za-z0-9_-]{43})$")
_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_PRINCIPAL_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class ApiKeyConfigurationError(ValueError):
    """Key records are malformed. Messages never include key material."""


@dataclass(frozen=True)
class ApiKeyRecord:
    """Server-side record for one key. `team` here is the ONLY source of a caller's team."""

    key_id: str
    principal_id: str
    team: Team
    key_hash: str
    expires_at: datetime | None = None
    revoked: bool = False
    tenant_id: str = DEFAULT_TENANT_ID


@dataclass(frozen=True)
class ParsedApiKey:
    key_id: str
    secret: str


@dataclass(frozen=True)
class GeneratedApiKey:
    """Returned once at generation time. `plaintext` must be handed to the owner and discarded."""

    plaintext: str
    record: ApiKeyRecord


def hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def parse_api_key(raw_key: str) -> ParsedApiKey | None:
    """Return the parsed key, or None if it is malformed."""
    match = _KEY_PATTERN.match(raw_key)
    if match is None:
        return None
    return ParsedApiKey(key_id=match.group(1), secret=match.group(2))


def generate_api_key(
    *,
    principal_id: str,
    team: Team,
    expires_at: datetime | None = None,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> GeneratedApiKey:
    """Create a new random key for a principal/team using a CSPRNG."""
    if _PRINCIPAL_PATTERN.match(principal_id) is None:
        raise ApiKeyConfigurationError("invalid principal_id")
    _require_aware(expires_at)
    key_id = secrets.token_hex(8)
    secret = secrets.token_urlsafe(32)
    record = ApiKeyRecord(
        key_id=key_id,
        principal_id=principal_id,
        team=parse_team(team),
        key_hash=hash_secret(secret),
        expires_at=expires_at,
        tenant_id=parse_tenant(tenant_id),
    )
    return GeneratedApiKey(plaintext=f"{KEY_PREFIX}_{key_id}_{secret}", record=record)


def _require_aware(moment: datetime | None) -> None:
    if moment is not None and moment.tzinfo is None:
        raise ApiKeyConfigurationError("expires_at must be timezone-aware")


class ApiKeyStore(Protocol):
    """Lookup interface so persistent storage can replace the in-memory store."""

    def get_by_key_id(self, key_id: str) -> ApiKeyRecord | None: ...


class InMemoryApiKeyStore:
    """Thread-safe store of hashed key records, with revocation and rotation."""

    def __init__(self, records: list[ApiKeyRecord] | None = None) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, ApiKeyRecord] = {}
        for record in records or []:
            self.add(record)

    def add(self, record: ApiKeyRecord) -> None:
        _validate_record(record)
        with self._lock:
            if record.key_id in self._records:
                raise ApiKeyConfigurationError("duplicate key_id")
            self._records[record.key_id] = record

    def get_by_key_id(self, key_id: str) -> ApiKeyRecord | None:
        with self._lock:
            return self._records.get(key_id)

    def revoke(self, key_id: str) -> bool:
        """Revoke a key. Takes effect on the next request (authentication is per-request)."""
        with self._lock:
            record = self._records.get(key_id)
            if record is None:
                return False
            self._records[key_id] = replace(record, revoked=True)
        log_security_event(SecurityEvent.KEY_REVOKED, key_id=key_id)
        return True

    def rotate(
        self,
        old_key_id: str,
        *,
        expires_at: datetime | None = None,
        revoke_old: bool = True,
    ) -> GeneratedApiKey | None:
        """Issue a replacement key with the SAME principal and team as the old key.

        Rotation takes no team argument on purpose: it can never widen permissions. A team
        change must be an explicit, separate administrative action.
        """
        old_record = self.get_by_key_id(old_key_id)
        if old_record is None or old_record.revoked:
            return None
        generated = generate_api_key(
            principal_id=old_record.principal_id,
            team=old_record.team,
            expires_at=expires_at,
            tenant_id=old_record.tenant_id,
        )
        self.add(generated.record)
        if revoke_old:
            self.revoke(old_key_id)
        log_security_event(SecurityEvent.KEY_ROTATED, key_id=old_key_id)
        return generated


def _validate_record(record: ApiKeyRecord) -> None:
    if re.fullmatch(r"[0-9a-f]{16}", record.key_id) is None:
        raise ApiKeyConfigurationError("invalid key_id")
    if _PRINCIPAL_PATTERN.match(record.principal_id) is None:
        raise ApiKeyConfigurationError("invalid principal_id")
    if _HASH_PATTERN.match(record.key_hash) is None:
        raise ApiKeyConfigurationError("key_hash must be a SHA-256 hex digest")
    parse_team(record.team)  # raises InvalidTeamError (a ValueError) on unknown teams
    parse_tenant(record.tenant_id)  # raises InvalidTenantError (a ValueError)
    _require_aware(record.expires_at)


def record_from_plaintext_api_key(
    plaintext: str,
    *,
    team: Team,
    principal_id: str,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> ApiKeyRecord:
    """Build a server record from a full `ska_<key_id>_<secret>` key (env convenience)."""
    parsed = parse_api_key(plaintext.strip())
    if parsed is None:
        raise ApiKeyConfigurationError("API key must be ska_<16 hex key_id>_<43 char secret>")
    return ApiKeyRecord(
        key_id=parsed.key_id,
        principal_id=principal_id,
        team=parse_team(team),
        key_hash=hash_secret(parsed.secret),
        tenant_id=parse_tenant(tenant_id),
    )


def load_configured_api_key_records(
    *,
    json_records: str,
    hr_api_key: str | None = None,
    finance_api_key: str | None = None,
    all_api_key: str | None = None,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> list[ApiKeyRecord]:
    """Merge JSON hash records with optional HR_API_KEY / FINANCE_API_KEY / ALL_API_KEY env keys."""
    records = load_api_key_records(json_records)
    seen = {record.key_id for record in records}
    env_keys: list[tuple[str | None, Team, str]] = [
        (hr_api_key, Team.HR, "hr"),
        (finance_api_key, Team.FINANCE, "finance"),
        (all_api_key, Team.GENERAL, "all"),
    ]
    for raw, team, label in env_keys:
        if raw is None or not str(raw).strip():
            continue
        record = record_from_plaintext_api_key(
            str(raw).strip(),
            team=team,
            principal_id=f"env-{label}",
            tenant_id=tenant_id,
        )
        if record.key_id in seen:
            raise ApiKeyConfigurationError("duplicate key_id in API key configuration")
        records.append(record)
        seen.add(record.key_id)
    InMemoryApiKeyStore(records)
    return records


def load_api_key_records(raw_json: str) -> list[ApiKeyRecord]:
    """Parse key records from a JSON array (hashes only; plaintext keys are rejected).

    Each item: {"key_id", "principal_id", "team", "key_hash", "expires_at"?, "revoked"?}
    """
    if not raw_json.strip():
        return []
    try:
        items = json.loads(raw_json)
    except json.JSONDecodeError as error:
        raise ApiKeyConfigurationError("API key records are not valid JSON") from error
    if not isinstance(items, list):
        raise ApiKeyConfigurationError("API key records must be a JSON array")
    records: list[ApiKeyRecord] = []
    for item in items:
        if not isinstance(item, dict):
            raise ApiKeyConfigurationError("each API key record must be an object")
        records.append(_record_from_mapping(item))
    # Constructing the store validates every record and rejects duplicate key IDs.
    InMemoryApiKeyStore(records)
    return records


def _record_from_mapping(item: dict[str, object]) -> ApiKeyRecord:
    allowed = {
        "key_id", "principal_id", "team", "key_hash", "expires_at", "revoked", "tenant_id",
    }
    if set(item) - allowed:
        raise ApiKeyConfigurationError("unexpected field in API key record")
    try:
        key_id = item["key_id"]
        principal_id = item["principal_id"]
        key_hash = item["key_hash"]
        team_value = item["team"]
    except KeyError as error:
        raise ApiKeyConfigurationError("API key record is missing a required field") from error
    expires_raw = item.get("expires_at")
    expires_at: datetime | None = None
    if expires_raw is not None:
        if not isinstance(expires_raw, str):
            raise ApiKeyConfigurationError("expires_at must be an ISO-8601 string")
        try:
            parsed = datetime.fromisoformat(expires_raw)
        except ValueError as error:
            raise ApiKeyConfigurationError("expires_at is not a valid ISO-8601 date") from error
        _require_aware(parsed)  # a naive date would silently depend on the server's timezone
        expires_at = parsed.astimezone(UTC)
    revoked = item.get("revoked", False)
    if not isinstance(revoked, bool):
        raise ApiKeyConfigurationError("revoked must be a boolean")
    if not (
        isinstance(key_id, str) and isinstance(principal_id, str) and isinstance(key_hash, str)
    ):
        raise ApiKeyConfigurationError("API key record fields must be strings")
    try:
        team = parse_team(team_value)
        tenant_id = parse_tenant(item.get("tenant_id", DEFAULT_TENANT_ID))
    except ValueError as error:
        raise ApiKeyConfigurationError("API key record has an unknown team or tenant") from error
    return ApiKeyRecord(
        key_id=key_id,
        principal_id=principal_id,
        team=team,
        key_hash=key_hash,
        expires_at=expires_at,
        revoked=revoked,
        tenant_id=tenant_id,
    )
