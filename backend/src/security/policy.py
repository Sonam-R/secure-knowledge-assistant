"""Centralized authorization policy: the single source of truth for access decisions.

Every access decision in the application (retrieval filters, document tools, source listing,
caches) MUST go through this module. It is pure and deterministic: it never reads model
output, request text, or conversation history, and it denies by default.

Access matrix:
    HR      -> HR + GENERAL
    FINANCE -> FINANCE + GENERAL
    GENERAL -> GENERAL only
"""

import re
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from src.security.errors import InternalSecurityError, ResourceNotFoundError


class Team(StrEnum):
    """Teams a server-side identity can belong to."""

    HR = "hr"
    FINANCE = "finance"
    GENERAL = "general"


class DocumentClassification(StrEnum):
    """Classification attached to every document and section at ingestion time."""

    HR = "hr"
    FINANCE = "finance"
    GENERAL = "general"


# Immutable so no code path (or injected LLM output) can widen access at runtime.
_TEAM_ACCESS: Mapping[Team, frozenset[DocumentClassification]] = MappingProxyType(
    {
        Team.HR: frozenset({DocumentClassification.HR, DocumentClassification.GENERAL}),
        Team.FINANCE: frozenset({DocumentClassification.FINANCE, DocumentClassification.GENERAL}),
        Team.GENERAL: frozenset({DocumentClassification.GENERAL}),
    }
)


DEFAULT_TENANT_ID = "default"
# Tenant used by the documented demo keys and by assignment Markdown ingestion.
# Distinct from DEFAULT_TENANT_ID so omitted metadata in tests stays explicit.
DOCUMENTED_TENANT_ID = "acme"
_TENANT_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class InvalidTeamError(ValueError):
    """The value is not a known team."""


class InvalidClassificationError(ValueError):
    """The value is not a known document classification."""


def parse_team(value: object) -> Team:
    """Validate an untrusted value as a Team. Exact match only; raises InvalidTeamError."""
    if isinstance(value, Team):
        return value
    if isinstance(value, str) and value in {team.value for team in Team}:
        return Team(value)
    raise InvalidTeamError("unknown team")


def parse_classification(value: object) -> DocumentClassification:
    """Validate an untrusted value as a classification. Raises InvalidClassificationError."""
    if isinstance(value, DocumentClassification):
        return value
    if isinstance(value, str) and value in {item.value for item in DocumentClassification}:
        return DocumentClassification(value)
    raise InvalidClassificationError("unknown classification")


class InvalidTenantError(ValueError):
    """The value is not a valid tenant identifier."""


def parse_tenant(value: object) -> str:
    """Validate an untrusted tenant identifier (lowercase slug). Raises InvalidTenantError."""
    if isinstance(value, str) and _TENANT_PATTERN.match(value) is not None:
        return value
    raise InvalidTenantError("invalid tenant")


def can_access_tenant(caller_tenant: object, resource_tenant: object) -> bool:
    """Tenants are hard isolation boundaries: exact match only, anything invalid is denied."""
    try:
        return parse_tenant(caller_tenant) == parse_tenant(resource_tenant)
    except InvalidTenantError:
        return False


def permitted_classifications(team: object) -> frozenset[DocumentClassification]:
    """Classifications a team may access. Unknown team -> InternalSecurityError (fail closed)."""
    try:
        return _TEAM_ACCESS[parse_team(team)]
    except InvalidTeamError as error:
        raise InternalSecurityError("policy_unknown_team") from error


def can_access_document(team: object, classification: object) -> bool:
    """True only if both values are valid AND the matrix allows it. Anything else is denied."""
    try:
        return parse_classification(classification) in _TEAM_ACCESS[parse_team(team)]
    except (InvalidTeamError, InvalidClassificationError):
        return False


def can_access_section(
    team: object, document_classification: object, section_classification: object
) -> bool:
    """A section is accessible only if its document AND the section itself are accessible.

    Both classifications must also agree; a conflict means the record is inconsistent and is
    denied rather than guessed at.
    """
    try:
        document_value = parse_classification(document_classification)
        section_value = parse_classification(section_classification)
    except InvalidClassificationError:
        return False
    return document_value == section_value and can_access_document(team, document_value)


def can_view_source(team: object, classification: object) -> bool:
    """Source visibility follows exactly the same rule as document access."""
    return can_access_document(team, classification)


def require_document_access(team: object, classification: object) -> None:
    """Raise the generic not-found error unless access is allowed."""
    if not can_access_document(team, classification):
        raise ResourceNotFoundError("document_access_denied")


def require_section_access(
    team: object, document_classification: object, section_classification: object
) -> None:
    """Raise the generic not-found error unless the section is accessible."""
    if not can_access_section(team, document_classification, section_classification):
        raise ResourceNotFoundError("section_access_denied")
