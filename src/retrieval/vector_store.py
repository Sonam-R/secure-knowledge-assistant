"""Vector store abstraction with a MANDATORY metadata filter.

`search` has no unfiltered form: the filter is a required argument, so there is no API call
that retrieves without an authorization scope. A backend must apply the filter natively,
BEFORE ranking, or report `supports_metadata_filter = False` so retrieval fails closed.

Production backend: `qdrant_store.QdrantVectorStore`. `InMemoryVectorStore` below is a
keyword-matching test double that remains only to exercise the Milestone 2 security tests
without an embedding model; it is not wired into any production path.
"""

import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Protocol

from src.ingestion.models import DocumentStatus
from src.security.policy import DocumentClassification

CLASSIFICATION_METADATA_KEY = "classification"
TENANT_METADATA_KEY = "tenant_id"
STATUS_METADATA_KEY = "status"
VERSION_METADATA_KEY = "version"
EFFECTIVE_METADATA_KEY = "effective_ord"  # date.toordinal(), so it can be range-filtered
EXPIRES_METADATA_KEY = "expires_ord"
PUBLISHED_METADATA_KEY = "published_ord"
TITLE_METADATA_KEY = "title"
SOURCE_METADATA_KEY = "source_name"
OWNER_TEAM_METADATA_KEY = "owner_team"
DOCUMENT_ID_PAYLOAD_KEY = "document_id"
SECTION_ID_PAYLOAD_KEY = "section_id"

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class LifecycleFilter:
    """Which lifecycle states may be returned, evaluated natively by the store.

    `as_of` and `apply_date_window` implement: effective_date <= as_of < expires_date.
    Historical lookups of a specific version turn the window off (an old version's window
    has legitimately passed) but still name the exact document and version.
    """

    statuses: frozenset[DocumentStatus]
    as_of: date
    apply_date_window: bool = True
    document_id: str | None = None
    version: int | None = None


@dataclass(frozen=True)
class RetrievalFilter:
    """Mandatory pre-retrieval filter. Built only from the server-issued AuthContext."""

    allowed_classifications: frozenset[DocumentClassification]
    tenant_id: str | None = None
    lifecycle: LifecycleFilter | None = None


@dataclass(frozen=True)
class IndexedSection:
    """One indexed chunk. `metadata` is raw store metadata and is never trusted blindly."""

    document_id: str
    section_id: str
    text: str
    metadata: Mapping[str, object] = field(default_factory=dict)
    chunk_id: str = ""
    score: float | None = None  # vector-similarity score from the store (not a rerank score)


class VectorStore(Protocol):
    supports_metadata_filter: bool

    def add_sections(self, sections: list[IndexedSection]) -> None: ...

    def remove_document(self, document_id: str, version: int | None = None) -> None: ...

    def update_document_status(
        self, document_id: str, version: int, status: DocumentStatus
    ) -> None: ...

    def search(
        self, query: str, metadata_filter: RetrievalFilter, top_k: int
    ) -> list[IndexedSection]: ...


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def lifecycle_matches(item: IndexedSection, lifecycle: LifecycleFilter) -> bool:
    """Pure predicate equivalent to the store-native lifecycle filter.

    Used by the in-memory store and by post-retrieval verification. Missing, null or
    malformed lifecycle metadata never matches (fail closed).
    """
    metadata = item.metadata
    status = metadata.get(STATUS_METADATA_KEY)
    version = _int_or_none(metadata.get(VERSION_METADATA_KEY))
    if not isinstance(status, str) or status not in {s.value for s in lifecycle.statuses}:
        return False
    if version is None:
        return False
    if lifecycle.document_id is not None and item.document_id != lifecycle.document_id:
        return False
    if lifecycle.version is not None and version != lifecycle.version:
        return False
    if lifecycle.apply_date_window:
        today = lifecycle.as_of.toordinal()
        effective = _int_or_none(metadata.get(EFFECTIVE_METADATA_KEY))
        expires_raw = metadata.get(EXPIRES_METADATA_KEY)
        expires = _int_or_none(expires_raw)
        if effective is None or effective > today:
            return False
        if expires_raw is not None and (expires is None or expires <= today):
            return False
    return True


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_PATTERN.findall(text.lower()))


class InMemoryVectorStore:
    """Deterministic keyword-overlap TEST DOUBLE (see module docstring)."""

    supports_metadata_filter: bool = True

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sections: list[IndexedSection] = []

    def add_sections(self, sections: list[IndexedSection]) -> None:
        with self._lock:
            self._sections.extend(sections)

    def remove_document(self, document_id: str, version: int | None = None) -> None:
        """Remove one version of a document, or every version when `version` is None."""
        with self._lock:
            self._sections = [
                item
                for item in self._sections
                if not (
                    item.document_id == document_id
                    and (version is None or item.metadata.get(VERSION_METADATA_KEY) == version)
                )
            ]

    def update_document_status(
        self, document_id: str, version: int, status: DocumentStatus
    ) -> None:
        with self._lock:
            self._sections = [
                replace(item, metadata={**item.metadata, STATUS_METADATA_KEY: status.value})
                if item.document_id == document_id
                and item.metadata.get(VERSION_METADATA_KEY) == version
                else item
                for item in self._sections
            ]

    def search(
        self, query: str, metadata_filter: RetrievalFilter, top_k: int
    ) -> list[IndexedSection]:
        if not isinstance(metadata_filter, RetrievalFilter):
            raise TypeError("a RetrievalFilter is required")
        allowed_values = {item.value for item in metadata_filter.allowed_classifications}
        with self._lock:
            snapshot = list(self._sections)
        # Filter FIRST. Missing, null, malformed or unknown metadata never matches.
        candidates = [
            item
            for item in snapshot
            if isinstance(item.metadata.get(CLASSIFICATION_METADATA_KEY), str)
            and item.metadata[CLASSIFICATION_METADATA_KEY] in allowed_values
            and (
                metadata_filter.tenant_id is None
                or item.metadata.get(TENANT_METADATA_KEY) == metadata_filter.tenant_id
            )
            and (
                metadata_filter.lifecycle is None
                or lifecycle_matches(item, metadata_filter.lifecycle)
            )
        ]
        query_tokens = _tokens(query)
        scored = [(len(query_tokens & _tokens(item.text)), item) for item in candidates]
        ranked = sorted(
            (pair for pair in scored if pair[0] > 0),
            key=lambda pair: (-pair[0], pair[1].document_id, pair[1].section_id),
        )
        return [item for _, item in ranked[:top_k]]
