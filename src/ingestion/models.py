"""Server-side document records. These, not client input, are the authority on classification."""

import threading
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum

from src.security.policy import DEFAULT_TENANT_ID, DocumentClassification, Team


class DocumentStatus(StrEnum):
    """Lifecycle state. Only CURRENT documents (inside their date window) are authoritative."""

    DRAFT = "draft"
    CURRENT = "current"
    SUPERSEDED = "superseded"
    DELETED = "deleted"
    # Records ingested without any version metadata. They are never authoritative evidence
    # because nothing establishes which version they are.
    UNVERSIONED = "unversioned"


# Statuses whose content may be read through tools. Drafts and deleted documents never are.
READABLE_STATUSES = frozenset(
    {DocumentStatus.CURRENT, DocumentStatus.SUPERSEDED, DocumentStatus.UNVERSIONED}
)


@dataclass(frozen=True)
class SectionRecord:
    section_id: str
    text: str
    classification: DocumentClassification


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    title: str
    source_name: str
    classification: DocumentClassification
    sections: tuple[SectionRecord, ...]
    tenant_id: str = DEFAULT_TENANT_ID
    version: int | None = None
    status: DocumentStatus = DocumentStatus.UNVERSIONED
    effective_date: date | None = None
    published_date: date | None = None
    expires_date: date | None = None
    owner_team: Team | None = None

    def find_section(self, section_id: str) -> SectionRecord | None:
        """Exact-match lookup within THIS document only (no cross-document or fuzzy matching)."""
        for section in self.sections:
            if section.section_id == section_id:
                return section
        return None

    def is_current_on(self, today: date) -> bool:
        """The one definition of 'authoritative today' for in-process checks.

        The Qdrant filter in `qdrant_store.py` and `lifecycle_matches` express the same rule.
        """
        return (
            self.status == DocumentStatus.CURRENT
            and self.effective_date is not None
            and self.effective_date <= today
            and (self.expires_date is None or self.expires_date > today)
        )


class DuplicateDocumentError(ValueError):
    """A (document_id, version) pair is already registered. It is never shadowed."""


class DocumentCatalog:
    """Thread-safe, in-memory registry of documents keyed by (document_id, version)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._documents: dict[tuple[str, int | None], DocumentRecord] = {}

    def add(self, record: DocumentRecord) -> None:
        key = (record.document_id, record.version)
        with self._lock:
            if key in self._documents:
                raise DuplicateDocumentError("document_id and version already exist")
            self._documents[key] = record

    def remove(self, document_id: str, version: int | None = None) -> None:
        with self._lock:
            self._documents.pop((document_id, version), None)

    def versions_of(self, document_id: str) -> list[DocumentRecord]:
        """All versions of a logical document, ordered by version. Internal use only."""
        with self._lock:
            matches = [r for (doc_id, _), r in self._documents.items() if doc_id == document_id]
        return sorted(matches, key=lambda record: record.version or 0)

    def get(self, document_id: str, version: int | None = None) -> DocumentRecord | None:
        """Resolve a record deterministically; never pick arbitrarily between versions.

        - explicit version: exact match only.
        - no version: the single CURRENT version; or, for legacy unversioned documents, the
          single record. Zero or several candidates resolve to None.
        """
        if version is not None:
            with self._lock:
                return self._documents.get((document_id, version))
        records = self.versions_of(document_id)
        current = [record for record in records if record.status == DocumentStatus.CURRENT]
        if len(current) == 1:
            return current[0]
        if not current and len(records) == 1 and records[0].status == DocumentStatus.UNVERSIONED:
            return records[0]
        return None

    def set_status(self, document_id: str, version: int, status: DocumentStatus) -> DocumentRecord:
        with self._lock:
            key = (document_id, version)
            record = self._documents.get(key)
            if record is None:
                raise KeyError("unknown document")
            updated = replace(record, status=status)
            self._documents[key] = updated
            return updated

    def all_records(self) -> list[DocumentRecord]:
        """Unfiltered snapshot. Internal use only: callers MUST apply the policy before use."""
        with self._lock:
            return sorted(
                self._documents.values(),
                key=lambda record: (record.document_id, record.version or 0),
            )
