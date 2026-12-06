"""Document ingestion with strict metadata validation.

Classification is mandatory and must be a known value. Metadata that could conflict with it
(e.g. an `owner_team` that disagrees) is rejected, so a stored document can never carry two
contradictory access signals. Unknown metadata keys are rejected rather than stored.

Lifecycle metadata (version, status, dates) is optional for backward compatibility. A document
without it is stored as UNVERSIONED and is never returned as authoritative evidence. If any
lifecycle field is supplied, the whole set required for its status must be valid.
"""

import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import date

from src.ingestion.chunking import ChunkingConfig, chunk_text
from src.ingestion.models import (
    DocumentCatalog,
    DocumentRecord,
    DocumentStatus,
    SectionRecord,
)
from src.retrieval.vector_store import (
    CLASSIFICATION_METADATA_KEY,
    EFFECTIVE_METADATA_KEY,
    EXPIRES_METADATA_KEY,
    OWNER_TEAM_METADATA_KEY,
    PUBLISHED_METADATA_KEY,
    SOURCE_METADATA_KEY,
    STATUS_METADATA_KEY,
    TENANT_METADATA_KEY,
    TITLE_METADATA_KEY,
    VERSION_METADATA_KEY,
    IndexedSection,
    VectorStore,
)
from src.security.policy import (
    DEFAULT_TENANT_ID,
    DocumentClassification,
    InvalidClassificationError,
    InvalidTeamError,
    InvalidTenantError,
    Team,
    parse_classification,
    parse_team,
    parse_tenant,
)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_LIFECYCLE_KEYS = frozenset(
    {"version", "status", "effective_date", "published_date", "expires_date"}
)
_ALLOWED_DOCUMENT_KEYS = (
    frozenset({"document_id", "title", "source_name", "classification", "owner_team", "sections"})
    | _LIFECYCLE_KEYS
    | {"tenant_id"}
)
_ALLOWED_SECTION_KEYS = frozenset({"section_id", "text"})
# Statuses for which both dates must be known (a document that is, or was, in force).
_DATED_STATUSES = frozenset(
    {DocumentStatus.CURRENT, DocumentStatus.SUPERSEDED, DocumentStatus.DELETED}
)
_ALLOWED_TRANSITIONS: dict[DocumentStatus, frozenset[DocumentStatus]] = {
    DocumentStatus.DRAFT: frozenset({DocumentStatus.CURRENT, DocumentStatus.DELETED}),
    DocumentStatus.CURRENT: frozenset({DocumentStatus.SUPERSEDED, DocumentStatus.DELETED}),
    DocumentStatus.SUPERSEDED: frozenset({DocumentStatus.DELETED}),
    DocumentStatus.DELETED: frozenset(),
    DocumentStatus.UNVERSIONED: frozenset(),
}


class IngestionError(ValueError):
    """The document was rejected. Nothing was indexed."""


def _require_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IngestionError(f"{field_name} must be a non-empty string")
    return value


def _require_id(value: object, field_name: str) -> str:
    if not isinstance(value, str) or _ID_PATTERN.match(value) is None:
        raise IngestionError(f"{field_name} has an invalid format")
    return value


def _validate_owner_team(
    raw: Mapping[str, object], classification: DocumentClassification
) -> Team | None:
    if "owner_team" not in raw:
        return None
    try:
        owner_team = parse_team(raw["owner_team"])
    except InvalidTeamError as error:
        raise IngestionError("owner_team is not a known team") from error
    if owner_team.value != classification.value:
        raise IngestionError("owner_team conflicts with classification")
    return owner_team


def _parse_date(value: object, field_name: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, date) and not hasattr(value, "hour"):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise IngestionError(f"{field_name} must be an ISO date (YYYY-MM-DD)")


def _parse_lifecycle(
    raw: Mapping[str, object],
) -> tuple[int | None, DocumentStatus, date | None, date | None, date | None]:
    """Validate the lifecycle group. Returns (version, status, effective, published, expires)."""
    if not (set(raw) & _LIFECYCLE_KEYS):
        return None, DocumentStatus.UNVERSIONED, None, None, None
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise IngestionError("version must be an integer >= 1")
    raw_status = raw.get("status")
    try:
        status = DocumentStatus(raw_status)  # type: ignore[arg-type]
    except ValueError as error:
        raise IngestionError("status is missing or unknown") from error
    if status == DocumentStatus.UNVERSIONED:
        raise IngestionError("status 'unversioned' cannot be set explicitly")
    effective = _parse_date(raw.get("effective_date"), "effective_date")
    published = _parse_date(raw.get("published_date"), "published_date")
    expires = _parse_date(raw.get("expires_date"), "expires_date")
    if status in _DATED_STATUSES and (effective is None or published is None):
        raise IngestionError("effective_date and published_date are required for this status")
    if effective is not None and expires is not None and expires <= effective:
        raise IngestionError("expires_date must be after effective_date")
    return version, status, effective, published, expires


def build_document_record(raw: Mapping[str, object]) -> DocumentRecord:
    """Validate raw ingestion input and build an immutable record. Raises IngestionError."""
    if set(raw) - _ALLOWED_DOCUMENT_KEYS:
        raise IngestionError("unexpected metadata field")
    document_id = _require_id(raw.get("document_id"), "document_id")
    title = _require_text(raw.get("title"), "title")
    source_name = _require_text(raw.get("source_name"), "source_name")
    try:
        classification = parse_classification(raw.get(CLASSIFICATION_METADATA_KEY))
    except InvalidClassificationError as error:
        raise IngestionError("classification is missing or unknown") from error
    try:
        tenant_id = parse_tenant(raw.get("tenant_id", DEFAULT_TENANT_ID))
    except InvalidTenantError as error:
        raise IngestionError("tenant_id is invalid") from error
    owner_team = _validate_owner_team(raw, classification)
    version, status, effective, published, expires = _parse_lifecycle(raw)

    raw_sections = raw.get("sections")
    if not isinstance(raw_sections, list) or not raw_sections:
        raise IngestionError("sections must be a non-empty list")
    sections: list[SectionRecord] = []
    seen_ids: set[str] = set()
    for raw_section in raw_sections:
        if not isinstance(raw_section, dict) or set(raw_section) - _ALLOWED_SECTION_KEYS:
            raise IngestionError("invalid section")
        section_id = _require_id(raw_section.get("section_id"), "section_id")
        if section_id in seen_ids:
            raise IngestionError("duplicate section_id")
        seen_ids.add(section_id)
        sections.append(
            SectionRecord(
                section_id=section_id,
                text=_require_text(raw_section.get("text"), "text"),
                classification=classification,  # sections always inherit the document's value
            )
        )
    return DocumentRecord(
        document_id=document_id,
        title=title,
        source_name=source_name,
        classification=classification,
        sections=tuple(sections),
        tenant_id=tenant_id,
        version=version,
        status=status,
        effective_date=effective,
        published_date=published,
        expires_date=expires,
        owner_team=owner_team,
    )


def _ordinal(value: date | None) -> int | None:
    return value.toordinal() if value is not None else None


def chunk_id_for(record: DocumentRecord, section_id: str, index: int) -> str:
    """Stable, human-readable chunk identity: document, version, section and chunk index."""
    version = "u" if record.version is None else str(record.version)
    return f"{record.document_id}:v{version}:{section_id}:{index}"


def index_sections_for(record: DocumentRecord, chunking: ChunkingConfig) -> list[IndexedSection]:
    """Chunk every section and attach the full, server-controlled metadata to each chunk."""
    metadata_base: dict[str, object] = {
        TENANT_METADATA_KEY: record.tenant_id,
        STATUS_METADATA_KEY: record.status.value,
        VERSION_METADATA_KEY: record.version,
        EFFECTIVE_METADATA_KEY: _ordinal(record.effective_date),
        EXPIRES_METADATA_KEY: _ordinal(record.expires_date),
        PUBLISHED_METADATA_KEY: _ordinal(record.published_date),
        TITLE_METADATA_KEY: record.title,
        SOURCE_METADATA_KEY: record.source_name,
        OWNER_TEAM_METADATA_KEY: record.owner_team.value if record.owner_team else None,
    }
    indexed: list[IndexedSection] = []
    for section in record.sections:
        for index, text in enumerate(chunk_text(section.text, chunking)):
            indexed.append(
                IndexedSection(
                    document_id=record.document_id,
                    section_id=section.section_id,
                    text=text,
                    metadata={
                        **metadata_base,
                        CLASSIFICATION_METADATA_KEY: section.classification.value,
                    },
                    chunk_id=chunk_id_for(record, section.section_id, index),
                )
            )
    return indexed


def _check_no_conflicting_current(catalog: DocumentCatalog, record: DocumentRecord) -> None:
    if record.status != DocumentStatus.CURRENT:
        return
    for other in catalog.versions_of(record.document_id):
        if other.version != record.version and other.status == DocumentStatus.CURRENT:
            raise IngestionError("another version is already current; supersede it first")


def ingest_document(
    raw: Mapping[str, object],
    catalog: DocumentCatalog,
    vector_store: VectorStore,
    chunking: ChunkingConfig | None = None,
) -> DocumentRecord:
    """Validate, register and index a document. All-or-nothing."""
    record = build_document_record(raw)
    _check_no_conflicting_current(catalog, record)
    catalog.add(record)  # raises DuplicateDocumentError (also a ValueError) on a reused ID
    try:
        vector_store.add_sections(index_sections_for(record, chunking or ChunkingConfig()))
    except Exception:
        catalog.remove(record.document_id, record.version)
        vector_store.remove_document(record.document_id, record.version)
        raise
    return record


def set_document_status(
    catalog: DocumentCatalog,
    vector_store: VectorStore,
    document_id: str,
    version: int,
    new_status: DocumentStatus,
) -> DocumentRecord:
    """Move a version through its lifecycle (catalog and index together).

    Allowed: draft -> current|deleted, current -> superseded|deleted, superseded -> deleted.
    Promoting to CURRENT is refused while another version is current; use `publish_version`.
    """
    record = catalog.get(document_id, version)
    if record is None:
        raise IngestionError("unknown document version")
    if new_status not in _ALLOWED_TRANSITIONS[record.status]:
        raise IngestionError("status transition is not allowed")
    _check_no_conflicting_current(catalog, replace(record, status=new_status))
    vector_store.update_document_status(document_id, version, new_status)
    return catalog.set_status(document_id, version, new_status)


def publish_version(
    catalog: DocumentCatalog, vector_store: VectorStore, document_id: str, version: int
) -> DocumentRecord:
    """Promote a DRAFT version to CURRENT and supersede the previously current one.

    The old version is superseded first, so at no point do two versions claim to be current.
    """
    target = catalog.get(document_id, version)
    if target is None or target.status != DocumentStatus.DRAFT:
        raise IngestionError("only an existing draft version can be published")
    for other in catalog.versions_of(document_id):
        if other.version != version and other.status == DocumentStatus.CURRENT:
            set_document_status(
                catalog, vector_store, document_id, other.version or 0, DocumentStatus.SUPERSEDED
            )
    return set_document_status(catalog, vector_store, document_id, version, DocumentStatus.CURRENT)
