"""Load assignment Markdown sources (`data/source/*.md`) into ingestion-ready records.

Front matter fields (required unless noted):
  - title, doc_id, team, date, version, status

Mapping rules (explicit, not inferred beyond this module):
  - `team: all` -> classification `general` (no owner_team).
  - `team: hr` / `finance` -> matching classification and owner_team.
  - `version` decimal strings: major-only when minor is 0 (2.0 -> 2); else major*100+minor (1.2 -> 102).
  - `status: current` / `draft` / values starting with `superseded` (case-insensitive).
  - `date` -> both effective_date and published_date (only date present in sources).
  - Extra keys such as `confidentiality` are reported in inventory only; not stored.

Sections are `##` headings; body under each heading includes nested `###` lines until the next `##`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.ingestion.ingest import IngestionError, build_document_record
from src.ingestion.models import DocumentCatalog, DocumentStatus
from src.security.policy import DocumentClassification, Team

_FRONTMATTER_END = re.compile(r"\n---\s*\n", re.MULTILINE)
_SECTION_HEADING = re.compile(r"^## (.+)$", re.MULTILINE)
_SLUG_CLEAN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class SourceInventoryRow:
    path: Path
    readable: bool
    title: str | None = None
    document_id: str | None = None
    team: str | None = None
    classification: str | None = None
    version: str | None = None
    version_int: int | None = None
    status: str | None = None
    effective_date: str | None = None
    section_count: int = 0
    extra_frontmatter: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass
class MarkdownLoadReport:
    rows: list[SourceInventoryRow] = field(default_factory=list)
    accepted_documents: list[dict[str, object]] = field(default_factory=list)
    rejected_files: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def markdown_file_count(self) -> int:
        return len(self.rows)


def discover_markdown_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.glob("*.md") if path.is_file())


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        raise IngestionError("file must start with YAML front matter (---)")
    match = _FRONTMATTER_END.search(text, 3)
    if match is None:
        raise IngestionError("unclosed front matter")
    block = text[3 : match.start()]
    body = text[match.end() :]
    meta: dict[str, str] = {}
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise IngestionError(f"invalid front matter line: {line!r}")
        key, value = stripped.split(":", 1)
        meta[key.strip()] = value.strip()
    if not meta:
        raise IngestionError("empty front matter")
    return meta, body


def parse_version_number(raw: str) -> int:
    parts = raw.strip().split(".", 1)
    if not parts[0].isdigit():
        raise IngestionError(f"version {raw!r} is not supported")
    major = int(parts[0])
    if major < 1:
        raise IngestionError("version must be >= 1")
    if len(parts) == 1 or not parts[1]:
        return major
    if not parts[1].isdigit():
        raise IngestionError(f"version {raw!r} is not supported")
    minor = int(parts[1])
    if minor == 0:
        return major
    return major * 100 + minor


def parse_status_value(raw: str) -> DocumentStatus:
    normalized = raw.strip().lower()
    if normalized == DocumentStatus.CURRENT:
        return DocumentStatus.CURRENT
    if normalized == DocumentStatus.DRAFT:
        return DocumentStatus.DRAFT
    if normalized.startswith("superseded"):
        return DocumentStatus.SUPERSEDED
    if normalized == DocumentStatus.DELETED:
        return DocumentStatus.DELETED
    raise IngestionError(f"status {raw!r} is not supported")


def team_to_classification(team: str) -> tuple[DocumentClassification, Team | None]:
    key = team.strip().lower()
    if key == "all":
        return DocumentClassification.GENERAL, None
    if key == Team.HR.value:
        return DocumentClassification.HR, Team.HR
    if key == Team.FINANCE.value:
        return DocumentClassification.FINANCE, Team.FINANCE
    if key == Team.GENERAL.value:
        return DocumentClassification.GENERAL, None
    raise IngestionError(f"team {team!r} cannot be mapped to a classification")


def slug_section_id(heading: str) -> str:
    slug = _SLUG_CLEAN.sub("-", heading.strip().lower()).strip("-")
    if not slug or len(slug) > 64:
        raise IngestionError(f"section heading cannot be turned into an id: {heading!r}")
    return slug


def extract_sections(body: str) -> list[dict[str, str]]:
    matches = list(_SECTION_HEADING.finditer(body))
    if not matches:
        raise IngestionError("no ## sections found")
    sections: list[dict[str, str]] = []
    for index, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        text = body[start:end].strip()
        if not text:
            raise IngestionError(f"section {title!r} has no body text")
        sections.append({"section_id": slug_section_id(title), "text": text})
    return sections


_REQUIRED_FRONTMATTER = frozenset({"title", "doc_id", "team", "date", "version", "status"})
_KNOWN_FRONTMATTER = _REQUIRED_FRONTMATTER | {"confidentiality"}


def markdown_to_ingestion_record(path: Path, meta: Mapping[str, str], body: str) -> dict[str, object]:
    missing = _REQUIRED_FRONTMATTER - set(meta)
    if missing:
        raise IngestionError(f"missing front matter: {', '.join(sorted(missing))}")
    unknown = set(meta) - _KNOWN_FRONTMATTER
    if unknown:
        raise IngestionError(f"unexpected front matter: {', '.join(sorted(unknown))}")

    classification, owner_team = team_to_classification(meta["team"])
    version = parse_version_number(meta["version"])
    status = parse_status_value(meta["status"])
    iso_date = meta["date"]

    document_id = meta["doc_id"]
    raw: dict[str, object] = {
        "document_id": document_id,
        "title": meta["title"],
        "source_name": path.name,
        "classification": classification.value,
        "tenant_id": "default",
        "version": version,
        "status": status.value,
        "effective_date": iso_date,
        "published_date": iso_date,
        "sections": extract_sections(body),
    }
    if owner_team is not None:
        raw["owner_team"] = owner_team.value
    # Validate through the same path as JSON ingestion.
    build_document_record(raw)
    return raw


def inspect_markdown_file(path: Path) -> SourceInventoryRow:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        return SourceInventoryRow(path=path, readable=False, errors=(str(error),))

    warnings: list[str] = []
    errors: list[str] = []
    try:
        meta, body = parse_frontmatter(text)
    except IngestionError as error:
        return SourceInventoryRow(path=path, readable=True, errors=(str(error),))

    extra = tuple(sorted(set(meta) - _REQUIRED_FRONTMATTER))
    if "confidentiality" in meta:
        warnings.append(
            "confidentiality is descriptive only; access is enforced via team/classification"
        )

    missing = _REQUIRED_FRONTMATTER - set(meta)
    if missing:
        errors.append(f"missing: {', '.join(sorted(missing))}")

    classification: str | None = None
    version_int: int | None = None
    section_count = 0
    try:
        if not errors:
            sections = extract_sections(body)
            section_count = len(sections)
            classification, _ = team_to_classification(meta.get("team", ""))
            version_int = parse_version_number(meta.get("version", ""))
            markdown_to_ingestion_record(path, meta, body)
    except IngestionError as error:
        errors.append(str(error))

    return SourceInventoryRow(
        path=path,
        readable=True,
        title=meta.get("title"),
        document_id=meta.get("doc_id"),
        team=meta.get("team"),
        classification=classification,
        version=meta.get("version"),
        version_int=version_int,
        status=meta.get("status"),
        effective_date=meta.get("date"),
        section_count=section_count,
        extra_frontmatter=extra,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def load_assignment_markdown(
    directory: Path,
    *,
    files: Sequence[Path] | None = None,
) -> MarkdownLoadReport:
    """Parse and validate every Markdown file; build ingestion payloads for valid files."""
    report = MarkdownLoadReport()
    paths = list(files) if files is not None else discover_markdown_files(directory)
    for path in paths:
        row = inspect_markdown_file(path)
        report.rows.append(row)
        if row.errors:
            report.rejected_files.append((path, "; ".join(row.errors)))
            continue
        meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
        report.accepted_documents.append(markdown_to_ingestion_record(path, meta, body))

    # Deterministic ingest order: same document_id ascending version, then path name.
    report.accepted_documents.sort(
        key=lambda doc: (str(doc["document_id"]), int(doc["version"]), str(doc["source_name"]))
    )
    return report


def populate_catalog_from_directory(catalog: DocumentCatalog, directory: Path) -> MarkdownLoadReport:
    """Register validated assignment metadata in the catalog (no vector indexing)."""
    report = load_assignment_markdown(directory)
    for raw in report.accepted_documents:
        catalog.add(build_document_record(raw))
    return report


def duplicate_document_keys(documents: Iterable[Mapping[str, object]]) -> list[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    duplicates: list[tuple[str, int]] = []
    for doc in documents:
        key = (str(doc["document_id"]), int(doc["version"]))
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    return duplicates