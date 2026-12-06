"""Tools exposed to the assistant: `get_document_section` and `list_sources`.

Each tool enforces authorization on its own, on every call, and never assumes the retriever
already did. Tools take the trusted AuthContext from the SERVER (first parameter), never from
the LLM: `ToolExecutor.execute` accepts only the tool's documented arguments, so a model that
emits `team=...` (or any extra key) is rejected before anything runs.
"""

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date

from src.ingestion.models import READABLE_STATUSES, DocumentCatalog, DocumentStatus
from src.retrieval.cache import AuthorizedResultCache
from src.security.audit import SecurityEvent, log_security_event
from src.security.context import AuthContext, require_auth_context
from src.security.errors import (
    InternalSecurityError,
    InvalidRequestError,
    ResourceNotFoundError,
    SecurityError,
)
from src.security.policy import can_access_document, can_access_section, can_access_tenant

logger = logging.getLogger(__name__)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 50
MAX_PAGE = 10_000

GET_DOCUMENT_SECTION_TOOL = "get_document_section"
LIST_SOURCES_TOOL = "list_sources"


@dataclass(frozen=True)
class DocumentSectionResult:
    document_id: str
    section_id: str
    title: str
    text: str
    classification: str  # used internally to re-authorize cached results; not sent to clients
    version: int | None = None


@dataclass(frozen=True)
class SourceSummary:
    document_id: str
    title: str
    source_name: str
    version: int | None = None


@dataclass(frozen=True)
class SourcePage:
    sources: tuple[SourceSummary, ...]
    total_count: int  # counts ONLY sources visible to the caller
    page: int
    page_size: int


def section_cache_key(document_id: str, section_id: str, version: int | None) -> tuple[str, ...]:
    """The cache key for one section; shared with tests so they cannot drift from it."""
    return ("section", document_id, section_id, str(version))


def _validate_identifier(value: object) -> str:
    if not isinstance(value, str) or _ID_PATTERN.match(value) is None:
        raise InvalidRequestError("invalid_identifier")
    return value


def _validate_version(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidRequestError("invalid_version")
    return value


def _validate_page_number(value: object, *, minimum: int, maximum: int) -> int:
    # bool is an int subclass; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise InvalidRequestError("invalid_pagination")
    return value


class DocumentTools:
    def __init__(
        self,
        catalog: DocumentCatalog,
        section_cache: AuthorizedResultCache[DocumentSectionResult] | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._catalog = catalog
        self._section_cache = section_cache
        self._today = today

    def get_document_section(
        self,
        context: object,
        document_id: object,
        section_id: object,
        version: object = None,
    ) -> DocumentSectionResult:
        """Return one section. Without `version`, only the single current version resolves;
        an explicit version may name a superseded one. Drafts and deleted versions never do."""
        auth: AuthContext = require_auth_context(context)
        document_key = _validate_identifier(document_id)
        section_key = _validate_identifier(section_id)
        version_key = _validate_version(version)
        try:
            return self._get_document_section(auth, document_key, section_key, version_key)
        except SecurityError:
            raise
        except Exception as error:
            log_security_event(SecurityEvent.FAIL_CLOSED, reason="section_lookup_failure")
            raise InternalSecurityError("section_lookup_failure") from error

    def _get_document_section(
        self, auth: AuthContext, document_id: str, section_id: str, version: int | None
    ) -> DocumentSectionResult:
        cache_key = section_cache_key(document_id, section_id, version)
        if self._section_cache is not None:
            cached = self._section_cache.get(auth, cache_key)
            if cached:
                return cached[0]

        record = self._catalog.get(document_id, version)
        section = record.find_section(section_id) if record is not None else None
        # One generic outcome for: unknown document, restricted document, unknown section,
        # and section belonging to a different document.
        if (
            record is None
            or section is None
            or record.status not in READABLE_STATUSES
            or not can_access_tenant(auth.tenant_id, record.tenant_id)
            or not can_access_section(auth.team, record.classification, section.classification)
            # An unversioned lookup means "the current one": it must still be in force today.
            or (
                version is None
                and record.status == DocumentStatus.CURRENT
                and not record.is_current_on(self._today())
            )
        ):
            log_security_event(
                SecurityEvent.ACCESS_DENIED,
                operation=GET_DOCUMENT_SECTION_TOOL,
                principal_id=auth.principal_id,
            )
            raise ResourceNotFoundError("section_unavailable")

        result = DocumentSectionResult(
            document_id=record.document_id,
            section_id=section.section_id,
            title=record.title,
            text=section.text,
            classification=section.classification.value,
            version=record.version,
        )
        if self._section_cache is not None:
            self._section_cache.put(auth, cache_key, (result,))
        return result

    def list_sources(
        self,
        context: object,
        page: object = 1,
        page_size: object = DEFAULT_PAGE_SIZE,
    ) -> SourcePage:
        auth: AuthContext = require_auth_context(context)
        page_number = _validate_page_number(page, minimum=1, maximum=MAX_PAGE)
        size = _validate_page_number(page_size, minimum=1, maximum=MAX_PAGE_SIZE)
        try:
            # Authorize FIRST, then paginate, so pages and counts cover only visible sources.
            today = self._today()
            visible = [
                SourceSummary(record.document_id, record.title, record.source_name, record.version)
                for record in self._catalog.all_records()
                if can_access_document(auth.team, record.classification)
                and can_access_tenant(auth.tenant_id, record.tenant_id)
                # Sources are what is in force: superseded, draft, deleted or expired are not.
                and (record.status == DocumentStatus.UNVERSIONED or record.is_current_on(today))
            ]
        except Exception as error:
            log_security_event(SecurityEvent.FAIL_CLOSED, reason="source_listing_failure")
            raise InternalSecurityError("source_listing_failure") from error
        start = (page_number - 1) * size
        return SourcePage(
            sources=tuple(visible[start : start + size]),
            total_count=len(visible),
            page=page_number,
            page_size=size,
        )


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation PROPOSED by the model. Untrusted, like all model output."""

    name: str
    arguments: Mapping[str, object]


class ToolExecutor:
    """Runs model-proposed tool calls with the server's AuthContext, never the model's."""

    def __init__(self, tools: DocumentTools) -> None:
        self._handlers: dict[str, tuple[frozenset[str], Callable[..., object]]] = {
            GET_DOCUMENT_SECTION_TOOL: (
                frozenset({"document_id", "section_id", "version"}),
                lambda auth, args: tools.get_document_section(
                    auth, args.get("document_id"), args.get("section_id"), args.get("version")
                ),
            ),
            LIST_SOURCES_TOOL: (
                frozenset({"page", "page_size"}),
                lambda auth, args: tools.list_sources(
                    auth,
                    args.get("page", 1),
                    args.get("page_size", DEFAULT_PAGE_SIZE),
                ),
            ),
        }

    def execute(self, context: object, call: ToolCall) -> object:
        auth = require_auth_context(context)
        handler = self._handlers.get(call.name) if isinstance(call.name, str) else None
        if handler is None or not isinstance(call.arguments, Mapping):
            raise InvalidRequestError("unknown_tool_or_arguments")
        allowed_arguments, run = handler
        # Any extra key (team, classification, api_key, ...) is rejected outright.
        if set(call.arguments) - allowed_arguments:
            log_security_event(SecurityEvent.REQUEST_REJECTED, reason="unexpected_tool_argument")
            raise InvalidRequestError("unexpected_tool_argument")
        return run(auth, call.arguments)
