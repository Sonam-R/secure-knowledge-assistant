"""Transport-neutral application service (the HTTP layer's contract).

Each public method corresponds to one protected endpoint, takes the raw request headers plus
validated-here inputs, and returns an ApiResponse with an HTTP status code. A web framework
adapter only needs to pass `Authorization` through and serialize the response.

Order of operations for every request: authenticate (401) -> validate input (400) -> authorize
and execute -> map errors to generic responses. Authentication always happens first so that
unauthenticated callers learn nothing about request validation or resources.
"""

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http import HTTPStatus

from src.assistant.conversations import ConversationStore
from src.assistant.model import AssistantModel, ContextPassage, Message
from src.assistant.state import WorkflowResult, WorkflowStatus
from src.assistant.workflow import GroundedAnswerWorkflow
from src.ingestion.models import DocumentCatalog
from src.retrieval.pipeline import (
    EvidenceRetriever,
    RetrievalOutcome,
    RetrievalRequest,
    normalize_query,
)
from src.retrieval.retriever import SecureRetriever, validate_query
from src.retrieval.tools import (
    DocumentSectionResult,
    DocumentTools,
    SourcePage,
    ToolCall,
    ToolExecutor,
)
from src.security.audit import (
    AuditOutcome,
    AuthorizationDecision,
    SecurityEvent,
    log_security_event,
    monotonic_ms,
    record_request_audit,
)
from src.security.request_context import get_or_create_request_id
from src.security.authentication import Authenticator
from src.security.context import AuthContext
from src.security.errors import (
    AuthenticationError,
    InternalSecurityError,
    InvalidRequestError,
    SecurityError,
)
from src.security.policy import can_access_document
from src.security.rate_limit import RateLimiter

logger = logging.getLogger(__name__)

ASK_ALLOWED_FIELDS = frozenset({"question", "conversation_id"})
SEARCH_ALLOWED_FIELDS = frozenset({"query"})
MAX_RETRIEVAL_ATTEMPTS = 3
MAX_TOOL_CALLS = 3
REFUSAL_STATUS_NONE = "none"


@dataclass(frozen=True)
class ApiResponse:
    status_code: int
    body: dict[str, object]
    headers: dict[str, str] = field(default_factory=dict)


def _error_response(error: SecurityError) -> ApiResponse:
    headers = {"WWW-Authenticate": "Bearer"} if isinstance(error, AuthenticationError) else {}
    return ApiResponse(int(error.status_code), {"error": error.public_message}, headers)


class KnowledgeAssistantService:
    def __init__(
        self,
        *,
        authenticator: Authenticator,
        retriever: SecureRetriever,
        tools: DocumentTools,
        catalog: DocumentCatalog,
        model: AssistantModel,
        conversations: ConversationStore,
        evidence_retriever: EvidenceRetriever | None = None,
        workflow: GroundedAnswerWorkflow | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._evidence_retriever = evidence_retriever
        self._workflow = workflow
        self._rate_limiter = rate_limiter
        self._authenticator = authenticator
        self._retriever = retriever
        self._tools = tools
        self._executor = ToolExecutor(tools)
        self._catalog = catalog
        self._model = model
        self._conversations = conversations

    # ----- endpoints -------------------------------------------------------------------------

    def ask(self, headers: Mapping[str, str], body: object) -> ApiResponse:
        return self._guarded(
            headers,
            lambda auth: self._ask(auth, body),
            operation="ask",
            query=_audit_field(body, "question"),
        )

    def search_knowledge(self, headers: Mapping[str, str], body: object) -> ApiResponse:
        return self._guarded(
            headers,
            lambda auth: self._search_knowledge(auth, body),
            operation="search_knowledge",
            query=_audit_field(body, "query"),
        )

    def get_document_section(
        self,
        headers: Mapping[str, str],
        document_id: object,
        section_id: object,
        version: object = None,
    ) -> ApiResponse:
        def handler(auth: AuthContext) -> dict[str, object]:
            result: DocumentSectionResult = self._tools.get_document_section(
                auth, document_id, section_id, version
            )
            return {
                "document_id": result.document_id,
                "section_id": result.section_id,
                "title": result.title,
                "text": result.text,
            }

        return self._guarded(headers, handler, operation="get_document_section")

    def list_sources(
        self, headers: Mapping[str, str], page: object = 1, page_size: object = 20
    ) -> ApiResponse:
        def handler(auth: AuthContext) -> dict[str, object]:
            result: SourcePage = self._tools.list_sources(auth, page, page_size)
            return {
                "sources": [
                    {"document_id": s.document_id, "title": s.title, "source_name": s.source_name}
                    for s in result.sources
                ],
                "total_count": result.total_count,
                "page": result.page,
                "page_size": result.page_size,
            }

        return self._guarded(headers, handler, operation="list_sources")

    # ----- internals -------------------------------------------------------------------------

    def _guarded(
        self,
        headers: Mapping[str, str],
        handler: Callable[[AuthContext], dict[str, object]],
        *,
        operation: str,
        query: object = None,
    ) -> ApiResponse:
        request_id = get_or_create_request_id()
        started = time.perf_counter()
        auth: AuthContext | None = None
        try:
            auth = self._authenticator.authenticate(headers)
            if self._rate_limiter is not None:
                self._rate_limiter.check(auth)
            payload = handler(auth)
            record_request_audit(
                operation=operation,
                request_id=request_id,
                duration_ms=monotonic_ms(started),
                outcome=AuditOutcome.SUCCESS,
                authorization=AuthorizationDecision.ALLOWED,
                auth=auth,
                query=query,
            )
            return ApiResponse(int(HTTPStatus.OK), payload)
        except SecurityError as error:
            outcome, authorization = _audit_classification(error)
            if error.status_code == HTTPStatus.BAD_REQUEST:
                log_security_event(SecurityEvent.REQUEST_REJECTED, reason=error.reason)
            if isinstance(error, AuthenticationError):
                log_security_event(SecurityEvent.AUTHENTICATION_FAILED, reason=error.reason)
            elif authorization == AuthorizationDecision.DENIED:
                log_security_event(
                    SecurityEvent.ACCESS_DENIED,
                    operation=operation,
                    principal_id=auth.principal_id if auth else None,
                )
            record_request_audit(
                operation=operation,
                request_id=request_id,
                duration_ms=monotonic_ms(started),
                outcome=outcome,
                authorization=authorization,
                auth=auth,
                error_code=error.reason,
                query=query,
            )
            return _error_response(error)
        except Exception:
            logger.exception("Unhandled error while serving a request")
            record_request_audit(
                operation=operation,
                request_id=request_id,
                duration_ms=monotonic_ms(started),
                outcome=AuditOutcome.SYSTEM_FAILURE,
                authorization=AuthorizationDecision.NOT_APPLICABLE,
                auth=auth,
                error_code="unhandled_error",
                query=query,
            )
            return _error_response(InternalSecurityError("unhandled_error"))

    def _ask(self, auth: AuthContext, body: object) -> dict[str, object]:
        if not isinstance(body, Mapping) or set(body) - ASK_ALLOWED_FIELDS:
            # Rejects client-supplied team/api_key/classification fields instead of ignoring them.
            raise InvalidRequestError("unexpected_or_malformed_body")
        question = validate_query(body.get("question"))

        requested_conversation_id = body.get("conversation_id")
        if requested_conversation_id is None:
            conversation_id = self._conversations.create(auth)
            history: Sequence[Message] = ()
        else:
            # Validates format (400) and ownership (404) before returning any history.
            history = self._conversations.history(auth, requested_conversation_id)
            conversation_id = str(requested_conversation_id)

        if self._workflow is not None:
            # Evidence-controlled path: one validated workflow replaces retrieve/tools/generate.
            result = self._workflow.run(auth, question, history)
            return self._grounded_response(auth, question, conversation_id, result)

        passages, retrieval_outcome = self._retrieve_passages(auth, question)
        tool_results = self._run_tool_calls(auth, question, passages)
        answer = self._model.generate_answer(question, history, passages, tool_results)
        if not isinstance(answer, str):
            raise InternalSecurityError("model_returned_non_text")
        self._conversations.append(auth, conversation_id, question, answer)

        response: dict[str, object] = {
            "answer": answer,
            "conversation_id": conversation_id,
            "citations": [_legacy_source_citation(p) for p in passages],
            "refusal_status": REFUSAL_STATUS_NONE,
            "sources": [_source_entry(p) for p in passages],
        }
        if retrieval_outcome is not None:
            response["retrieval_outcome"] = retrieval_outcome.value
        return response

    def _grounded_response(
        self, auth: AuthContext, question: str, conversation_id: str, result: WorkflowResult
    ) -> dict[str, object]:
        if result.status == WorkflowStatus.ERROR:
            # Generic 500 to the client; the specific code stays in the audit/log trail.
            raise InternalSecurityError(result.reason or "workflow_error")
        self._conversations.append(auth, conversation_id, question, result.answer)
        refusal_status = (
            REFUSAL_STATUS_NONE
            if result.status == WorkflowStatus.ANSWERED
            else (result.reason or result.status.value)
        )
        response: dict[str, object] = {
            "answer": result.answer,
            "conversation_id": conversation_id,
            "status": result.status.value,
            "citations": [
                {
                    "marker": c.marker,
                    "document_id": c.document_id,
                    "title": c.title,
                    "version": c.version,
                    "section_id": c.section_id,
                }
                for c in result.citations
            ],
            "refusal_status": refusal_status,
        }
        if result.status == WorkflowStatus.REFUSED:
            response["refusal_reason"] = result.reason
        return response

    def _search_knowledge(self, auth: AuthContext, body: object) -> dict[str, object]:
        if not isinstance(body, Mapping) or set(body) - SEARCH_ALLOWED_FIELDS:
            raise InvalidRequestError("unexpected_or_malformed_body")
        query = normalize_query(body.get("query"))
        if self._evidence_retriever is not None:
            result = self._evidence_retriever.retrieve(auth, RetrievalRequest(query))
            authorized = [
                item
                for item in result.evidence
                if can_access_document(auth.team, item.classification)
            ]
            if len(authorized) != len(result.evidence):
                log_security_event(SecurityEvent.FAIL_CLOSED, reason="search_evidence_violation")
                raise InternalSecurityError("search_evidence_violation")
            citations = [
                {
                    "index": index,
                    "document_id": item.document_id,
                    "section_id": item.section_id,
                    "title": item.title,
                    "version": item.version,
                    "chunk_id": item.chunk_id,
                }
                for index, item in enumerate(authorized, start=1)
            ]
            return {
                "outcome": result.outcome.value,
                "ranking_method": result.ranking_method.value if result.ranking_method else None,
                "results": [
                    {
                        "document_id": item.document_id,
                        "section_id": item.section_id,
                        "title": item.title,
                        "version": item.version,
                        "text": item.text,
                        "chunk_id": item.chunk_id,
                        "source_name": item.source_name,
                    }
                    for item in authorized
                ],
                "citations": citations,
            }

        sections = self._retriever.retrieve(auth, query)
        results: list[dict[str, object]] = []
        citations = []
        for index, section in enumerate(sections, start=1):
            record = self._catalog.get(section.document_id)
            if record is None or not can_access_document(auth.team, record.classification):
                continue
            entry = {
                "document_id": record.document_id,
                "section_id": section.section_id,
                "title": record.title,
                "version": record.version,
                "text": section.text,
                "chunk_id": section.chunk_id,
                "source_name": record.source_name,
            }
            results.append(entry)
            citations.append(
                {
                    "index": index,
                    "document_id": record.document_id,
                    "section_id": section.section_id,
                    "title": record.title,
                    "version": record.version,
                    "chunk_id": section.chunk_id,
                }
            )
        outcome = RetrievalOutcome.EVIDENCE_FOUND if results else RetrievalOutcome.INSUFFICIENT_EVIDENCE
        return {"outcome": outcome.value, "ranking_method": None, "results": results, "citations": citations}

    def _retrieve_passages(
        self, auth: AuthContext, question: str
    ) -> tuple[list[ContextPassage], RetrievalOutcome | None]:
        if self._evidence_retriever is not None:
            return self._retrieve_evidence(self._evidence_retriever, auth, question)
        return self._retrieve_keyword_passages(auth, question), None

    def _retrieve_evidence(
        self, retriever: EvidenceRetriever, auth: AuthContext, question: str
    ) -> tuple[list[ContextPassage], RetrievalOutcome]:
        """Version-aware, reranked retrieval. Retries only when evidence was insufficient."""
        query = question
        result = retriever.retrieve(auth, RetrievalRequest(query))
        for attempt in range(1, MAX_RETRIEVAL_ATTEMPTS):
            if result.outcome != RetrievalOutcome.INSUFFICIENT_EVIDENCE:
                break
            # The rewritten query is untrusted text; it gets the same context and validation.
            query = self._model.rewrite_query(question, attempt)
            result = retriever.retrieve(auth, RetrievalRequest(query))
        passages = [
            ContextPassage(e.document_id, e.section_id, e.title, e.text, e.version)
            for e in result.evidence
        ]
        return passages, result.outcome

    def _retrieve_keyword_passages(self, auth: AuthContext, question: str) -> list[ContextPassage]:
        """Retrieve with retries/rewrites; every attempt uses the SAME server-issued context."""
        query = question
        for attempt in range(MAX_RETRIEVAL_ATTEMPTS):
            sections = self._retriever.retrieve(auth, query)
            passages: list[ContextPassage] = []
            for section in sections:
                record = self._catalog.get(section.document_id)
                # Defense in depth: confirm against the server-side record before the text
                # may enter the LLM context. Inconsistent records are dropped.
                if record is None or not can_access_document(auth.team, record.classification):
                    continue
                passages.append(
                    ContextPassage(
                        record.document_id, section.section_id, record.title, section.text
                    )
                )
            if passages or attempt == MAX_RETRIEVAL_ATTEMPTS - 1:
                return passages
            # The rewritten query is untrusted text; retrieve() re-validates it.
            query = self._model.rewrite_query(question, attempt + 1)
        return []

    def _run_tool_calls(
        self, auth: AuthContext, question: str, passages: Sequence[ContextPassage]
    ) -> list[str]:
        results: list[str] = []
        proposed: Sequence[ToolCall] = self._model.propose_tool_calls(question, passages)
        for call in list(proposed)[:MAX_TOOL_CALLS]:
            try:
                outcome = self._executor.execute(auth, call)
            except SecurityError as error:
                if error.status_code in (HTTPStatus.INTERNAL_SERVER_ERROR, HTTPStatus.UNAUTHORIZED):
                    raise  # fail closed rather than continue with a broken security control
                results.append(f"Tool error: {error.public_message}")
                continue
            results.append(_format_tool_result(outcome))
        return results


def _legacy_source_citation(passage: ContextPassage) -> dict[str, object]:
    entry: dict[str, object] = {
        "document_id": passage.document_id,
        "title": passage.title,
        "section_id": passage.section_id,
    }
    if passage.version is not None:
        entry["version"] = passage.version
    return entry


def _source_entry(passage: ContextPassage) -> dict[str, object]:
    entry: dict[str, object] = {"document_id": passage.document_id, "title": passage.title}
    if passage.version is not None:
        entry["version"] = passage.version
        entry["section_id"] = passage.section_id
    return entry


def _audit_field(body: object, field: str) -> object:
    if isinstance(body, Mapping):
        return body.get(field)
    return None


def _audit_classification(
    error: SecurityError,
) -> tuple[AuditOutcome, AuthorizationDecision]:
    if isinstance(error, AuthenticationError):
        return AuditOutcome.DENIED, AuthorizationDecision.DENIED
    if isinstance(error, InvalidRequestError):
        return AuditOutcome.VALIDATION_FAILURE, AuthorizationDecision.NOT_APPLICABLE
    from src.security.errors import RateLimitExceededError, ResourceNotFoundError

    if isinstance(error, ResourceNotFoundError):
        return AuditOutcome.DENIED, AuthorizationDecision.DENIED
    if isinstance(error, RateLimitExceededError):
        return AuditOutcome.DENIED, AuthorizationDecision.DENIED
    return AuditOutcome.SYSTEM_FAILURE, AuthorizationDecision.NOT_APPLICABLE


def _format_tool_result(outcome: object) -> str:
    if isinstance(outcome, DocumentSectionResult):
        return f"{outcome.title} / {outcome.section_id}: {outcome.text}"
    if isinstance(outcome, SourcePage):
        return "Sources: " + "; ".join(f"{s.title} ({s.source_name})" for s in outcome.sources)
    return "Tool completed."
