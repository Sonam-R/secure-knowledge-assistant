"""Typed state and public result types for the grounded-answer workflow.

The graph state is a TypedDict (what LangGraph needs); the caller-facing result is a frozen
dataclass built from the final state, so internal bookkeeping never leaks to clients.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import TypedDict

from src.assistant.model import Message
from src.retrieval.pipeline import Evidence, RankingMethod, RetrievalOutcome, VersionSelector
from src.security.context import AuthContext


class WorkflowStatus(StrEnum):
    ANSWERED = "answered"  # grounded answer with validated citations
    REFUSED = "refused"  # standardized refusal; nothing was generated from missing evidence
    ERROR = "error"  # controlled failure; the caller maps it to a generic error


class RefusalReason(StrEnum):
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    AMBIGUOUS_QUERY = "ambiguous_query"
    UNAUTHORIZED = "unauthorized"
    INVALID_REQUEST = "invalid_request"
    CITATION_VALIDATION_FAILED = "citation_validation_failed"


class ErrorCode(StrEnum):
    RETRIEVAL_FAILED = "retrieval_failed"
    GENERATION_FAILED = "generation_failed"
    INTERNAL_ERROR = "internal_error"


class WorkflowState(TypedDict, total=False):
    """Everything the graph knows. Nodes return partial updates; routing reads only this."""

    # --- request (set once, never modified) ---
    original_query: object  # untrusted until validate_request accepts it
    principal_id: str
    auth_context: AuthContext  # server-issued; the only source of authorization
    history: tuple[Message, ...]
    version_selector: VersionSelector

    # --- retrieval ---
    retrieval_query: str  # normalized original query, or the validated rewrite
    retrieval_outcome: RetrievalOutcome
    ranking_method: RankingMethod | None
    candidate_count: int
    evidence: tuple[Evidence, ...]  # authorized, reranked; carries document metadata and text
    evidence_ids: tuple[str, ...]  # chunk ids, aligned with `evidence`
    relevance_scores: tuple[float | None, ...]  # cross-encoder logits, aligned with `evidence`
    evidence_sufficient: bool

    # --- bounded-work counters ---
    retrieval_attempts: int
    rewrite_attempts: int  # strictly 0 or 1
    generation_attempts: int

    # --- generation and citation validation ---
    generated_answer: str
    cited_evidence_ids: tuple[str, ...]
    citation_errors: tuple[str, ...]
    citations_valid: bool

    # --- termination ---
    refusal_reason: RefusalReason | None
    error_code: ErrorCode | None
    status: WorkflowStatus
    final_answer: str
    trace: list[str]  # nodes in execution order, for audits and tests


@dataclass(frozen=True)
class Citation:
    """A validated citation: the marker used in the answer and the exact evidence behind it."""

    marker: int  # the N in "[N]"; 1-based position in the evidence shown to the model
    document_id: str
    version: int
    section_id: str
    chunk_id: str
    title: str


@dataclass(frozen=True)
class WorkflowResult:
    status: WorkflowStatus
    answer: str  # grounded answer, or the fixed refusal message; empty on error
    citations: tuple[Citation, ...] = ()
    reason: str | None = None  # RefusalReason or ErrorCode value
    retrieval_attempts: int = 0
    rewrite_attempts: int = 0
    generation_attempts: int = 0
    trace: tuple[str, ...] = ()
