"""Evidence-controlled question answering as an explicit LangGraph state machine.

    validate_request -> retrieve -> evaluate_evidence -+-> generate_answer -> validate_citations
                           ^                           |         ^                  |
                           |                           |         +--- (invalid, 1x)-+
                           +------ rewrite_query <-----+                            +-> complete
    (insufficient, 1x only)

    Any node can instead end in `refuse` (standardized refusal) or `fail` (controlled error).

Guarantees (each enforced by state counters and routing, then covered by tests):
  - Retrieval always precedes generation, and generation only runs after evidence was judged
    sufficient. Insufficient evidence NEVER reaches the model's answer step.
  - Authorization is applied inside the vector query by the existing SecureRetriever (via
    EvidenceRetriever). Reranking happens inside that same component and only ever sees
    authorized candidates, so it cannot bypass authorization. Evidence is re-checked against
    the central policy before it can enter the model context.
  - Bounded LLM use: at most ONE query rewrite and at most TWO answer generations per request.
  - The graph is acyclic apart from those two bounded loops, and a recursion limit is a final
    backstop, so every request terminates deterministically.
  - Model output (rewritten queries and answers) is untrusted: queries are re-validated and
    every citation in an answer is checked against the evidence that was actually retrieved.
  - Refusals and errors carry only fixed codes/messages. They never reveal whether restricted
    documents exist, and never include document text, identifiers or exception details.
"""

import logging
import re
from collections.abc import Callable, Sequence
from typing import Protocol, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.assistant.citations import check_citations, normalize_answer_citations
from src.assistant.model import AssistantModel, ContextPassage, Message
from src.assistant.state import (
    Citation,
    ErrorCode,
    RefusalReason,
    WorkflowResult,
    WorkflowState,
    WorkflowStatus,
)
from src.retrieval.pipeline import (
    Evidence,
    RetrievalOutcome,
    RetrievalRequest,
    RetrievalResult,
    VersionSelector,
    normalize_query,
)
from src.security.audit import SecurityEvent, log_security_event
from src.security.context import AuthContext, require_auth_context
from src.security.errors import AuthenticationError, InvalidRequestError
from src.security.policy import can_access_document

logger = logging.getLogger(__name__)

MAX_QUERY_REWRITES = 1  # exactly one rewrite-and-retry, never more
MAX_ANSWER_ATTEMPTS = 2  # first generation plus one regeneration after invalid citations
MIN_EVIDENCE_ITEMS = 1
RECURSION_LIMIT = 25  # longest legal path is 12 node executions; this only catches bugs

# Insufficient evidence and unauthorized access share one message so a caller cannot tell
# whether a restricted document exists. The assignment refusal wording is "I don't know."
_STANDARD_REFUSAL = "I don't know."

REFUSAL_MESSAGES: dict[RefusalReason, str] = {
    RefusalReason.INSUFFICIENT_EVIDENCE: _STANDARD_REFUSAL,
    RefusalReason.AMBIGUOUS_QUERY: _STANDARD_REFUSAL,
    RefusalReason.UNAUTHORIZED: _STANDARD_REFUSAL,
    RefusalReason.INVALID_REQUEST: "I can't process that request.",
    RefusalReason.CITATION_VALIDATION_FAILED: _STANDARD_REFUSAL,
}


class EvidenceSource(Protocol):
    """What the workflow needs from retrieval; EvidenceRetriever is the production implementation."""

    def retrieve(self, context: object, request: RetrievalRequest) -> RetrievalResult: ...


_Update = dict[str, object]


def _terminal_or(state: WorkflowState, next_node: str) -> str:
    """Failures always win over normal flow, so no node can be skipped past a refusal."""
    if state.get("error_code") is not None:
        return "fail"
    if state.get("refusal_reason") is not None:
        return "refuse"
    return next_node


def _then(next_node: str) -> Callable[[WorkflowState], str]:
    return lambda state: _terminal_or(state, next_node)


def _after_evaluation(state: WorkflowState) -> str:
    if state.get("evidence_sufficient"):
        return _terminal_or(state, "generate_answer")
    # evaluate_evidence sets a refusal when the single rewrite is already used up.
    return _terminal_or(state, "rewrite_query")


def _after_citation_validation(state: WorkflowState) -> str:
    # validate_citations sets a refusal when the answer attempts are used up.
    return _terminal_or(state, "complete" if state.get("citations_valid") else "generate_answer")


def query_targets_other_tenant(query: str, caller_tenant: str, known_tenants: set[str]) -> bool:
    """True when the question names a tenant other than the caller's.

    Same-tenant documents must not be answered as if they belonged to that other tenant.
    """
    foreign = {tenant.lower() for tenant in known_tenants if tenant.lower() != caller_tenant.lower()}
    if not foreign:
        return False
    tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    return bool(tokens & foreign)


def _is_standard_refusal_text(answer: str) -> bool:
    normalized = answer.strip().rstrip(".").lower()
    return normalized in {"i don't know", "i dont know"}


def _answer_repair_hint(errors: tuple[str, ...], evidence_count: int) -> str:
    if errors == ("model_refusal",):
        return (
            "The evidence above is sufficient. Answer the question using those passages, "
            "quote exact figures and terms from them, and end factual sentences with [N] "
            "citations. Do not say I don't know."
        )
    if "no_citations" in errors:
        return (
            f"Add at least one citation [1] through [{evidence_count}] after each factual claim."
        )
    if "unknown_citation" in errors:
        return (
            f"Citations must use ASCII brackets with passage numbers 1 through {evidence_count} "
            "(for example [1] or [2], not 【1】). Fix invalid markers and try again."
        )
    if "empty_answer" in errors:
        return "Provide a grounded answer with at least one valid [N] citation."
    return "Fix the answer so every factual claim has valid [N] citations."


def _passages(evidence: Sequence[Evidence]) -> list[ContextPassage]:
    return [
        ContextPassage(e.document_id, e.section_id, e.title, e.text, e.version) for e in evidence
    ]


class GroundedAnswerWorkflow:
    def __init__(self, retriever: EvidenceSource, model: AssistantModel) -> None:
        self._retriever = retriever
        self._model = model
        self._graph = self._build_graph()

    # ----- public ------------------------------------------------------------------------------

    def run(
        self,
        auth: AuthContext,
        question: object,
        history: Sequence[Message] = (),
        *,
        version_selector: VersionSelector | None = None,
    ) -> WorkflowResult:
        """Run the workflow once. Never raises: every failure becomes a refusal or error result."""
        initial: WorkflowState = {
            "original_query": question,
            "auth_context": auth,
            "history": tuple(history),
            "version_selector": version_selector or VersionSelector(),
            "retrieval_attempts": 0,
            "rewrite_attempts": 0,
            "generation_attempts": 0,
            "trace": [],
        }
        try:
            final = cast(
                WorkflowState,
                self._graph.invoke(initial, config={"recursion_limit": RECURSION_LIMIT}),
            )
        except Exception:
            logger.exception("Grounded-answer workflow failed unexpectedly")
            return WorkflowResult(WorkflowStatus.ERROR, "", reason=ErrorCode.INTERNAL_ERROR.value)
        return self._to_result(final)

    # ----- graph construction ------------------------------------------------------------------

    def _build_graph(self) -> CompiledStateGraph:
        graph = StateGraph(WorkflowState)
        nodes: dict[str, Callable[[WorkflowState], _Update]] = {
            "validate_request": self._validate_request,
            "retrieve": self._retrieve,
            "evaluate_evidence": self._evaluate_evidence,
            "rewrite_query": self._rewrite_query,
            "generate_answer": self._generate_answer,
            "validate_citations": self._validate_citations,
            "complete": self._complete,
            "refuse": self._refuse,
            "fail": self._fail,
        }
        for name, function in nodes.items():
            # mypy cannot match langgraph's TypedDict protocol to a total=False state.
            graph.add_node(name, self._traced(name, function))  # type: ignore[call-overload]

        graph.add_edge(START, "validate_request")
        for source, target in (
            ("validate_request", "retrieve"),
            ("retrieve", "evaluate_evidence"),
            ("rewrite_query", "retrieve"),
            ("generate_answer", "validate_citations"),
        ):
            graph.add_conditional_edges(
                source, _then(target), {target: target, "refuse": "refuse", "fail": "fail"}
            )
        graph.add_conditional_edges(
            "evaluate_evidence",
            _after_evaluation,
            {
                "generate_answer": "generate_answer",
                "rewrite_query": "rewrite_query",
                "refuse": "refuse",
                "fail": "fail",
            },
        )
        graph.add_conditional_edges(
            "validate_citations",
            _after_citation_validation,
            {
                "complete": "complete",
                "generate_answer": "generate_answer",
                "refuse": "refuse",
                "fail": "fail",
            },
        )
        for terminal in ("complete", "refuse", "fail"):
            graph.add_edge(terminal, END)
        return graph.compile()

    @staticmethod
    def _traced(
        name: str, function: Callable[[WorkflowState], _Update]
    ) -> Callable[[WorkflowState], WorkflowState]:
        """Record the path taken and turn any unexpected exception into a controlled error."""

        def node(state: WorkflowState) -> WorkflowState:
            try:
                update = function(state)
            except Exception:
                logger.exception("Unexpected error in workflow node %s", name)
                update = {"error_code": ErrorCode.INTERNAL_ERROR}
            update["trace"] = [*state.get("trace", []), name]
            return update  # type: ignore[return-value]  # keys are WorkflowState fields

        return node

    # ----- nodes -------------------------------------------------------------------------------

    def _validate_request(self, state: WorkflowState) -> _Update:
        try:
            auth = require_auth_context(state.get("auth_context"))
            query = normalize_query(state.get("original_query"))
        except AuthenticationError:
            log_security_event(SecurityEvent.ACCESS_DENIED, reason="workflow_untrusted_context")
            return {"refusal_reason": RefusalReason.UNAUTHORIZED}
        except InvalidRequestError:
            return {"refusal_reason": RefusalReason.INVALID_REQUEST}
        return {"principal_id": auth.principal_id, "retrieval_query": query}

    def _retrieve(self, state: WorkflowState) -> _Update:
        auth = state["auth_context"]
        try:
            selector = state.get("version_selector") or VersionSelector()
            result = self._retriever.retrieve(
                auth, RetrievalRequest(state["retrieval_query"], selector)
            )
        except AuthenticationError:
            return {"refusal_reason": RefusalReason.UNAUTHORIZED}
        except InvalidRequestError:
            return {"refusal_reason": RefusalReason.INVALID_REQUEST}
        except Exception:
            # SecureRetriever/EvidenceRetriever fail closed with InternalSecurityError; anything
            # else is also treated as a retrieval failure. There is never an unfiltered retry.
            logger.exception("Retrieval failed")
            return {"error_code": ErrorCode.RETRIEVAL_FAILED}

        # Defense in depth: the retriever already filtered, but nothing unauthorized may reach
        # the model even if that layer regresses. Fail closed rather than silently drop.
        if any(not can_access_document(auth.team, e.classification) for e in result.evidence):
            log_security_event(SecurityEvent.FAIL_CLOSED, reason="evidence_authorization_violation")
            return {"error_code": ErrorCode.RETRIEVAL_FAILED}

        return {
            "retrieval_attempts": state["retrieval_attempts"] + 1,
            "retrieval_outcome": result.outcome,
            "ranking_method": result.ranking_method,
            "candidate_count": result.candidate_count,
            "evidence": result.evidence,
            "evidence_ids": tuple(e.chunk_id for e in result.evidence),
            "relevance_scores": tuple(e.rerank_score for e in result.evidence),
        }

    def _known_tenants(self) -> set[str]:
        catalog = getattr(self._retriever, "catalog", None)
        if catalog is None:
            return set()
        return {record.tenant_id for record in catalog.all_records() if record.tenant_id}

    def _evaluate_evidence(self, state: WorkflowState) -> _Update:
        auth = state["auth_context"]
        if isinstance(auth, AuthContext) and query_targets_other_tenant(
            str(state["original_query"]), auth.tenant_id, self._known_tenants()
        ):
            # Do not rewrite: a rewrite could drop the other tenant's name and answer anyway.
            return {
                "evidence_sufficient": False,
                "refusal_reason": RefusalReason.INSUFFICIENT_EVIDENCE,
                "evidence": (),
                "evidence_ids": (),
            }
        evidence = state["evidence"]
        outcome = state["retrieval_outcome"]
        sufficient = (
            outcome == RetrievalOutcome.EVIDENCE_FOUND and len(evidence) >= MIN_EVIDENCE_ITEMS
        )
        if sufficient:
            return {"evidence_sufficient": True}
        # A vague first query is not rewritten (nothing to improve it with); ask for detail.
        if outcome == RetrievalOutcome.AMBIGUOUS_QUERY and state["rewrite_attempts"] == 0:
            return {"evidence_sufficient": False, "refusal_reason": RefusalReason.AMBIGUOUS_QUERY}
        if state["rewrite_attempts"] >= MAX_QUERY_REWRITES:
            return {
                "evidence_sufficient": False,
                "refusal_reason": RefusalReason.INSUFFICIENT_EVIDENCE,
            }
        return {"evidence_sufficient": False}

    def _rewrite_query(self, state: WorkflowState) -> _Update:
        # Counted BEFORE the model call, so even a failing call can never be repeated.
        update: _Update = {"rewrite_attempts": state["rewrite_attempts"] + 1}
        try:
            rewritten = self._model.rewrite_query(str(state["retrieval_query"]), 1)
            # The rewrite is untrusted text: same validation and normalization as any query.
            update["retrieval_query"] = normalize_query(rewritten)
        except InvalidRequestError:
            update["refusal_reason"] = RefusalReason.INSUFFICIENT_EVIDENCE
        except Exception:
            logger.exception("Query rewrite failed; refusing for insufficient evidence")
            update["refusal_reason"] = RefusalReason.INSUFFICIENT_EVIDENCE
        return update

    def _generate_answer(self, state: WorkflowState) -> _Update:
        # Reached only through evaluate_evidence with sufficient evidence (see the router).
        update: _Update = {"generation_attempts": state["generation_attempts"] + 1}
        repair_hint = None
        if state["generation_attempts"] >= 1:
            repair_hint = _answer_repair_hint(
                state.get("citation_errors", ()), len(state["evidence"])
            )
        try:
            answer = self._model.generate_answer(
                str(state["original_query"]),
                state["history"],
                _passages(state["evidence"]),
                (),
                repair_hint=repair_hint,
            )
        except Exception:
            logger.exception("Answer generation failed")
            update["error_code"] = ErrorCode.GENERATION_FAILED
            return update
        # Non-text output is kept as empty so citation validation rejects it like any bad answer.
        if isinstance(answer, str):
            update["generated_answer"] = normalize_answer_citations(answer)
        else:
            update["generated_answer"] = ""
        return update

    def _validate_citations(self, state: WorkflowState) -> _Update:
        evidence = state["evidence"]
        answer = state["generated_answer"] if isinstance(state["generated_answer"], str) else ""
        if _is_standard_refusal_text(answer):
            update: _Update = {
                "citations_valid": False,
                "citation_errors": ("model_refusal",),
                "cited_evidence_ids": (),
            }
            if state["generation_attempts"] >= MAX_ANSWER_ATTEMPTS:
                update["refusal_reason"] = RefusalReason.INSUFFICIENT_EVIDENCE
            return update
        check = check_citations(answer, len(evidence))
        update: _Update = {
            "citations_valid": check.valid,
            "citation_errors": check.errors,
            "cited_evidence_ids": tuple(evidence[m - 1].chunk_id for m in check.cited),
        }
        if not check.valid and state["generation_attempts"] >= MAX_ANSWER_ATTEMPTS:
            update["refusal_reason"] = RefusalReason.CITATION_VALIDATION_FAILED
        return update

    def _complete(self, state: WorkflowState) -> _Update:
        return {"status": WorkflowStatus.ANSWERED, "final_answer": state["generated_answer"]}

    def _refuse(self, state: WorkflowState) -> _Update:
        reason = state.get("refusal_reason") or RefusalReason.INSUFFICIENT_EVIDENCE
        return {
            "status": WorkflowStatus.REFUSED,
            "refusal_reason": reason,
            "final_answer": REFUSAL_MESSAGES[reason],
        }

    def _fail(self, state: WorkflowState) -> _Update:
        return {
            "status": WorkflowStatus.ERROR,
            "error_code": state.get("error_code") or ErrorCode.INTERNAL_ERROR,
            "final_answer": "",
        }

    # ----- result ------------------------------------------------------------------------------

    @staticmethod
    def _to_result(state: WorkflowState) -> WorkflowResult:
        status = state.get("status", WorkflowStatus.ERROR)

        def result(
            answer: str, citations: tuple[Citation, ...] = (), reason: str | None = None
        ) -> WorkflowResult:
            return WorkflowResult(
                status,
                answer,
                citations,
                reason,
                retrieval_attempts=state.get("retrieval_attempts", 0),
                rewrite_attempts=state.get("rewrite_attempts", 0),
                generation_attempts=state.get("generation_attempts", 0),
                trace=tuple(state.get("trace", [])),
            )

        if status == WorkflowStatus.ANSWERED:
            cited = set(state["cited_evidence_ids"])
            citations = tuple(
                Citation(marker, e.document_id, e.version, e.section_id, e.chunk_id, e.title)
                for marker, e in enumerate(state["evidence"], start=1)
                if e.chunk_id in cited
            )
            return result(state["final_answer"], citations)
        reason = state.get("refusal_reason") or state.get("error_code") or ErrorCode.INTERNAL_ERROR
        return result(state.get("final_answer", ""), reason=reason.value)
