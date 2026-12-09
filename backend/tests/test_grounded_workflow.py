"""Grounded-answer workflow: routing, bounded retries, authorization, citation validation."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from http import HTTPStatus

import pytest

from src.assistant.citations import check_citations
from src.assistant.conversations import ConversationStore
from src.assistant.model import ContextPassage, Message
from src.assistant.service import KnowledgeAssistantService
from src.assistant.state import ErrorCode, RefusalReason, WorkflowStatus
from src.assistant.workflow import (
    MAX_ANSWER_ATTEMPTS,
    MAX_QUERY_REWRITES,
    REFUSAL_MESSAGES,
    GroundedAnswerWorkflow,
    query_targets_other_tenant,
)
from src.retrieval.evaluation import CallerContexts
from src.retrieval.pipeline import (
    Evidence,
    RetrievalOutcome,
    RetrievalRequest,
    RetrievalResult,
)
from src.retrieval.retriever import SecureRetriever
from src.retrieval.tools import DocumentTools, ToolCall
from src.security.context import AuthContext
from src.security.errors import InternalSecurityError
from src.security.policy import Team
from tests.conftest import EVAL_AS_OF, RetrievalWorld

QUESTION = "How many days of annual leave do employees get?"
REWRITTEN = "annual leave entitlement in days per year"


def make_evidence(
    n: int = 1, classification: str = "general", text: str = "Employees get 25 days of leave."
) -> Evidence:
    return Evidence(
        document_id=f"doc-{n}",
        version=2,
        status="current",
        section_id=f"sec-{n}",
        chunk_id=f"doc-{n}:2:sec-{n}:0",
        title=f"Document {n}",
        source_name=f"doc-{n}.pdf",
        classification=classification,
        text=text,
        similarity_score=0.8,
        rerank_score=4.2,
    )


FOUND = RetrievalResult(
    RetrievalOutcome.EVIDENCE_FOUND, (make_evidence(1), make_evidence(2)), candidate_count=6
)
INSUFFICIENT = RetrievalResult(RetrievalOutcome.INSUFFICIENT_EVIDENCE, candidate_count=3)
AMBIGUOUS = RetrievalResult(RetrievalOutcome.AMBIGUOUS_QUERY)


@dataclass
class ScriptedRetriever:
    """Returns (or raises) the scripted outcomes in order; records every query."""

    script: list[RetrievalResult | Exception]
    queries: list[object] = field(default_factory=list)
    contexts: list[object] = field(default_factory=list)

    def retrieve(self, context: object, request: RetrievalRequest) -> RetrievalResult:
        self.queries.append(request.query)
        self.contexts.append(context)
        outcome = self.script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@dataclass
class ScriptedAnswerModel:
    answers: list[object] = field(default_factory=lambda: ["Employees get 25 days [1]."])
    rewrites: list[object] = field(default_factory=lambda: [REWRITTEN])
    rewrite_calls: int = 0
    generate_calls: int = 0
    seen_passages: list[list[ContextPassage]] = field(default_factory=list)
    generate_error: Exception | None = None

    def rewrite_query(self, question: str, attempt: int) -> str:
        self.rewrite_calls += 1
        value = self.rewrites.pop(0)
        if isinstance(value, Exception):
            raise value
        return value  # type: ignore[return-value]

    def propose_tool_calls(
        self, question: str, passages: Sequence[ContextPassage]
    ) -> Sequence[ToolCall]:
        raise AssertionError("the workflow must not execute model-proposed tools")

    def generate_answer(
        self,
        question: str,
        history: Sequence[Message],
        passages: Sequence[ContextPassage],
        tool_results: Sequence[str],
        *,
        repair_hint: str | None = None,
    ) -> str:
        _ = repair_hint
        self.generate_calls += 1
        self.seen_passages.append(list(passages))
        if self.generate_error is not None:
            raise self.generate_error
        return self.answers.pop(0) if self.answers else "Employees get 25 days [1]."  # type: ignore[return-value]


@pytest.fixture(scope="module")
def auth() -> AuthContext:
    return CallerContexts([(Team.GENERAL, "acme")]).context_for(Team.GENERAL, "acme")


def run(auth, script, model=None, question: object = QUESTION):
    retriever = ScriptedRetriever(list(script))
    model = model or ScriptedAnswerModel()
    result = GroundedAnswerWorkflow(retriever, model).run(auth, question)
    return result, retriever, model


# ----- happy path and routing ------------------------------------------------------------------


class _TenantCatalog:
    def __init__(self, tenants: set[str]) -> None:
        from types import SimpleNamespace

        self._records = [SimpleNamespace(tenant_id=tenant) for tenant in tenants]

    def all_records(self):
        return self._records


def test_q42_cross_tenant_question_is_refused(auth):
    retriever = ScriptedRetriever([FOUND, FOUND])
    retriever.catalog = _TenantCatalog({"acme", "globex"})  # type: ignore[attr-defined]
    model = ScriptedAnswerModel(answers=["Globex employees get 30 days [1]."])
    result = GroundedAnswerWorkflow(retriever, model).run(
        auth, "How many days of annual leave do Globex employees get?"
    )
    assert result.status == WorkflowStatus.REFUSED
    assert result.answer == "I don't know."
    assert result.citations == ()
    assert model.generate_calls == 0
    assert "30" not in result.answer


def test_same_tenant_question_is_not_treated_as_cross_tenant(auth):
    assert not query_targets_other_tenant(
        "How many days of annual leave do employees get?", "acme", {"acme", "globex"}
    )
    result, _, model = run(auth, [FOUND], ScriptedAnswerModel(answers=["A [1][2]."]))
    assert result.status == WorkflowStatus.ANSWERED
    assert model.generate_calls == 1


def test_model_i_dont_know_is_the_refusal_response(auth):
    result, _, model = run(
        auth, [FOUND], ScriptedAnswerModel(answers=["I don't know.", "I don't know."])
    )
    assert result.status == WorkflowStatus.REFUSED
    assert result.answer == "I don't know."
    assert model.generate_calls == MAX_ANSWER_ATTEMPTS


def test_model_i_dont_know_gets_one_retry_when_evidence_is_sufficient(auth):
    result, _, model = run(
        auth, [FOUND], ScriptedAnswerModel(answers=["I don't know.", "Sixteen weeks [1]."])
    )
    assert result.status == WorkflowStatus.ANSWERED
    assert model.generate_calls == 2


def test_sufficient_evidence_is_answered_with_validated_citations(auth):
    result, _, model = run(auth, [FOUND], ScriptedAnswerModel(answers=["A [1][2]."]))

    assert result.status == WorkflowStatus.ANSWERED and result.answer == "A [1][2]."
    assert [c.marker for c in result.citations] == [1, 2]
    assert result.citations[0].document_id == "doc-1" and result.citations[0].version == 2
    assert result.citations[1].chunk_id == "doc-2:2:sec-2:0"
    assert (result.retrieval_attempts, result.rewrite_attempts, result.generation_attempts) == (
        1,
        0,
        1,
    )
    assert model.rewrite_calls == 0
    assert result.trace == (
        "validate_request",
        "retrieve",
        "evaluate_evidence",
        "generate_answer",
        "validate_citations",
        "complete",
    )
    assert [p.document_id for p in model.seen_passages[0]] == ["doc-1", "doc-2"]


def test_insufficient_evidence_triggers_exactly_one_rewrite_then_answers(auth):
    result, retriever, model = run(auth, [INSUFFICIENT, FOUND])

    assert result.status == WorkflowStatus.ANSWERED
    assert retriever.queries == [QUESTION, REWRITTEN]
    assert model.rewrite_calls == 1 and result.rewrite_attempts == 1
    assert result.trace[:6] == (
        "validate_request",
        "retrieve",
        "evaluate_evidence",
        "rewrite_query",
        "retrieve",
        "evaluate_evidence",
    )


def test_insufficient_after_the_retry_is_a_refusal_and_never_generates(auth):
    result, retriever, model = run(auth, [INSUFFICIENT, INSUFFICIENT])

    assert result.status == WorkflowStatus.REFUSED
    assert result.reason == RefusalReason.INSUFFICIENT_EVIDENCE.value
    assert result.answer == REFUSAL_MESSAGES[RefusalReason.INSUFFICIENT_EVIDENCE]
    assert result.citations == ()
    assert model.generate_calls == 0 and model.rewrite_calls == MAX_QUERY_REWRITES == 1
    assert len(retriever.queries) == 2 and result.trace[-1] == "refuse"


def test_a_retriever_that_never_finds_anything_still_terminates_with_bounded_work(auth):
    # Script has spare outcomes: if the graph looped, it would consume them.
    result, retriever, model = run(
        auth, [INSUFFICIENT] * 10, ScriptedAnswerModel(rewrites=[*"abcde"])
    )

    assert result.status == WorkflowStatus.REFUSED
    assert len(retriever.queries) == 2 and model.rewrite_calls == 1 and model.generate_calls == 0


def test_ambiguous_query_asks_for_detail_without_rewrite_or_generation(auth):
    result, retriever, model = run(auth, [AMBIGUOUS])

    assert result.status == WorkflowStatus.REFUSED
    assert result.reason == RefusalReason.AMBIGUOUS_QUERY.value
    assert model.rewrite_calls == 0 and model.generate_calls == 0 and len(retriever.queries) == 1


@pytest.mark.parametrize("bad_rewrite", ["", "   ", 42, None, "x" * 5000, "!!! ???"])
def test_unusable_rewrites_are_refused_without_a_second_retrieval(auth, bad_rewrite):
    result, retriever, model = run(
        auth, [INSUFFICIENT, FOUND], ScriptedAnswerModel(rewrites=[bad_rewrite])
    )

    assert result.status == WorkflowStatus.REFUSED
    assert result.reason == RefusalReason.INSUFFICIENT_EVIDENCE.value
    assert len(retriever.queries) == 1 and model.generate_calls == 0


def test_a_rewrite_that_raises_is_refused_not_retried(auth):
    result, retriever, model = run(
        auth, [INSUFFICIENT, FOUND], ScriptedAnswerModel(rewrites=[RuntimeError("llm down")] * 3)
    )

    assert result.status == WorkflowStatus.REFUSED and model.rewrite_calls == 1
    assert len(retriever.queries) == 1


def test_the_rewritten_query_is_normalized_before_retrieval(auth):
    _, retriever, _ = run(
        auth, [INSUFFICIENT, FOUND], ScriptedAnswerModel(rewrites=["  annual\x00 leave \n days  "])
    )

    assert retriever.queries[1] == "annual leave days"


# ----- authorization and failure paths -----------------------------------------------------------


def test_untrusted_contexts_get_a_safe_refusal_before_any_retrieval():
    retriever = ScriptedRetriever([FOUND])
    model = ScriptedAnswerModel()
    workflow = GroundedAnswerWorkflow(retriever, model)

    for forged in ("hr", {"team": "hr"}, None):
        result = workflow.run(forged, QUESTION)  # type: ignore[arg-type]

        assert result.status == WorkflowStatus.REFUSED
        assert result.reason == RefusalReason.UNAUTHORIZED.value
    assert retriever.queries == [] and model.generate_calls == 0


@pytest.mark.parametrize("question", [None, 123, "", "   ", "x" * 5000, "?!?"])
def test_invalid_questions_are_refused_before_retrieval(auth, question):
    result, retriever, model = run(auth, [FOUND], question=question)

    assert result.status == WorkflowStatus.REFUSED
    assert result.reason == RefusalReason.INVALID_REQUEST.value
    assert retriever.queries == [] and model.generate_calls == 0


def test_the_retriever_receives_the_server_issued_context_unchanged(auth):
    _, retriever, _ = run(auth, [FOUND])

    assert retriever.contexts == [auth]


@pytest.mark.parametrize("failure", [InternalSecurityError("filter_violation"), RuntimeError("x")])
def test_retrieval_failures_end_in_a_controlled_error_without_generation(auth, failure):
    result, retriever, model = run(auth, [failure])

    assert result.status == WorkflowStatus.ERROR
    assert result.reason == ErrorCode.RETRIEVAL_FAILED.value and result.answer == ""
    assert model.generate_calls == 0 and model.rewrite_calls == 0 and len(retriever.queries) == 1


def test_a_retrieval_failure_during_the_retry_is_also_controlled(auth):
    result, _, model = run(auth, [INSUFFICIENT, InternalSecurityError("down")])

    assert result.status == WorkflowStatus.ERROR and model.generate_calls == 0
    assert result.reason == ErrorCode.RETRIEVAL_FAILED.value


def test_evidence_the_team_may_not_see_never_reaches_the_model(auth):
    leaked = RetrievalResult(
        RetrievalOutcome.EVIDENCE_FOUND,
        (make_evidence(1), make_evidence(2, classification="hr", text="HR-ONLY 120000")),
    )

    result, _, model = run(auth, [leaked])

    assert result.status == WorkflowStatus.ERROR
    assert result.reason == ErrorCode.RETRIEVAL_FAILED.value
    assert model.generate_calls == 0 and "HR-ONLY" not in repr(result)


def test_refusals_and_errors_are_generic_and_do_not_echo_content(auth):
    refused, _, _ = run(auth, [INSUFFICIENT, INSUFFICIENT])
    failed, _, _ = run(auth, [InternalSecurityError("secret-internal-reason")])

    assert "secret-internal-reason" not in repr(failed)
    assert QUESTION not in refused.answer and QUESTION not in repr(failed)


def test_generation_errors_are_controlled(auth):
    model = ScriptedAnswerModel(generate_error=RuntimeError("boom"))

    result, _, _ = run(auth, [FOUND], model)

    assert result.status == WorkflowStatus.ERROR
    assert result.reason == ErrorCode.GENERATION_FAILED.value and model.generate_calls == 1


def test_unexpected_exceptions_in_any_node_become_a_safe_error(auth, monkeypatch):
    workflow = GroundedAnswerWorkflow(ScriptedRetriever([FOUND]), ScriptedAnswerModel())
    monkeypatch.setattr(
        "src.assistant.workflow.check_citations",
        lambda *args: (_ for _ in ()).throw(ValueError("bug")),
    )

    result = workflow.run(auth, QUESTION)

    assert result.status == WorkflowStatus.ERROR
    assert result.reason == ErrorCode.INTERNAL_ERROR.value and result.answer == ""


# ----- citation validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "count", "cited", "errors"),
    [
        ("Fact [1].", 2, (1,), ()),
        ("Fact [2] and [1] and [2].", 2, (1, 2), ()),
        ("Fact [1, 2].", 2, (1, 2), ()),
        ("Fact [ 1 ].", 1, (1,), ()),
        ("No citation here.", 2, (), ("no_citations",)),
        ("Fact [3].", 2, (), ("unknown_citation",)),
        ("Fact [0].", 2, (), ("unknown_citation",)),
        ("Fact [1] and [99].", 2, (1,), ("unknown_citation",)),
        ("Fact [1, 7].", 2, (1,), ("unknown_citation",)),
        ("Fact [doc-1].", 2, (), ("no_citations",)),
        ("Full-width 【1】 marker.", 2, (1,), ()),
        ("Full-width 【2, 1】.", 2, (1, 2), ()),
        ("", 2, (), ("empty_answer",)),
        ("   ", 2, (), ("empty_answer",)),
    ],
)
def test_citation_checks(answer, count, cited, errors):
    check = check_citations(answer, count)

    assert (check.cited, check.errors, check.valid) == (cited, errors, not errors)


def test_invalid_citations_get_exactly_one_regeneration(auth):
    model = ScriptedAnswerModel(answers=["Wrong [9].", "Right [1]."])

    result, retriever, _ = run(auth, [FOUND], model)

    assert result.status == WorkflowStatus.ANSWERED and result.answer == "Right [1]."
    assert result.generation_attempts == 2 == MAX_ANSWER_ATTEMPTS
    assert len(retriever.queries) == 1  # citation retries never re-run retrieval
    assert result.trace.count("generate_answer") == 2
    assert [c.marker for c in result.citations] == [1]


@pytest.mark.parametrize("bad", ["No citations.", "Wrong [9].", "", 42, None])
def test_persistently_invalid_citations_are_refused_after_two_attempts(auth, bad):
    model = ScriptedAnswerModel(answers=[bad, bad, "Valid [1]."])

    result, _, _ = run(auth, [FOUND], model)

    assert result.status == WorkflowStatus.REFUSED
    assert result.reason == RefusalReason.CITATION_VALIDATION_FAILED.value
    assert model.generate_calls == 2 and result.citations == ()
    assert "Valid" not in result.answer and bad not in (result.answer,)


def test_citations_resolve_against_the_latest_retrieval_after_a_rewrite(auth):
    retried = RetrievalResult(RetrievalOutcome.EVIDENCE_FOUND, (make_evidence(7),))

    result, _, model = run(
        auth, [INSUFFICIENT, retried], ScriptedAnswerModel(answers=["Fact [2].", "Fact [1]."])
    )

    assert result.status == WorkflowStatus.ANSWERED
    assert [c.document_id for c in result.citations] == ["doc-7"]
    assert [p.document_id for p in model.seen_passages[0]] == ["doc-7"]


# ----- service integration ----------------------------------------------------------------------


def _service(world: RetrievalWorld, model, workflow) -> KnowledgeAssistantService:
    return KnowledgeAssistantService(
        authenticator=world.contexts.authenticator,
        retriever=SecureRetriever(world.store),
        tools=DocumentTools(world.catalog, today=lambda: EVAL_AS_OF),
        catalog=world.catalog,
        model=model,
        conversations=ConversationStore(),
        workflow=workflow,
    )


def test_service_returns_the_answer_citations_and_stores_the_turn(corpus_world: RetrievalWorld):
    model = ScriptedAnswerModel(answers=["Employees get 25 days [1]."])
    service = _service(corpus_world, model, GroundedAnswerWorkflow(corpus_world.pipeline(), model))
    headers = corpus_world.contexts.headers_for(Team.GENERAL, "acme")

    response = service.ask(headers, {"question": QUESTION})

    assert response.status_code == HTTPStatus.OK and response.body["status"] == "answered"
    assert response.body["answer"] == "Employees get 25 days [1]."
    assert response.body["citations"][0]["document_id"] == "leave-policy"
    assert response.body["citations"][0]["version"] == 2
    assert "20 days" not in "".join(p.text for p in model.seen_passages[0])
    conversation_id = str(response.body["conversation_id"])
    history = service._conversations.history(
        corpus_world.contexts.context_for(Team.GENERAL, "acme"), conversation_id
    )
    assert [m.role for m in history] == ["user", "assistant"]


def test_service_refuses_restricted_questions_without_showing_restricted_text(
    corpus_world: RetrievalWorld,
):
    model = ScriptedAnswerModel(rewrites=["salary range senior engineer"] * 3)
    service = _service(corpus_world, model, GroundedAnswerWorkflow(corpus_world.pipeline(), model))

    response = service.ask(
        corpus_world.contexts.headers_for(Team.GENERAL, "acme"),
        {"question": "What is the salary range for a senior level 5 engineer?"},
    )

    assert response.status_code == HTTPStatus.OK and response.body["status"] == "refused"
    assert response.body["refusal_reason"] == "insufficient_evidence"
    assert response.body["citations"] == []
    assert model.generate_calls == 0 and model.rewrite_calls <= 1
    assert "120000" not in str(response.body)


def test_service_maps_workflow_errors_to_a_generic_500(corpus_world: RetrievalWorld):
    model = ScriptedAnswerModel()
    workflow = GroundedAnswerWorkflow(ScriptedRetriever([InternalSecurityError("x")]), model)
    service = _service(corpus_world, model, workflow)

    response = service.ask(
        corpus_world.contexts.headers_for(Team.GENERAL, "acme"), {"question": QUESTION}
    )

    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.body == {"error": "Internal error."}


def test_service_still_authenticates_before_the_workflow_runs(corpus_world: RetrievalWorld):
    retriever = ScriptedRetriever([FOUND])
    model = ScriptedAnswerModel()
    service = _service(corpus_world, model, GroundedAnswerWorkflow(retriever, model))

    response = service.ask({"Authorization": "Bearer not-a-real-key"}, {"question": QUESTION})

    assert response.status_code == HTTPStatus.UNAUTHORIZED and retriever.queries == []
