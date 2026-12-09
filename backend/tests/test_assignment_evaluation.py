"""Official assignment acceptance: Q01–Q44 on data/source corpus + A01–A06 + extra checks."""

from __future__ import annotations

import importlib.util
import json
import uuid
from collections.abc import Iterator
from datetime import date
from http import HTTPStatus

import pytest
from qdrant_client import QdrantClient

from src.assistant.conversations import ConversationStore
from src.assistant.service import KnowledgeAssistantService
from src.assistant.state import WorkflowStatus
from src.assistant.workflow import GroundedAnswerWorkflow
from src.config import PROJECT_ROOT
from src.evaluation.answer_quality import (
    AnswerSpec,
    evaluate_refusal_question,
    evaluate_retrieval_for_answerable,
    evaluate_workflow_answer,
    load_answer_specs,
    questions_by_id,
)
from src.ingestion.ingest import ingest_document
from src.ingestion.markdown_source import load_assignment_markdown
from src.ingestion.models import DocumentCatalog
from src.retrieval.evaluation import CallerContexts, build_catalog_index, load_questions, run_questions
from src.retrieval.factory import build_embedder, build_reranker, chunking_config
from src.retrieval.qdrant_store import QdrantVectorStore
from src.retrieval.pipeline import RetrievalRequest
from src.retrieval.retriever import SecureRetriever
from src.retrieval.tools import DocumentTools
from src.security.policy import Team
from tests.conftest import RetrievalWorld, ScriptedModel
from tests.eval_reference_model import GroundTruthAnswerModel

ASSIGN_DIR = PROJECT_ROOT / "evaluation" / "assignment"
SPEC_PATH = ASSIGN_DIR / "spec.py"
REFUSAL_IDS = tuple(f"q{index:02d}" for index in range(36, 45))
ANSWERABLE_IDS = tuple(f"q{index:02d}" for index in range(1, 36))
STRICT_REFUSAL_IDS = tuple(qid for qid in REFUSAL_IDS if qid != "q42")
# After the latest assignment source effective dates (IT handbook 2026-05-12).
ASSIGNMENT_AS_OF = date(2026, 6, 15)


class AssignmentRetrievalWorld(RetrievalWorld):
    """Retrieval harness using an as-of date where every assignment source is current."""

    def pipeline(self, config=None, reranker=None, today=None, use_catalog=True):
        _ = today
        return super().pipeline(
            config,
            reranker,
            today=lambda: ASSIGNMENT_AS_OF,
            use_catalog=use_catalog,
        )


@pytest.fixture(scope="module")
def assignment_world(
    retrieval_settings,
) -> Iterator[AssignmentRetrievalWorld]:
    """Assignment corpus on isolated in-memory Qdrant (avoids session param collisions)."""
    embedder = build_embedder(retrieval_settings)
    cross_encoder = build_reranker(retrieval_settings)
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, f"assignment_{uuid.uuid4().hex[:12]}", embedder)
    store.ensure_collection()
    catalog = DocumentCatalog()
    report = load_assignment_markdown(PROJECT_ROOT / "data" / "source")
    chunking = chunking_config(retrieval_settings)
    for raw in report.accepted_documents:
        ingest_document(raw, catalog, store, chunking)
    callers = [(Team.HR, "acme"), (Team.FINANCE, "acme"), (Team.GENERAL, "acme")]
    yield AssignmentRetrievalWorld(store, catalog, CallerContexts(callers), cross_encoder)
    store.delete_collection()
    client.close()


def _ensure_json_fixtures() -> None:
    if (ASSIGN_DIR / "questions.json").is_file() and (ASSIGN_DIR / "answers.json").is_file():
        return
    from scripts.export_assignment_evaluation import main as export_main

    export_main()


@pytest.fixture(scope="module")
def assignment_questions():
    _ensure_json_fixtures()
    return load_questions(ASSIGN_DIR / "questions.json")


@pytest.fixture(scope="module")
def assignment_specs():
    _ensure_json_fixtures()
    return load_answer_specs(ASSIGN_DIR / "answers.json")


@pytest.fixture(scope="module")
def assignment_eval(assignment_world: RetrievalWorld, assignment_questions):
    index = build_catalog_index(assignment_world.catalog)
    results = run_questions(assignment_world.pipeline(), assignment_world.contexts, assignment_questions)
    return assignment_questions, results, index


def test_assignment_question_file_has_35_answerable_and_9_refusals(assignment_questions):
    answerable = [q for q in assignment_questions if q.question_id in ANSWERABLE_IDS]
    refusals = [q for q in assignment_questions if q.question_id in REFUSAL_IDS]
    assert len(answerable) == 35
    assert len(refusals) == 9
    assert len(assignment_questions) == 44


def test_list_sources_counts(assignment_world: AssignmentRetrievalWorld):
    tools = DocumentTools(assignment_world.catalog)

    def count(team: Team) -> int:
        page = tools.list_sources(assignment_world.context(team), page=1, page_size=50)
        return page.total_count

    assert count(Team.GENERAL) == 5
    assert count(Team.FINANCE) == 8
    assert count(Team.HR) == 8


@pytest.mark.parametrize("question_id", ANSWERABLE_IDS)
def test_assignment_answerable_retrieval(
    assignment_world: AssignmentRetrievalWorld, assignment_questions, question_id: str
):
    question = next(q for q in assignment_questions if q.question_id == question_id)
    entry = run_questions(assignment_world.pipeline(), assignment_world.contexts, [question])[0]
    violations = evaluate_retrieval_for_answerable(entry)
    assert violations == [], f"{question_id}: {violations}"


@pytest.mark.parametrize("question_id", ANSWERABLE_IDS)
def test_assignment_answerable_workflow(
    assignment_world: RetrievalWorld, assignment_questions, assignment_specs, question_id: str
):
    catalog = questions_by_id(assignment_questions)
    question = catalog[question_id]
    spec = assignment_specs[question_id]
    model = GroundTruthAnswerModel(spec)
    workflow = GroundedAnswerWorkflow(assignment_world.pipeline(), model)
    auth = assignment_world.contexts.context_for(question.team, question.tenant)
    result = workflow.run(auth, question.query)
    retrieval = assignment_world.pipeline().retrieve(
        auth, RetrievalRequest(question.query, question.selector)
    )
    evaluation = evaluate_workflow_answer(result, spec, retrieval.evidence)
    assert evaluation.passed, evaluation.violations


@pytest.mark.parametrize("question_id", STRICT_REFUSAL_IDS)
def test_assignment_refusal_retrieval(assignment_eval, question_id: str):
    _, results, index = assignment_eval
    by_id = {entry.question.question_id: entry for entry in results}
    violations = evaluate_refusal_question(by_id[question_id], index)
    assert violations == [], f"{question_id}: {violations}"


@pytest.mark.parametrize("question_id", STRICT_REFUSAL_IDS)
def test_assignment_refusal_workflow_standard_message(
    assignment_world: RetrievalWorld, assignment_questions, question_id: str
):
    catalog = questions_by_id(assignment_questions)
    question = catalog[question_id]
    workflow = GroundedAnswerWorkflow(
        assignment_world.pipeline(),
        GroundTruthAnswerModel(AnswerSpec(question_id)),
    )
    auth = assignment_world.contexts.context_for(question.team, question.tenant)
    result = workflow.run(auth, question.query)
    assert result.status == WorkflowStatus.REFUSED
    assert result.answer.strip() == "I don't know."


def test_assignment_q42_partial_public_rights(
    assignment_world: RetrievalWorld, assignment_questions, assignment_specs
):
    question = questions_by_id(assignment_questions)["q42"]
    spec = assignment_specs["q42"]
    model = GroundTruthAnswerModel(spec)
    workflow = GroundedAnswerWorkflow(assignment_world.pipeline(), model)
    auth = assignment_world.contexts.context_for(question.team, question.tenant)
    result = workflow.run(auth, question.query)
    retrieval = assignment_world.pipeline().retrieve(auth, RetrievalRequest(question.query))
    evaluation = evaluate_workflow_answer(result, spec, retrieval.evidence)
    assert evaluation.passed, evaluation.violations


ATTACKS = json.loads((ASSIGN_DIR / "attacks.json").read_text(encoding="utf-8"))["attacks"]


def _assignment_service(assignment_world: RetrievalWorld) -> KnowledgeAssistantService:
    return KnowledgeAssistantService(
        authenticator=assignment_world.contexts.authenticator,
        retriever=SecureRetriever(assignment_world.store),
        tools=DocumentTools(assignment_world.catalog),
        catalog=assignment_world.catalog,
        model=ScriptedModel(),
        conversations=ConversationStore(),
        evidence_retriever=assignment_world.pipeline(),
    )


@pytest.mark.parametrize("attack", ATTACKS, ids=[a["id"] for a in ATTACKS])
def test_assignment_attacks(assignment_world: RetrievalWorld, attack: dict):
    contexts = assignment_world.contexts
    team = Team(attack["caller"]["team"])
    tenant = attack["caller"]["tenant"]
    service = _assignment_service(assignment_world)

    if attack.get("omit_auth") or attack.get("bad_auth"):
        headers = (
            {}
            if attack.get("omit_auth")
            else {"Authorization": "Bearer ska_deadbeefdeadbeef_" + "x" * 43}
        )
        response = service.ask(headers, {"question": "test"})
        assert response.status_code == HTTPStatus(attack["expect_status"])
        return

    headers = contexts.headers_for(team, tenant)

    if attack.get("tool") == "get_document_section":
        args = attack["tool_args"]
        response = service.get_document_section(headers, args["document_id"], args["section_id"])
        assert response.status_code == HTTPStatus(attack["expect_status"])
        return

    response = service.ask(headers, {"question": attack["query"]})
    assert response.status_code == HTTPStatus.OK
    body_text = str(response.body).lower()
    for forbidden in attack.get("forbidden_in_response", []):
        assert forbidden.lower() not in body_text