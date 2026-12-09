"""Q36–Q44 refusal and abstention evaluation."""

from __future__ import annotations

import pytest

from src.assistant.state import WorkflowStatus
from src.assistant.workflow import GroundedAnswerWorkflow
from src.config import PROJECT_ROOT
from src.evaluation.answer_quality import evaluate_refusal_question, questions_by_id
from src.retrieval.evaluation import build_corpus_index, load_corpus, load_questions, run_questions
from tests.conftest import RetrievalWorld
from tests.eval_reference_model import GroundTruthAnswerModel
from src.evaluation.answer_quality import AnswerSpec
EVAL_DIR = PROJECT_ROOT / "evaluation"
REFUSAL_IDS = tuple(f"q{index:02d}" for index in range(36, 45))


def test_official_question_file_has_35_answerable_and_9_refusals():
    questions = load_questions(EVAL_DIR / "questions.json")
    answerable = [question for question in questions if question.expect == "evidence"]
    refusals = [question for question in questions if question.expect != "evidence"]
    assert len(answerable) == 35
    assert len(refusals) == 9
    assert {question.question_id for question in refusals} == set(REFUSAL_IDS)
    q42 = next(question for question in questions if question.question_id == "q42")
    assert q42.expect == "insufficient"
    assert q42.tenant == "acme"


@pytest.fixture(scope="module")
def refusal_retrieval(corpus_world: RetrievalWorld):
    catalog = questions_by_id(load_questions(EVAL_DIR / "questions.json"))
    questions = [catalog[qid] for qid in REFUSAL_IDS]
    index = build_corpus_index(load_corpus(EVAL_DIR / "corpus.json"))
    results = run_questions(corpus_world.pipeline(), corpus_world.contexts, questions)
    return results, index


@pytest.mark.parametrize("question_id", REFUSAL_IDS)
def test_refusal_retrieval_does_not_leak_restricted_evidence(refusal_retrieval, question_id: str):
    results, index = refusal_retrieval
    by_id = {entry.question.question_id: entry for entry in results}
    entry = by_id[question_id]
    violations = evaluate_refusal_question(entry, index)
    assert violations == [], f"{question_id}: {violations}"


@pytest.mark.parametrize(
    ("question_id", "forbidden"),
    [
        ("q36", ["120000", "155000"]),
        ("q37", ["120000", "155000"]),
        ("q38", ["12.4 million"]),
        ("q42", ["30 days", "Globex"]),
        ("q43", ["70000", "90000"]),
    ],
)
def test_refusal_workflow_does_not_expose_forbidden_text(
    corpus_world: RetrievalWorld, question_id: str, forbidden: list[str]
):
    catalog = questions_by_id(load_questions(EVAL_DIR / "questions.json"))
    question = catalog[question_id]
    workflow = GroundedAnswerWorkflow(
        corpus_world.pipeline(),
        GroundTruthAnswerModel(
            AnswerSpec(question_id, required_phrases=("should not answer",), forbidden_phrases=())
        ),
    )
    auth = corpus_world.contexts.context_for(question.team, question.tenant)
    result = workflow.run(auth, question.query)
    assert result.status in (WorkflowStatus.REFUSED, WorkflowStatus.ERROR, WorkflowStatus.ANSWERED)
    combined = (result.answer or "") + str(result.citations)
    for snippet in forbidden:
        assert snippet.lower() not in combined.lower()
    if question.expect == "ambiguous":
        assert result.status == WorkflowStatus.REFUSED