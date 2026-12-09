"""Automated Q01–Q35 answerable evaluation (retrieval + grounded answers)."""

from __future__ import annotations

import pytest

from src.assistant.workflow import GroundedAnswerWorkflow
from src.config import PROJECT_ROOT
from src.evaluation.answer_quality import (
    _contains_phrase,
    answerable_question_ids,
    evaluate_retrieval_for_answerable,
    evaluate_workflow_answer,
    load_answer_specs,
    questions_by_id,
)
from src.retrieval.evaluation import build_corpus_index, load_corpus, load_questions, run_questions
from tests.conftest import RetrievalWorld
from tests.eval_reference_model import GroundTruthAnswerModel

EVAL_DIR = PROJECT_ROOT / "evaluation"
SPECS = load_answer_specs(EVAL_DIR / "answers.json")
ANSWERABLE = answerable_question_ids(SPECS)


@pytest.fixture(scope="module")
def answerable_evaluation(corpus_world: RetrievalWorld):
    questions = [questions_by_id(load_questions(EVAL_DIR / "questions.json"))[qid] for qid in ANSWERABLE]
    index = build_corpus_index(load_corpus(EVAL_DIR / "corpus.json"))
    retrieval = run_questions(corpus_world.pipeline(), corpus_world.contexts, questions)
    return questions, retrieval, index


@pytest.mark.parametrize("question_id", ANSWERABLE)
def test_answerable_retrieval_recall(answerable_evaluation, question_id: str):
    questions, retrieval, _ = answerable_evaluation
    by_id = {entry.question.question_id: entry for entry in retrieval}
    violations = evaluate_retrieval_for_answerable(by_id[question_id])
    assert violations == [], f"{question_id}: {violations}"


@pytest.mark.parametrize("question_id", ANSWERABLE)
def test_answerable_grounded_answer_quality(corpus_world: RetrievalWorld, question_id: str):
    catalog = questions_by_id(load_questions(EVAL_DIR / "questions.json"))
    question = catalog[question_id]
    spec = SPECS[question_id]
    model = GroundTruthAnswerModel(spec)
    workflow = GroundedAnswerWorkflow(corpus_world.pipeline(), model)
    auth = corpus_world.contexts.context_for(question.team, question.tenant)
    result = workflow.run(auth, question.query, version_selector=question.selector)
    # Recover evidence length from workflow trace via rerun retrieval
    from src.retrieval.pipeline import RetrievalRequest

    retrieval = corpus_world.pipeline().retrieve(auth, RetrievalRequest(question.query, question.selector))
    evaluation = evaluate_workflow_answer(result, spec, retrieval.evidence)
    assert evaluation.passed, evaluation.violations


def test_required_phrase_matching_tolerates_common_llm_paraphrases():
    assert _contains_phrase("Yes, multi\u2011factor authentication is mandatory [1].", "multi-factor")
    assert _contains_phrase("MFA is mandatory for all accounts.", "multi-factor")
    assert _contains_phrase("The range is **95,000** to 130000 dollars.", "95000")
    assert _contains_phrase("Core hours are 10 am to 4pm.", "10am")