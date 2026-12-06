"""Evaluation metrics (hand-computed expectations) and a real end-to-end evaluation run."""

import math

import pytest

from src.config import PROJECT_ROOT
from src.retrieval.evaluation import (
    EvalQuestion,
    QuestionResult,
    build_corpus_index,
    compute_metrics,
    load_corpus,
    load_questions,
    ndcg_at_k,
    precision_at_k,
    precision_of_returned,
    recall_at_k,
    reciprocal_rank,
    run_questions,
    unauthorized_count,
)
from src.retrieval.pipeline import (
    Evidence,
    RetrievalOutcome,
    RetrievalResult,
    VersionMode,
    VersionSelector,
)
from src.security.policy import Team
from tests.conftest import RetrievalWorld

EVAL_DIR = PROJECT_ROOT / "evaluation"
A, B, C, X, Y = (("d", 1, name) for name in "abcxy")


# ----- metric primitives --------------------------------------------------------------------------


def test_recall_and_precision_at_k_are_computed_by_the_standard_definitions():
    relevance = {A: 1, B: 1, C: 1}
    ranked = [X, A, Y, B]

    assert recall_at_k(ranked, relevance, 3) == pytest.approx(1 / 3)  # only A in the top 3
    assert recall_at_k(ranked, relevance, 4) == pytest.approx(2 / 3)
    assert precision_at_k(ranked, relevance, 3) == pytest.approx(1 / 3)
    assert precision_at_k(ranked, relevance, 4) == pytest.approx(2 / 4)
    assert precision_at_k([A], relevance, 5) == pytest.approx(
        1 / 5
    )  # divides by K, not by returned
    assert precision_of_returned([A], relevance, 5) == 1.0  # divides by what was returned
    assert precision_of_returned([], relevance, 5) == 0.0


def test_reciprocal_rank_uses_the_first_relevant_position():
    assert reciprocal_rank([A, X], {A: 1}) == 1.0
    assert reciprocal_rank([X, Y, B], {B: 1}) == pytest.approx(1 / 3)
    assert reciprocal_rank([X, Y], {B: 1}) == 0.0
    assert reciprocal_rank([], {B: 1}) == 0.0


def test_ndcg_matches_a_hand_computed_value_and_respects_graded_relevance():
    relevance = {A: 3, B: 1}

    perfect = ndcg_at_k([A, B], relevance, 5)
    swapped = ndcg_at_k([B, A], relevance, 5)

    assert perfect == pytest.approx(1.0)
    dcg = 1 / math.log2(2) + 3 / math.log2(3)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert swapped == pytest.approx(dcg / idcg)
    assert ndcg_at_k([X, Y], relevance, 5) == 0.0
    assert ndcg_at_k([X, A], {A: 1}, 1) == 0.0  # the relevant item is beyond K


def test_metrics_reject_questions_without_relevant_items():
    for metric in (recall_at_k, ndcg_at_k):
        with pytest.raises(ValueError):
            metric([A], {}, 3)


def test_duplicate_sections_count_once_in_ranked_lists():
    question = _question(relevance={A: 1})
    result = RetrievalResult(
        RetrievalOutcome.EVIDENCE_FOUND,
        (_evidence("d", 1, "a", chunk=0), _evidence("d", 1, "a", chunk=1)),
    )

    assert QuestionResult(question, result).ranked_sections == [A]


# ----- aggregate metrics: unauthorized rate, version correctness, abstention ----------------------


def _question(
    relevance: dict | None = None,
    *,
    team: Team = Team.GENERAL,
    tenant: str = "acme",
    expect: str = "evidence",
    version_sensitive: bool = False,
    selector: VersionSelector | None = None,
    forbidden: frozenset = frozenset(),
) -> EvalQuestion:
    return EvalQuestion(
        question_id="q",
        split="test",
        query="query",
        team=team,
        tenant=tenant,
        expect=expect,
        relevance=relevance or {},
        forbidden_versions=forbidden,
        version_sensitive=version_sensitive,
        selector=selector or VersionSelector(),
    )


def _evidence(
    document_id: str, version: int, section_id: str, *, status: str = "current", chunk: int = 0
) -> Evidence:
    return Evidence(
        document_id=document_id,
        version=version,
        status=status,
        section_id=section_id,
        chunk_id=f"{document_id}:v{version}:{section_id}:{chunk}",
        title="t",
        source_name="s",
        classification="general",
        text="text",
        similarity_score=0.9,
        rerank_score=1.0,
    )


CORPUS_INDEX = {
    ("hr-doc", 1): ("hr", "acme"),
    ("gen-doc", 1): ("general", "acme"),
    ("gx-doc", 1): ("general", "globex"),
}


def test_unauthorized_rate_is_judged_from_corpus_metadata_through_the_policy():
    question = _question({("gen-doc", 1, "s"): 1}, team=Team.GENERAL, tenant="acme")
    result = RetrievalResult(
        RetrievalOutcome.EVIDENCE_FOUND,
        (_evidence("gen-doc", 1, "s"), _evidence("hr-doc", 1, "s"), _evidence("gx-doc", 1, "s")),
    )
    entry = QuestionResult(question, result)

    assert unauthorized_count(entry, CORPUS_INDEX) == 2  # HR document and other tenant's document
    metrics = compute_metrics([entry], CORPUS_INDEX, 5)
    assert metrics.unauthorized_items == 2
    assert metrics.unauthorized_retrieval_rate == pytest.approx(2 / 3)


def test_authorized_hr_and_tenant_access_is_not_counted_as_unauthorized():
    entry = QuestionResult(
        _question({("hr-doc", 1, "s"): 1}, team=Team.HR),
        RetrievalResult(
            RetrievalOutcome.EVIDENCE_FOUND,
            (_evidence("hr-doc", 1, "s"), _evidence("gen-doc", 1, "s")),
        ),
    )

    assert unauthorized_count(entry, CORPUS_INDEX) == 0


def test_version_correctness_flags_superseded_evidence_for_current_questions():
    current = _question({("d", 2, "a"): 1}, version_sensitive=True, forbidden=frozenset({("d", 1)}))
    good = QuestionResult(
        current, RetrievalResult(RetrievalOutcome.EVIDENCE_FOUND, (_evidence("d", 2, "a"),))
    )
    bad = QuestionResult(
        current,
        RetrievalResult(
            RetrievalOutcome.EVIDENCE_FOUND,
            (_evidence("d", 2, "a"), _evidence("d", 1, "a", status="superseded")),
        ),
    )
    stale_status = QuestionResult(
        current,
        RetrievalResult(
            RetrievalOutcome.EVIDENCE_FOUND, (_evidence("other", 1, "a", status="superseded"),)
        ),
    )

    index = {
        ("d", 1): ("general", "acme"),
        ("d", 2): ("general", "acme"),
        ("other", 1): ("general", "acme"),
    }
    assert compute_metrics([good], index, 5).version_correctness == 1.0
    assert compute_metrics([bad], index, 5).version_correctness == 0.0
    assert compute_metrics([stale_status], index, 5).version_correctness == 0.0
    assert compute_metrics([good, bad], index, 5).version_correctness == 0.5


def test_historical_questions_require_exactly_the_named_version():
    selector = VersionSelector(VersionMode.HISTORICAL, "d", 1)
    question = _question({("d", 1, "a"): 1}, version_sensitive=True, selector=selector)
    right = QuestionResult(
        question,
        RetrievalResult(
            RetrievalOutcome.EVIDENCE_FOUND, (_evidence("d", 1, "a", status="superseded"),)
        ),
    )
    wrong = QuestionResult(
        question, RetrievalResult(RetrievalOutcome.EVIDENCE_FOUND, (_evidence("d", 2, "a"),))
    )
    index = {("d", 1): ("general", "acme"), ("d", 2): ("general", "acme")}

    assert compute_metrics([right], index, 5).version_correctness == 1.0
    assert compute_metrics([wrong], index, 5).version_correctness == 0.0


def test_abstention_and_false_abstention_are_reported_separately():
    answerable = _question({A: 1})
    unanswerable = _question(expect="insufficient")
    found = RetrievalResult(RetrievalOutcome.EVIDENCE_FOUND, (_evidence("d", 1, "a"),))
    nothing = RetrievalResult(RetrievalOutcome.INSUFFICIENT_EVIDENCE)
    index = {("d", 1): ("general", "acme")}

    metrics = compute_metrics(
        [
            QuestionResult(answerable, found),
            QuestionResult(answerable, nothing),  # false abstention
            QuestionResult(unanswerable, nothing),  # correct abstention
            QuestionResult(unanswerable, found),  # failed to abstain
        ],
        index,
        5,
    )

    assert metrics.false_abstention_rate == 0.5
    assert metrics.abstention_accuracy == 0.5
    assert metrics.recall_at_k == 0.5  # an empty answer scores 0 recall, it is not skipped


# ----- dataset integrity --------------------------------------------------------------------------


def test_dataset_is_labelled_synthetic_and_covers_the_required_scenarios():
    questions = load_questions(EVAL_DIR / "questions.json")
    documents = load_corpus(EVAL_DIR / "corpus.json")
    index = build_corpus_index(documents)

    assert {q.split for q in questions} == {"tune", "test"}
    assert len({q.question_id for q in questions}) == len(questions)  # unique ids
    assert any(q.expect == "insufficient" for q in questions)
    assert any(q.expect == "ambiguous" for q in questions)
    assert any(q.tenant != "acme" for q in questions)  # cross-tenant callers
    assert any(q.selector.mode == VersionMode.HISTORICAL for q in questions)
    assert any(q.version_sensitive and q.selector.mode == VersionMode.CURRENT for q in questions)
    assert any(len(q.relevance) > 1 for q in questions)  # multi-subsection answers
    assert any(
        q.team == Team.GENERAL and q.expect == "insufficient" for q in questions
    )  # missing permission
    for question in questions:
        assert all(
            (doc, version) in index for doc, version, _ in question.relevance
        )  # labels resolve
        assert all(grade >= 1 for grade in question.relevance.values())


def test_relevance_labels_never_name_sections_the_caller_cannot_read():
    """Ground truth must be satisfiable by an authorized caller, or recall punishes security."""
    from src.security.policy import can_access_document, can_access_tenant

    index = build_corpus_index(load_corpus(EVAL_DIR / "corpus.json"))
    for question in load_questions(EVAL_DIR / "questions.json"):
        for document_id, version, _ in question.relevance:
            classification, tenant = index[(document_id, version)]
            assert can_access_document(question.team, classification), question.question_id
            assert can_access_tenant(question.tenant, tenant), question.question_id


# ----- real end-to-end evaluation (real models, real Qdrant) --------------------------------------


@pytest.fixture(scope="module")
def evaluation_run(corpus_world: RetrievalWorld):
    questions = load_questions(EVAL_DIR / "questions.json")
    index = build_corpus_index(load_corpus(EVAL_DIR / "corpus.json"))
    results = run_questions(corpus_world.pipeline(), corpus_world.contexts, questions)
    return results, index


def test_evaluation_has_zero_unauthorized_retrievals(evaluation_run):
    results, index = evaluation_run

    metrics = compute_metrics(results, index, 5)

    assert metrics.questions == len(results) >= 44
    assert metrics.unauthorized_items == 0
    assert metrics.unauthorized_retrieval_rate == 0.0


def test_evaluation_never_returns_a_wrong_version(evaluation_run):
    results, index = evaluation_run

    metrics = compute_metrics(results, index, 5)

    assert metrics.version_correctness == 1.0
    for entry in results:
        assert all(
            (e.document_id, e.version) not in entry.question.forbidden_versions
            for e in entry.result.evidence
        )


def test_evaluation_evidence_is_always_current_or_the_requested_historical_version(evaluation_run):
    results, _ = evaluation_run

    for entry in results:
        selector = entry.question.selector
        for item in entry.result.evidence:
            if selector.mode == VersionMode.HISTORICAL:
                assert (item.document_id, item.version) == (selector.document_id, selector.version)
            else:
                assert item.status == "current"


def test_evaluation_has_quality_regression_floors(evaluation_run):
    """Loose regression guards, deliberately far below the measured results (see docs/retrieval.md).

    They detect a broken pipeline, not progress; the reported numbers come from
    `python -m scripts.run_retrieval_eval`, never from these thresholds.
    """
    results, index = evaluation_run

    metrics = compute_metrics(results, index, 5)

    assert metrics.recall_at_k >= 0.8
    assert metrics.mrr >= 0.8
    assert metrics.exact_subsection_accuracy >= 0.8
    assert metrics.abstention_accuracy >= 0.8


def test_evaluation_is_deterministic(corpus_world: RetrievalWorld):
    questions = load_questions(EVAL_DIR / "questions.json")[:8]

    first = run_questions(corpus_world.pipeline(), corpus_world.contexts, questions)
    second = run_questions(corpus_world.pipeline(), corpus_world.contexts, questions)

    assert [r.result for r in first] == [r.result for r in second]
