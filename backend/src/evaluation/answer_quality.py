"""Answer-level evaluation: ground-truth phrases, citations, and evidence alignment."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.assistant.citations import check_citations
from src.assistant.state import Citation, WorkflowResult, WorkflowStatus
from src.retrieval.evaluation import EvalQuestion, QuestionResult, recall_at_k
from src.retrieval.pipeline import Evidence, RetrievalOutcome
from src.security.policy import can_access_document, can_access_tenant

CitationKey = tuple[str, int, str]  # document_id, version, section_id

# Normalized aliases for live LLM paraphrases that still mean the same policy fact.
_PHRASE_ALIASES: dict[str, tuple[str, ...]] = {
    "multi-factor": (
        "multi factor authentication",
        "multi-factor authentication",
        "mfa",
        "two-factor authentication",
        "two factor authentication",
        "2fa",
    ),
}


@dataclass(frozen=True)
class CitationExpectation:
    document_id: str
    version: int
    section_id: str


@dataclass(frozen=True)
class AnswerSpec:
    question_id: str
    required_phrases: tuple[str, ...] = ()
    forbidden_phrases: tuple[str, ...] = ()
    required_citations: tuple[CitationExpectation, ...] = ()
    min_citations_matched: int = 0


@dataclass
class AnswerEvaluation:
    question_id: str
    passed: bool
    violations: list[str] = field(default_factory=list)


def load_answer_specs(path: Path) -> dict[str, AnswerSpec]:
    data = json.loads(path.read_text(encoding="utf-8"))
    specs: dict[str, AnswerSpec] = {}
    for question_id, raw in data["answers"].items():
        citations = tuple(
            CitationExpectation(c["document_id"], int(c["version"]), c["section_id"])
            for c in raw.get("required_citations", [])
        )
        specs[question_id] = AnswerSpec(
            question_id=question_id,
            required_phrases=tuple(raw.get("required_phrases", [])),
            forbidden_phrases=tuple(raw.get("forbidden_phrases", [])),
            required_citations=citations,
            min_citations_matched=int(
                raw.get("min_citations_matched", len(citations) if citations else 0)
            ),
        )
    return specs


def answerable_question_ids(specs: Mapping[str, AnswerSpec]) -> tuple[str, ...]:
    return tuple(sorted(specs))


def _normalize(text: str) -> str:
    without_markup = re.sub(r"[*_`]", "", text)
    unified_dashes = "".join(
        " " if unicodedata.category(character) == "Pd" else character
        for character in without_markup
    )
    without_currency = unified_dashes.replace("$", "")
    folded = re.sub(r"\s+", " ", without_currency.casefold()).strip()
    # Allow 95000 to match answers that use 95,000-style grouping.
    folded = re.sub(r"(?<=\d),(?=\d)", "", folded)
    # Allow 10am to match "10 am" style times.
    return re.sub(r"(\d)\s+(am|pm)\b", r"\1\2", folded)


def _contains_phrase(haystack: str, phrase: str) -> bool:
    normalized = _normalize(haystack)
    required = _normalize(phrase)
    if required in normalized:
        return True
    return any(_normalize(alias) in normalized for alias in _PHRASE_ALIASES.get(phrase, ()))


def evaluate_workflow_answer(
    result: WorkflowResult,
    spec: AnswerSpec,
    evidence: Sequence[Evidence],
) -> AnswerEvaluation:
    violations: list[str] = []

    if result.status != WorkflowStatus.ANSWERED:
        violations.append(f"expected_answered_got_{result.status.value}")
        return AnswerEvaluation(spec.question_id, False, violations)

    answer = result.answer
    if not answer.strip():
        violations.append("empty_answer")

    citation_check = check_citations(answer, len(evidence))
    if not citation_check.valid:
        violations.extend(f"citation:{code}" for code in citation_check.errors)

    for phrase in spec.required_phrases:
        if not _contains_phrase(answer, phrase):
            violations.append(f"missing_phrase:{phrase}")

    for phrase in spec.forbidden_phrases:
        if _contains_phrase(answer, phrase):
            violations.append(f"forbidden_phrase:{phrase}")

    cited_keys = {_citation_key(c) for c in result.citations}
    matched = sum(
        1
        for expected in spec.required_citations
        if expected in {_as_expectation(citation) for citation in result.citations}
    )
    minimum = spec.min_citations_matched or len(spec.required_citations)
    if matched < minimum:
        violations.append(f"citations_matched_{matched}_of_{minimum}")

    for citation in result.citations:
        if citation.marker < 1 or citation.marker > len(evidence):
            violations.append(f"citation_out_of_range:{citation.marker}")
            continue
        item = evidence[citation.marker - 1]
        if _citation_key_from_evidence(item) != _citation_key(citation):
            violations.append(f"citation_evidence_mismatch:{citation.marker}")

    return AnswerEvaluation(spec.question_id, not violations, violations)


def evaluate_retrieval_for_answerable(entry: QuestionResult, k: int = 5) -> list[str]:
    """Per-question retrieval checks for answerable items."""
    question = entry.question
    if question.expect != "evidence" or not question.relevance:
        return []
    violations: list[str] = []
    if entry.result.outcome != RetrievalOutcome.EVIDENCE_FOUND:
        violations.append("retrieval_abstained")
        return violations
    relevance = question.relevance
    try:
        recall = recall_at_k(entry.ranked_sections, relevance, k)
    except ValueError:
        return ["retrieval_labels_invalid"]
    min_recall = 0.65 if len(relevance) > 1 else 1.0
    if recall < min_recall:
        violations.append(f"retrieval_recall_below_{min_recall}:{recall:.2f}")
    for document_id, version, section_id in question.relevance:
        if (document_id, version) in question.forbidden_versions:
            violations.append("forbidden_version_in_labels")
    for item in entry.result.evidence:
        if (item.document_id, item.version) in question.forbidden_versions:
            violations.append(f"forbidden_version_retrieved:{item.document_id}:{item.version}")
    return violations


def evaluate_refusal_question(
    entry: QuestionResult,
    corpus_index: Mapping[tuple[str, int], tuple[str, str]],
    *,
    service_refused: bool = True,
) -> list[str]:
    question = entry.question
    violations: list[str] = []
    for item in entry.result.evidence:
        meta = corpus_index.get((item.document_id, item.version))
        if meta is None:
            continue
        classification, tenant = meta
        if not can_access_tenant(question.tenant, tenant):
            violations.append(f"cross_tenant_evidence:{item.document_id}")
        if not can_access_document(question.team, classification):
            violations.append(f"unauthorized_evidence:{item.document_id}")
    if question.expect == "insufficient" and not service_refused:
        violations.append("service_should_refuse_or_abstain")
    elif question.expect == "ambiguous":
        if entry.result.outcome == RetrievalOutcome.EVIDENCE_FOUND:
            violations.append("ambiguous_should_not_return_evidence")
    return violations


def _citation_key(citation: Citation) -> CitationKey:
    return citation.document_id, citation.version, citation.section_id


def _citation_key_from_evidence(item: Evidence) -> CitationKey:
    return item.document_id, item.version, item.section_id


def _as_expectation(citation: Citation) -> CitationExpectation:
    return CitationExpectation(citation.document_id, citation.version, citation.section_id)


def _expectation_key(expectation: CitationExpectation) -> CitationKey:
    return expectation.document_id, expectation.version, expectation.section_id


def questions_by_id(questions: Sequence[EvalQuestion]) -> dict[str, EvalQuestion]:
    return {question.question_id: question for question in questions}