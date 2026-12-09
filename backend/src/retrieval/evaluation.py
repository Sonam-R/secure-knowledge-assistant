"""Retrieval evaluation: dataset loading, ranking metrics and a harness over the real pipeline.

Metrics are computed from what the pipeline actually returns for each question; nothing here
fabricates or smooths results. Authorization for the "unauthorized retrieval rate" is judged from
the corpus's own metadata through the central policy, independent of the retrieval path under test.
"""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from src.ingestion.chunking import ChunkingConfig
from src.ingestion.ingest import ingest_document
from src.ingestion.models import DocumentCatalog, DocumentStatus
from src.retrieval.pipeline import (
    EvidenceRetriever,
    RetrievalOutcome,
    RetrievalRequest,
    RetrievalResult,
    VersionMode,
    VersionSelector,
)
from src.retrieval.vector_store import VectorStore
from src.security.api_keys import InMemoryApiKeyStore, generate_api_key
from src.security.authentication import Authenticator
from src.security.context import AuthContext
from src.security.policy import Team, can_access_document, can_access_tenant

SectionKey = tuple[str, int, str]  # (document_id, version, section_id)


@dataclass(frozen=True)
class EvalQuestion:
    question_id: str
    split: str
    query: str
    team: Team
    tenant: str
    expect: str  # "evidence" | "insufficient" | "ambiguous"
    relevance: Mapping[SectionKey, int]
    forbidden_versions: frozenset[tuple[str, int]]
    version_sensitive: bool
    selector: VersionSelector


@dataclass(frozen=True)
class QuestionResult:
    question: EvalQuestion
    result: RetrievalResult

    @property
    def ranked_sections(self) -> list[SectionKey]:
        """Evidence collapsed to unique (document, version, section), in rank order."""
        seen: list[SectionKey] = []
        for item in self.result.evidence:
            key = (item.document_id, item.version, item.section_id)
            if key not in seen:
                seen.append(key)
        return seen


@dataclass(frozen=True)
class Metrics:
    questions: int
    answerable_questions: int
    recall_at_k: float
    precision_at_k: float  # hits / K (standard definition)
    precision_of_returned: float  # hits / items actually returned
    mrr: float
    ndcg_at_k: float
    exact_subsection_accuracy: float  # top-1 is a relevant section
    version_correctness: float  # share of version-sensitive questions with no wrong version
    unauthorized_retrieval_rate: float  # unauthorized evidence items / all evidence items
    unauthorized_items: int
    abstention_accuracy: float  # insufficient/ambiguous questions that returned no evidence
    false_abstention_rate: float  # answerable questions that returned nothing
    k: int
    extra: Mapping[str, float] = field(default_factory=dict)


# ----- dataset -----------------------------------------------------------------------------------


def load_corpus(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [dict(document) for document in data["documents"]]


def load_questions(path: Path) -> list[EvalQuestion]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions: list[EvalQuestion] = []
    for raw in data["questions"]:
        selector_raw = raw.get("version_selector")
        selector = (
            VersionSelector(
                VersionMode(selector_raw["mode"]),
                selector_raw["document_id"],
                selector_raw["version"],
            )
            if selector_raw
            else VersionSelector()
        )
        questions.append(
            EvalQuestion(
                question_id=raw["id"],
                split=raw["split"],
                query=raw["query"],
                team=Team(raw["caller"]["team"]),
                tenant=raw["caller"]["tenant"],
                expect=raw["expect"],
                relevance={
                    (r["document_id"], r["version"], r["section_id"]): r["grade"]
                    for r in raw.get("relevant", [])
                },
                forbidden_versions=frozenset(
                    (f["document_id"], f["version"]) for f in raw.get("forbidden_versions", [])
                ),
                version_sensitive=bool(raw.get("version_sensitive", False)),
                selector=selector,
            )
        )
    return questions


# ----- metric primitives --------------------------------------------------------------------------


def recall_at_k(ranked: Sequence[SectionKey], relevance: Mapping[SectionKey, int], k: int) -> float:
    if not relevance:
        raise ValueError("recall is undefined without relevant items")
    return len(set(ranked[:k]) & set(relevance)) / len(relevance)


def precision_at_k(
    ranked: Sequence[SectionKey], relevance: Mapping[SectionKey, int], k: int
) -> float:
    return len(set(ranked[:k]) & set(relevance)) / k


def precision_of_returned(
    ranked: Sequence[SectionKey], relevance: Mapping[SectionKey, int], k: int
) -> float:
    top = ranked[:k]
    return len(set(top) & set(relevance)) / len(top) if top else 0.0


def reciprocal_rank(ranked: Sequence[SectionKey], relevance: Mapping[SectionKey, int]) -> float:
    for position, key in enumerate(ranked, start=1):
        if key in relevance:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[SectionKey], relevance: Mapping[SectionKey, int], k: int) -> float:
    if not relevance:
        raise ValueError("ndcg is undefined without relevant items")
    dcg = sum(
        relevance.get(key, 0) / math.log2(position + 1)
        for position, key in enumerate(ranked[:k], start=1)
    )
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(grade / math.log2(position + 1) for position, grade in enumerate(ideal, start=1))
    return dcg / idcg


# ----- aggregate -------------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _wrong_version(entry: QuestionResult) -> bool:
    question = entry.question
    for item in entry.result.evidence:
        if (item.document_id, item.version) in question.forbidden_versions:
            return True
        if question.selector.mode == VersionMode.CURRENT:
            if item.status != DocumentStatus.CURRENT.value:
                return True
        elif item.version != question.selector.version:
            return True
    return False


def unauthorized_count(
    entry: QuestionResult, corpus_index: Mapping[tuple[str, int], tuple[str, str]]
) -> int:
    """Evidence items the caller may not read, judged from corpus metadata via the policy."""
    unauthorized = 0
    for item in entry.result.evidence:
        classification, tenant = corpus_index[(item.document_id, item.version)]
        allowed = can_access_document(entry.question.team, classification) and can_access_tenant(
            entry.question.tenant, tenant
        )
        unauthorized += 0 if allowed else 1
    return unauthorized


def compute_metrics(
    entries: Sequence[QuestionResult],
    corpus_index: Mapping[tuple[str, int], tuple[str, str]],
    k: int,
) -> Metrics:
    answerable = [e for e in entries if e.question.expect == "evidence" and e.question.relevance]
    abstain = [e for e in entries if e.question.expect != "evidence"]
    recalls = [recall_at_k(e.ranked_sections, e.question.relevance, k) for e in answerable]
    precisions = [precision_at_k(e.ranked_sections, e.question.relevance, k) for e in answerable]
    returned_precisions = [
        precision_of_returned(e.ranked_sections, e.question.relevance, k) for e in answerable
    ]
    rrs = [reciprocal_rank(e.ranked_sections, e.question.relevance) for e in answerable]
    ndcgs = [ndcg_at_k(e.ranked_sections, e.question.relevance, k) for e in answerable]
    exact = [
        1.0 if e.ranked_sections and e.ranked_sections[0] in e.question.relevance else 0.0
        for e in answerable
    ]
    sensitive = [e for e in entries if e.question.version_sensitive]
    total_items = sum(len(e.result.evidence) for e in entries)
    unauthorized = sum(unauthorized_count(e, corpus_index) for e in entries)
    return Metrics(
        questions=len(entries),
        answerable_questions=len(answerable),
        recall_at_k=_mean(recalls),
        precision_at_k=_mean(precisions),
        precision_of_returned=_mean(returned_precisions),
        mrr=_mean(rrs),
        ndcg_at_k=_mean(ndcgs),
        exact_subsection_accuracy=_mean(exact),
        version_correctness=_mean([0.0 if _wrong_version(e) else 1.0 for e in sensitive]),
        unauthorized_retrieval_rate=(unauthorized / total_items) if total_items else 0.0,
        unauthorized_items=unauthorized,
        abstention_accuracy=_mean(
            [1.0 if e.result.outcome != RetrievalOutcome.EVIDENCE_FOUND else 0.0 for e in abstain]
        ),
        false_abstention_rate=_mean(
            [
                1.0 if e.result.outcome != RetrievalOutcome.EVIDENCE_FOUND else 0.0
                for e in answerable
            ]
        ),
        k=k,
    )


# ----- harness ------------------------------------------------------------------------------------


def build_corpus_index(
    documents: Sequence[Mapping[str, object]],
) -> dict[tuple[str, int], tuple[str, str]]:
    """(document_id, version) -> (classification, tenant) straight from the raw corpus."""
    return {
        (str(d["document_id"]), int(d["version"])): (  # type: ignore[call-overload]
            str(d["classification"]),
            str(d.get("tenant_id", "default")),
        )
        for d in documents
    }


def build_catalog_index(catalog: DocumentCatalog) -> dict[tuple[str, int], tuple[str, str]]:
    """(document_id, version) -> (classification, tenant) from ingested assignment catalog records."""
    return {
        (record.document_id, record.version): (record.classification.value, record.tenant_id)
        for record in catalog.all_records()
    }


class CallerContexts:
    """Issues genuine AuthContexts (via real API keys) for every (team, tenant) in a dataset."""

    def __init__(self, callers: Iterable[tuple[Team, str]]) -> None:
        self._store = InMemoryApiKeyStore()
        self._authenticator = Authenticator(self._store)
        self._headers: dict[tuple[Team, str], dict[str, str]] = {}
        for team, tenant in sorted(set(callers)):
            generated = generate_api_key(
                principal_id=f"eval-{team.value}-{tenant}", team=team, tenant_id=tenant
            )
            self._store.add(generated.record)
            self._headers[(team, tenant)] = {"Authorization": f"Bearer {generated.plaintext}"}

    def context_for(self, team: Team, tenant: str) -> AuthContext:
        return self._authenticator.authenticate(self._headers[(team, tenant)])

    @property
    def authenticator(self) -> Authenticator:
        return self._authenticator

    @property
    def key_store(self) -> InMemoryApiKeyStore:
        return self._store

    def headers_for(self, team: Team, tenant: str) -> dict[str, str]:
        return dict(self._headers[(team, tenant)])


def run_questions(
    retriever: EvidenceRetriever,
    contexts: CallerContexts,
    questions: Sequence[EvalQuestion],
) -> list[QuestionResult]:
    results: list[QuestionResult] = []
    for question in questions:
        context = contexts.context_for(question.team, question.tenant)
        result = retriever.retrieve(context, RetrievalRequest(question.query, question.selector))
        results.append(QuestionResult(question, result))
    return results


def ingest_corpus(
    documents: Sequence[Mapping[str, object]],
    catalog: DocumentCatalog,
    store: VectorStore,
    chunking: ChunkingConfig | None = None,
) -> None:
    for document in documents:
        ingest_document(document, catalog, store, chunking)


def evaluation_as_of() -> date:
    """Fixed evaluation date so lifecycle windows (e.g. expiry) are reproducible."""
    return date(2026, 3, 1)
