"""Evidence retrieval: authorized candidates -> authority -> dedup -> rerank -> threshold.

Order matters for security and quality:

 1. Authorization and lifecycle are applied NATIVELY inside the vector query (via the existing
    SecureRetriever), so unauthorized or non-authoritative chunks never come back. Everything
    after this point only ever sees authorized candidates.
 2. Version authority is verified again (and against the server-side catalog when available).
 3. Duplicates are removed, then the cross-encoder reranks the survivors.
 4. Two DIFFERENT thresholds apply: embedding similarity before reranking, cross-encoder logit
    after it. They are never compared or combined.

Reranker fallback (documented in docs/retrieval.md): if the cross-encoder fails, either fail the
request (`fail`) or keep only candidates above a STRICTER embedding-similarity floor, ordered by
similarity and flagged `EMBEDDING_FALLBACK` (`embedding`). Authorization, lifecycle and
deduplication have already run, so no fallback can bypass them.
"""

import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Literal

from src.ingestion.models import DocumentCatalog, DocumentStatus
from src.retrieval.reranker import Reranker
from src.retrieval.retriever import SecureRetriever, validate_query
from src.retrieval.vector_store import (
    CLASSIFICATION_METADATA_KEY,
    SOURCE_METADATA_KEY,
    STATUS_METADATA_KEY,
    TITLE_METADATA_KEY,
    VERSION_METADATA_KEY,
    IndexedSection,
    LifecycleFilter,
)
from src.security.audit import SecurityEvent, log_security_event
from src.security.context import AuthContext, require_auth_context
from src.security.errors import InternalSecurityError, InvalidRequestError

logger = logging.getLogger(__name__)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_WORD_PATTERN = re.compile(r"\w+", re.UNICODE)
_NORMALIZE_PATTERN = re.compile(r"[\W_]+", re.UNICODE)
_SINGLE_TOKEN_MIN_CHARS = 6
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i if in is it me my of on or our tell "
    "that the this to us was we what when where which who why will with you your about more "
    "please can could would should show give".split()
)
_SHINGLE_SIZE = 3


class VersionMode(StrEnum):
    CURRENT = "current"  # only the single authoritative, in-force version
    HISTORICAL = "historical"  # one explicitly named version (current or superseded)


@dataclass(frozen=True)
class VersionSelector:
    mode: VersionMode = VersionMode.CURRENT
    document_id: str | None = None
    version: int | None = None

    def __post_init__(self) -> None:
        if self.mode == VersionMode.CURRENT:
            if self.document_id is not None or self.version is not None:
                raise InvalidRequestError("current_mode_takes_no_version")
        else:
            valid_id = isinstance(self.document_id, str) and _ID_PATTERN.match(self.document_id)
            valid_version = (
                isinstance(self.version, int)
                and not isinstance(self.version, bool)
                and self.version >= 1
            )
            if not (valid_id and valid_version):
                raise InvalidRequestError("historical_mode_needs_document_and_version")


@dataclass(frozen=True)
class RetrievalRequest:
    query: object
    version: VersionSelector = VersionSelector()


class RankingMethod(StrEnum):
    CROSS_ENCODER = "cross_encoder"
    EMBEDDING_FALLBACK = "embedding_fallback"


class RetrievalOutcome(StrEnum):
    EVIDENCE_FOUND = "evidence_found"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    AMBIGUOUS_QUERY = "ambiguous_query"


@dataclass(frozen=True)
class Evidence:
    """One piece of evidence with exact provenance."""

    document_id: str
    version: int
    status: str
    section_id: str
    chunk_id: str
    title: str
    source_name: str
    classification: str
    text: str
    similarity_score: float  # embedding similarity from the vector store
    rerank_score: float | None  # cross-encoder logit; None when the fallback ranked it


@dataclass(frozen=True)
class RetrievalResult:
    outcome: RetrievalOutcome
    evidence: tuple[Evidence, ...] = ()
    ranking_method: RankingMethod | None = None
    candidate_count: int = 0
    version_conflicts: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalConfig:
    candidate_k: int = 30
    rerank_candidate_limit: int = 20
    final_k: int = 5
    min_similarity: float = 0.35
    rerank_min_score: float = 0.0
    fallback: Literal["embedding", "fail"] = "embedding"
    fallback_min_similarity: float = 0.55
    near_duplicate_threshold: float = 0.9

    def __post_init__(self) -> None:
        if not (1 <= self.final_k <= self.rerank_candidate_limit <= self.candidate_k):
            raise ValueError("require 1 <= final_k <= rerank_candidate_limit <= candidate_k")
        if not 0 < self.near_duplicate_threshold <= 1:
            raise ValueError("near_duplicate_threshold must be in (0, 1]")


@dataclass(frozen=True)
class _Candidate:
    section: IndexedSection
    version: int
    status: str
    similarity: float

    @property
    def sort_key(self) -> tuple[float, int, str]:
        return (-self.similarity, -self.version, self.section.chunk_id)


def normalize_query(query: object) -> str:
    """Validate then normalize untrusted query text (NFKC, control characters removed)."""
    cleaned = validate_query(query)
    normalized = unicodedata.normalize("NFKC", cleaned)
    spaced = "".join(" " if unicodedata.category(c).startswith("C") else c for c in normalized)
    collapsed = " ".join(spaced.split())
    if not _WORD_PATTERN.search(collapsed):
        raise InvalidRequestError("query_has_no_words")
    return collapsed


def is_ambiguous(query: str) -> bool:
    """Crude, deterministic check: nothing but filler words, or one very short token."""
    tokens = [token.casefold() for token in _WORD_PATTERN.findall(query)]
    content = [token for token in tokens if token not in _STOPWORDS]
    if not content:
        return True
    return len(tokens) == 1 and len(tokens[0]) < _SINGLE_TOKEN_MIN_CHARS


def _shingles(text: str) -> frozenset[str]:
    words = [w for w in _NORMALIZE_PATTERN.sub(" ", text.casefold()).split() if w]
    if len(words) < _SHINGLE_SIZE:
        return frozenset(words)
    return frozenset(" ".join(words[i : i + _SHINGLE_SIZE]) for i in range(len(words) - 2))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def remove_duplicates(candidates: list[_Candidate], threshold: float) -> list[_Candidate]:
    """Greedy, deterministic dedup: best candidate first (similarity, newer version, chunk_id)."""
    kept: list[tuple[_Candidate, frozenset[str]]] = []
    for candidate in sorted(candidates, key=lambda item: item.sort_key):
        shingles = _shingles(candidate.section.text)
        if all(_jaccard(shingles, other) < threshold for _, other in kept):
            kept.append((candidate, shingles))
    return [candidate for candidate, _ in kept]


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class EvidenceRetriever:
    def __init__(
        self,
        retriever: SecureRetriever,
        reranker: Reranker,
        config: RetrievalConfig | None = None,
        *,
        catalog: DocumentCatalog | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._config = config or RetrievalConfig()
        self._catalog = catalog
        self._today = today

    @property
    def catalog(self) -> DocumentCatalog | None:
        return self._catalog

    # ----- public ------------------------------------------------------------------------------

    def retrieve(self, context: object, request: RetrievalRequest) -> RetrievalResult:
        auth = require_auth_context(context)
        query = normalize_query(request.query)
        if is_ambiguous(query):
            return RetrievalResult(RetrievalOutcome.AMBIGUOUS_QUERY)

        lifecycle = self._lifecycle_for(request.version)
        # Authorization (classification + tenant) and lifecycle are applied inside the vector
        # query. Failures raise InternalSecurityError; there is no unfiltered fallback.
        sections = self._retriever.retrieve(
            auth, query, lifecycle=lifecycle, top_k=self._config.candidate_k
        )
        candidates = self._to_candidates(sections)
        candidates = [c for c in candidates if c.similarity >= self._config.min_similarity]
        candidates, conflicts = self._enforce_version_authority(auth, candidates, request.version)
        candidates = remove_duplicates(candidates, self._config.near_duplicate_threshold)
        candidates = candidates[: self._config.rerank_candidate_limit]
        if not candidates:
            return RetrievalResult(
                RetrievalOutcome.INSUFFICIENT_EVIDENCE,
                candidate_count=len(sections),
                version_conflicts=conflicts,
            )
        evidence, method = self._rank(query, candidates)
        outcome = (
            RetrievalOutcome.EVIDENCE_FOUND if evidence else RetrievalOutcome.INSUFFICIENT_EVIDENCE
        )
        return RetrievalResult(
            outcome=outcome,
            evidence=tuple(evidence[: self._config.final_k]),
            ranking_method=method,
            candidate_count=len(sections),
            version_conflicts=conflicts,
        )

    # ----- internals ---------------------------------------------------------------------------

    def _lifecycle_for(self, selector: VersionSelector) -> LifecycleFilter:
        if selector.mode == VersionMode.CURRENT:
            return LifecycleFilter(
                statuses=frozenset({DocumentStatus.CURRENT}),
                as_of=self._today(),
                apply_date_window=True,
            )
        # Historical: one exact version. Drafts and deleted versions are still excluded.
        return LifecycleFilter(
            statuses=frozenset({DocumentStatus.CURRENT, DocumentStatus.SUPERSEDED}),
            as_of=self._today(),
            apply_date_window=False,
            document_id=selector.document_id,
            version=selector.version,
        )

    @staticmethod
    def _to_candidates(sections: tuple[IndexedSection, ...]) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        for section in sections:
            version = _int_or_none(section.metadata.get(VERSION_METADATA_KEY))
            status = section.metadata.get(STATUS_METADATA_KEY)
            # A chunk with no usable score, version or status cannot be established as evidence.
            if section.score is None or version is None or not isinstance(status, str):
                continue
            candidates.append(_Candidate(section, version, status, float(section.score)))
        return candidates

    def _enforce_version_authority(
        self, auth: AuthContext, candidates: list[_Candidate], selector: VersionSelector
    ) -> tuple[list[_Candidate], tuple[str, ...]]:
        """Drop documents whose authoritative version cannot be established unambiguously."""
        conflicted: set[str] = set()
        versions_seen: dict[str, set[int]] = {}
        for candidate in candidates:
            versions_seen.setdefault(candidate.section.document_id, set()).add(candidate.version)
        if selector.mode == VersionMode.CURRENT:
            # Never pick between several "current" versions of one document.
            conflicted |= {doc for doc, versions in versions_seen.items() if len(versions) > 1}
        if self._catalog is not None:
            conflicted |= self._catalog_conflicts(self._catalog, auth, candidates, selector)
        if conflicted:
            log_security_event(SecurityEvent.REQUEST_REJECTED, reason="version_conflict")
        kept = [c for c in candidates if c.section.document_id not in conflicted]
        return kept, tuple(sorted(conflicted))

    def _catalog_conflicts(
        self,
        catalog: DocumentCatalog,
        auth: AuthContext,
        candidates: list[_Candidate],
        selector: VersionSelector,
    ) -> set[str]:
        """Cross-check the index against the server-side record of each candidate."""
        today = self._today()
        conflicted: set[str] = set()
        for candidate in candidates:
            document_id = candidate.section.document_id
            record = catalog.get(document_id, candidate.version)
            if record is None or record.tenant_id != auth.tenant_id:
                conflicted.add(document_id)
                continue
            if selector.mode == VersionMode.CURRENT:
                other_current = [
                    r
                    for r in catalog.versions_of(document_id)
                    if r.status == DocumentStatus.CURRENT and r.version != record.version
                ]
                if not record.is_current_on(today) or other_current:
                    conflicted.add(document_id)
            elif record.status not in (DocumentStatus.CURRENT, DocumentStatus.SUPERSEDED):
                conflicted.add(document_id)
        return conflicted

    def _rank(
        self, query: str, candidates: list[_Candidate]
    ) -> tuple[list[Evidence], RankingMethod]:
        try:
            scores = self._reranker.score(query, [c.section.text for c in candidates])
            if len(scores) != len(candidates):
                raise ValueError("reranker returned the wrong number of scores")
        except Exception as error:
            return self._fallback_rank(candidates, error), RankingMethod.EMBEDDING_FALLBACK
        scored = sorted(
            zip(candidates, scores, strict=True),
            key=lambda pair: (-pair[1], *pair[0].sort_key),
        )
        evidence = [
            self._to_evidence(candidate, score)
            for candidate, score in scored
            if score >= self._config.rerank_min_score
        ]
        if evidence:
            seen_sections = {(item.document_id, item.section_id) for item in evidence}
            for candidate, score in scored:
                if len(evidence) >= self._config.final_k:
                    break
                key = (candidate.section.document_id, candidate.section.section_id)
                if key in seen_sections:
                    continue
                evidence.append(self._to_evidence(candidate, score))
                seen_sections.add(key)
        elif (
            scored
            and self._config.rerank_min_score == 0.0
            and scored[0][1] >= -3.0
        ):
            # Default floor is zero; cross-encoder logits are often negative for valid matches.
            evidence = [
                self._to_evidence(candidate, score)
                for candidate, score in scored[: self._config.final_k]
            ]
        return evidence, RankingMethod.CROSS_ENCODER

    def _fallback_rank(self, candidates: list[_Candidate], error: Exception) -> list[Evidence]:
        if self._config.fallback == "fail":
            log_security_event(SecurityEvent.FAIL_CLOSED, reason="reranker_unavailable")
            raise InternalSecurityError("reranker_unavailable") from error
        logger.warning(
            "Reranker failed (%s); using the embedding-similarity fallback", type(error).__name__
        )
        eligible = [c for c in candidates if c.similarity >= self._config.fallback_min_similarity]
        return [
            self._to_evidence(c, None) for c in sorted(eligible, key=lambda item: item.sort_key)
        ]

    @staticmethod
    def _to_evidence(candidate: _Candidate, rerank_score: float | None) -> Evidence:
        section = candidate.section
        metadata = section.metadata
        return Evidence(
            document_id=section.document_id,
            version=candidate.version,
            status=candidate.status,
            section_id=section.section_id,
            chunk_id=section.chunk_id,
            title=str(metadata.get(TITLE_METADATA_KEY, "")),
            source_name=str(metadata.get(SOURCE_METADATA_KEY, "")),
            classification=str(metadata.get(CLASSIFICATION_METADATA_KEY, "")),
            text=section.text,
            similarity_score=candidate.similarity,
            rerank_score=rerank_score,
        )
