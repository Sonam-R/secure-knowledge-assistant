"""Run the retrieval evaluation against the real models and a real Qdrant.

Usage (from the project root, with Qdrant running via `docker compose up -d qdrant`):
    python -m scripts.run_retrieval_eval                 # evaluate with the configured thresholds
    python -m scripts.run_retrieval_eval --tune          # pick thresholds on the 'tune' split only
    python -m scripts.run_retrieval_eval --embedded      # embedded Qdrant (no Docker)

The corpus and questions are synthetic (evaluation/). Results are written to a JSON file and
printed; nothing is hard-coded or estimated.
"""

import argparse
import itertools
import json
import logging
import os
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path

from qdrant_client import QdrantClient

from src.config import PROJECT_ROOT, Settings
from src.ingestion.models import DocumentCatalog
from src.retrieval.evaluation import (
    CallerContexts,
    Metrics,
    QuestionResult,
    build_corpus_index,
    compute_metrics,
    evaluation_as_of,
    ingest_corpus,
    load_corpus,
    load_questions,
    run_questions,
)
from src.retrieval.factory import (
    build_embedder,
    build_qdrant_client,
    build_reranker,
    chunking_config,
    retrieval_config,
)
from src.retrieval.pipeline import EvidenceRetriever, RetrievalConfig
from src.retrieval.qdrant_store import QdrantVectorStore
from src.retrieval.reranker import Reranker
from src.retrieval.retriever import SecureRetriever

EVAL_DIR = PROJECT_ROOT / "evaluation"
K = 5
TUNE_SIMILARITY = (0.3, 0.4, 0.5, 0.55, 0.6, 0.65)
TUNE_RERANK = (-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0)


class MemoizingReranker:
    """Caches cross-encoder scores so threshold sweeps don't re-run inference."""

    def __init__(self, inner: Reranker) -> None:
        self._inner = inner
        self._cache: dict[tuple[str, str], float] = {}
        self.model_id = inner.model_id

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        missing = [p for p in passages if (query, p) not in self._cache]
        if missing:
            for passage, value in zip(missing, self._inner.score(query, missing), strict=True):
                self._cache[(query, passage)] = value
        return [self._cache[(query, p)] for p in passages]


class UnavailableReranker:
    """Always fails, so the pipeline's embedding-only fallback produces the baseline ranking."""

    model_id = "none"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        raise RuntimeError("baseline: reranker disabled")


def split_of(results: Sequence[QuestionResult], name: str | None) -> list[QuestionResult]:
    return [r for r in results if name is None or r.question.split == name]


def objective(metrics: Metrics) -> float:
    """Tuning objective: balance finding evidence with abstaining when there is none."""
    return (metrics.recall_at_k + metrics.abstention_accuracy) / 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument("--embedded", action="store_true", help="use embedded Qdrant, not Docker")
    parser.add_argument("--tune", action="store_true", help="sweep thresholds on the tune split")
    parser.add_argument("--output", type=Path, default=EVAL_DIR / "results.json")
    args = parser.parse_args(argv)

    os.environ.setdefault("APP_ENV", "development")
    logging.disable(logging.WARNING)
    settings = Settings()  # type: ignore[call-arg]  # app_env comes from the environment
    embedder = build_embedder(settings)
    reranker = MemoizingReranker(build_reranker(settings))
    client = QdrantClient(":memory:") if args.embedded else build_qdrant_client(settings)
    collection = f"eval_{uuid.uuid4().hex[:10]}"
    settings = settings.model_copy(update={"qdrant_collection": collection})
    store = QdrantVectorStore(
        client,
        collection,
        embedder,
        distance=settings.qdrant_distance,
        timeout_seconds=settings.qdrant_timeout_seconds,
    )
    store.ensure_collection()
    try:
        documents = load_corpus(EVAL_DIR / "corpus.json")
        questions = load_questions(EVAL_DIR / "questions.json")
        catalog = DocumentCatalog()
        ingest_corpus(documents, catalog, store, chunking_config(settings))
        index = build_corpus_index(documents)
        contexts = CallerContexts({(q.team, q.tenant) for q in questions})

        def run(config: RetrievalConfig, rerank: Reranker) -> list[QuestionResult]:
            pipeline = EvidenceRetriever(
                SecureRetriever(store), rerank, config, catalog=catalog, today=evaluation_as_of
            )
            return run_questions(pipeline, contexts, questions)

        config = retrieval_config(settings)
        if args.tune:
            config = tune(config, run, reranker, index)

        baseline_config = replace(
            config, fallback="embedding", fallback_min_similarity=config.min_similarity
        )
        variants = {
            "embedding_only_baseline": run(baseline_config, UnavailableReranker()),
            "embedding_plus_cross_encoder": run(config, reranker),
        }
        report: dict[str, object] = {
            "dataset": {
                "documents": len(documents),
                "questions": len(questions),
                "synthetic": True,
            },
            "models": {
                "embedding": settings.embedding_model_id,
                "reranker": settings.reranker_model_id,
            },
            "qdrant": "embedded" if args.embedded else settings.qdrant_url,
            "chunks_indexed": store.count(),
            "config": asdict(config),
            "k": K,
            "results": {},
        }
        for name, results in variants.items():
            per_split = {
                label: asdict(compute_metrics(split_of(results, split), index, K))
                for label, split in (("all", None), ("tune", "tune"), ("test", "test"))
            }
            report["results"][name] = per_split  # type: ignore[index]
        failures = [
            r.question.question_id
            for r in variants["embedding_plus_cross_encoder"]
            if (r.question.expect == "evidence") != bool(r.result.evidence)
        ]
        report["per_question_mismatches"] = failures
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print_report(report)
        return 0
    finally:
        store.delete_collection()


def tune(
    base: RetrievalConfig,
    run: Callable[[RetrievalConfig, Reranker], list[QuestionResult]],
    reranker: Reranker,
    index: dict[tuple[str, int], tuple[str, str]],
) -> RetrievalConfig:
    best: tuple[float, float, RetrievalConfig] | None = None
    print("tuning on the 'tune' split only")
    print(
        f"{'min_sim':>8} {'rerank_min':>10} {'recall':>7} "
        f"{'abstain':>8} {'unauth':>7} {'objective':>9}"
    )
    for min_similarity, rerank_min in itertools.product(TUNE_SIMILARITY, TUNE_RERANK):
        candidate = replace(base, min_similarity=min_similarity, rerank_min_score=rerank_min)
        results = run(candidate, reranker)
        metrics = compute_metrics(split_of(results, "tune"), index, K)
        score = objective(metrics)
        print(
            f"{min_similarity:8.2f} {rerank_min:10.1f} {metrics.recall_at_k:7.3f} "
            f"{metrics.abstention_accuracy:8.3f} {metrics.unauthorized_items:7d} {score:9.3f}"
        )
        if metrics.unauthorized_items == 0:
            # Tie-break toward stricter thresholds (higher similarity, then higher rerank floor).
            ranking = (score, min_similarity + rerank_min / 100)
            if best is None or ranking > (best[0], best[1]):
                best = (score, min_similarity + rerank_min / 100, candidate)
    assert best is not None
    print(
        f"chosen: min_similarity={best[2].min_similarity} "
        f"rerank_min_score={best[2].rerank_min_score}"
    )
    return best[2]


def print_report(report: dict[str, object]) -> None:
    print(f"\ndataset: {report['dataset']}  chunks indexed: {report['chunks_indexed']}")
    print(f"config: {report['config']}")
    columns = (
        "recall_at_k",
        "precision_at_k",
        "precision_of_returned",
        "mrr",
        "ndcg_at_k",
        "exact_subsection_accuracy",
        "version_correctness",
        "unauthorized_retrieval_rate",
        "abstention_accuracy",
        "false_abstention_rate",
    )
    results: dict[str, dict[str, dict[str, float]]] = report["results"]  # type: ignore[assignment]
    for name, per_split in results.items():
        for label, metrics in per_split.items():
            line = "  ".join(f"{c}={metrics[c]:.3f}" for c in columns)
            print(f"[{name} | {label} | n={metrics['questions']}] {line}")
    print(f"mismatches (answerable/abstain wrong): {report['per_question_mismatches']}")


if __name__ == "__main__":
    sys.exit(main())
