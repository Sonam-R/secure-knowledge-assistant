"""Chunking experiment: fine-grained chunks vs default on the answerable set."""

from __future__ import annotations

from src.config import PROJECT_ROOT
from src.ingestion.chunking import ChunkingConfig
from src.ingestion.models import DocumentCatalog
from src.retrieval.evaluation import (
    build_corpus_index,
    compute_metrics,
    ingest_corpus,
    load_corpus,
    load_questions,
    run_questions,
)
from tests.conftest import RetrievalWorld

EVAL_DIR = PROJECT_ROOT / "evaluation"


def _answerable_metrics(world: RetrievalWorld, chunking: ChunkingConfig):
    documents = load_corpus(EVAL_DIR / "corpus.json")
    catalog = DocumentCatalog()
    ingest_corpus(documents, world.catalog, world.store, chunking)
    questions = [q for q in load_questions(EVAL_DIR / "questions.json") if q.expect == "evidence"]
    results = run_questions(world.pipeline(), world.contexts, questions)
    return compute_metrics(results, build_corpus_index(documents), 5)


def test_fine_grained_chunking_maintains_answerable_recall_floor(fresh_world: RetrievalWorld):
    metrics = _answerable_metrics(fresh_world, ChunkingConfig(max_words=60, overlap_words=10))
    assert metrics.unauthorized_items == 0
    assert metrics.recall_at_k >= 0.65