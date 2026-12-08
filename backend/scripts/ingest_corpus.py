"""Ingest documents into the configured Qdrant collection.

Default source is the synthetic evaluation corpus (`evaluation/corpus.json`), which is safe to
use for demonstrations. Downloads embedding model weights on first run.

Usage (from the project root, Qdrant reachable at QDRANT_URL):
    python -m scripts.ingest_corpus
    python -m scripts.ingest_corpus --path evaluation/corpus.json
    docker compose run --rm api python -m scripts.ingest_corpus
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from src.config import PROJECT_ROOT, load_settings
from src.ingestion.models import DocumentCatalog
from src.retrieval.evaluation import ingest_corpus, load_corpus
from src.retrieval.factory import (
    build_embedder,
    build_qdrant_client,
    build_vector_store,
    chunking_config,
)

DEFAULT_CORPUS = PROJECT_ROOT / "evaluation" / "corpus.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a JSON corpus into Qdrant.")
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_CORPUS,
        help=f"corpus JSON file (default: {DEFAULT_CORPUS.relative_to(PROJECT_ROOT)})",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    if not args.path.is_file():
        print(f"Corpus not found: {args.path}", file=sys.stderr)
        return 1

    os.environ.setdefault("APP_ENV", "development")
    settings = load_settings()
    settings = settings.model_copy(
        update={"qdrant_collection": settings.evaluation_qdrant_collection}
    )
    embedder = build_embedder(settings)
    client = build_qdrant_client(settings)
    store = build_vector_store(settings, client, embedder)
    store.ensure_collection()

    documents = load_corpus(args.path)
    catalog = DocumentCatalog()
    ingest_corpus(documents, catalog, store, chunking_config(settings))

    point_count = store.count() if hasattr(store, "count") else "?"
    logging.info(
        "Ingested %s document(s) from %s into collection %s (vector points: %s).",
        len(documents),
        args.path,
        settings.qdrant_collection,
        point_count,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())