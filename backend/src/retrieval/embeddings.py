"""Embedding provider: one model and one preprocessing path for documents AND queries."""

import unicodedata
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from src.retrieval.onnx_models import ModelInferenceError, OnnxEncoder

DEFAULT_BATCH_SIZE = 16


class EmbeddingError(RuntimeError):
    """Embedding failed: empty input, inference failure, or an invalid vector."""


class Embedder(Protocol):
    model_id: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def preprocess_text(text: str, prefix: str = "") -> str:
    """The single preprocessing function used for chunks and queries alike.

    NFKC-normalizes (so visually identical multilingual text embeds identically), removes
    control characters, and collapses whitespace.
    """
    normalized = unicodedata.normalize("NFKC", text)
    cleaned = "".join(" " if unicodedata.category(c).startswith("C") else c for c in normalized)
    collapsed = " ".join(cleaned.split())
    if not collapsed:
        raise EmbeddingError("cannot embed empty text")
    return f"{prefix}{collapsed}"


class OnnxEmbedder:
    """BGE-style embedder: CLS pooling then L2 normalization (what bge-small-en-v1.5 expects)."""

    def __init__(
        self,
        encoder: OnnxEncoder,
        *,
        dimension: int,
        text_prefix: str = "",
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._encoder = encoder
        self._text_prefix = text_prefix
        self._batch_size = batch_size
        self.model_id = encoder.spec.model_id
        self.dimension = dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            raise EmbeddingError("no texts to embed")
        prepared = [preprocess_text(text, self._text_prefix) for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(prepared), self._batch_size):
            vectors.extend(self._embed_batch(prepared[start : start + self._batch_size]))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            outputs = self._encoder.run(batch)
        except ModelInferenceError as error:
            raise EmbeddingError("embedding inference failed") from error
        hidden = outputs.get("last_hidden_state")
        if hidden is None or hidden.ndim != 3 or hidden.shape[0] != len(batch):
            raise EmbeddingError("unexpected embedding model output")
        pooled = hidden[:, 0, :]
        if pooled.shape[1] != self.dimension:
            raise EmbeddingError("embedding dimension does not match configuration")
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.all(np.isfinite(pooled)) or np.any(norms < 1e-9):
            raise EmbeddingError("model produced an invalid embedding")
        return [[float(x) for x in row] for row in (pooled / norms)]
