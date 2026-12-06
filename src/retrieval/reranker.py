"""Cross-encoder reranking.

Scores are raw cross-encoder logits for a (query, passage) pair. They are NOT embedding
similarities and are never compared or mixed with them; the two live in separate fields.
"""

from collections.abc import Sequence
from typing import Protocol

from src.retrieval.embeddings import preprocess_text
from src.retrieval.onnx_models import ModelInferenceError, OnnxEncoder

DEFAULT_BATCH_SIZE = 16


class RerankerError(RuntimeError):
    """Reranking failed or returned unusable scores."""


class Reranker(Protocol):
    model_id: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one relevance logit per passage, in input order."""
        ...


class OnnxCrossEncoder:
    def __init__(self, encoder: OnnxEncoder, *, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        self._encoder = encoder
        self._batch_size = batch_size
        self.model_id = encoder.spec.model_id

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        try:
            clean_query = preprocess_text(query)
            pairs = [(clean_query, preprocess_text(passage)) for passage in passages]
        except RuntimeError as error:
            raise RerankerError("cannot rerank empty text") from error
        scores: list[float] = []
        for start in range(0, len(pairs), self._batch_size):
            scores.extend(self._score_batch(pairs[start : start + self._batch_size]))
        return scores

    def _score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        try:
            outputs = self._encoder.run(pairs)
        except ModelInferenceError as error:
            raise RerankerError("reranker inference failed") from error
        logits = outputs.get("logits")
        if logits is None or logits.shape[0] != len(pairs) or logits.size != len(pairs):
            raise RerankerError("unexpected reranker output")
        values = [float(x) for x in logits.reshape(-1)]
        if any(value != value or value in (float("inf"), float("-inf")) for value in values):
            raise RerankerError("reranker produced an invalid score")
        return values
