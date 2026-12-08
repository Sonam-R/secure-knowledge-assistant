"""Embedder, reranker, model loading, Qdrant store, chunking and configuration."""

import math
import uuid
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from src.config import Settings
from src.ingestion.chunking import ChunkingConfig, chunk_text
from src.ingestion.models import DocumentStatus
from src.retrieval.embeddings import EmbeddingError, OnnxEmbedder, preprocess_text
from src.retrieval.onnx_models import (
    ModelInferenceError,
    ModelLoadError,
    ModelSpec,
    OnnxEncoder,
)
from src.retrieval.qdrant_store import (
    QdrantVectorStore,
    VectorStoreError,
    build_qdrant_filter,
    point_id_for,
)
from src.retrieval.reranker import OnnxCrossEncoder, RerankerError
from src.retrieval.vector_store import (
    IndexedSection,
    LifecycleFilter,
    RetrievalFilter,
)
from src.security.policy import DocumentClassification as C
from tests.conftest import EVAL_AS_OF

# ----- embeddings ----------------------------------------------------------------------------


def test_embeddings_are_real_normalized_and_have_the_configured_dimension(embedder: OnnxEmbedder):
    vectors = embedder.embed_documents(["annual leave policy", "quarterly revenue forecast"])

    assert embedder.model_id == "BAAI/bge-small-en-v1.5"
    assert [len(v) for v in vectors] == [384, 384]
    assert all(math.isclose(np.linalg.norm(v), 1.0, abs_tol=1e-4) for v in vectors)
    assert vectors[0] != vectors[1]


def test_semantically_related_text_is_closer_than_unrelated_text(embedder: OnnxEmbedder):
    query = embedder.embed_query("how many vacation days do staff get")
    related, unrelated = embedder.embed_documents(
        ["Employees receive 25 days of annual leave.", "The server room is cooled to 18 degrees."]
    )

    assert float(np.dot(query, related)) > float(np.dot(query, unrelated)) + 0.1


def test_documents_and_queries_use_the_same_model_and_preprocessing(embedder: OnnxEmbedder):
    text = "  Annual   leave\tpolicy\n"

    assert embedder.embed_query(text) == pytest.approx(embedder.embed_documents([text])[0])
    assert embedder.embed_query(text) == pytest.approx(embedder.embed_query("Annual leave policy"))


def test_unicode_variants_embed_identically_and_multilingual_text_works(embedder: OnnxEmbedder):
    fullwidth = "ＡＮＮＵＡＬ　ＬＥＡＶＥ"  # NFKC-normalizes to "ANNUAL LEAVE"
    assert embedder.embed_query(fullwidth) == pytest.approx(embedder.embed_query("ANNUAL LEAVE"))
    for text in ("Combien de jours de congé annuel ?", "年次有給休暇は何日ですか", "!!! ??? @#$%"):
        vector = embedder.embed_query(text)
        assert len(vector) == 384 and all(math.isfinite(x) for x in vector)


@pytest.mark.parametrize("bad", ["", "   ", "\n\t", "\x00\x01"])
def test_empty_input_is_rejected(embedder: OnnxEmbedder, bad: str):
    with pytest.raises(EmbeddingError):
        embedder.embed_query(bad)
    with pytest.raises(EmbeddingError):
        embedder.embed_documents([])


def test_preprocessing_applies_an_optional_prefix_to_both_sides():
    assert preprocess_text("a  b", prefix="query: ") == "query: a b"


class _FakeEncoder:
    """Failure injector standing in for the ONNX session (inference faults only)."""

    def __init__(self, outputs: dict[str, np.ndarray] | Exception) -> None:
        self.spec = ModelSpec("fake/model", "0" * 40, 512)
        self._outputs = outputs

    def run(self, batch: list[str]) -> dict[str, np.ndarray]:
        if isinstance(self._outputs, Exception):
            raise self._outputs
        return self._outputs


def _embedder_with(outputs: dict[str, np.ndarray] | Exception, dimension: int = 4) -> OnnxEmbedder:
    return OnnxEmbedder(_FakeEncoder(outputs), dimension=dimension)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "outputs",
    [
        ModelInferenceError("boom"),
        {},  # missing output
        {"last_hidden_state": np.zeros((1, 2, 4), dtype=np.float32)},  # zero vector
        {"last_hidden_state": np.full((1, 2, 4), np.nan, dtype=np.float32)},
        {"last_hidden_state": np.ones((1, 2, 5), dtype=np.float32)},  # wrong dimension
        {"last_hidden_state": np.ones((2, 2, 4), dtype=np.float32)},  # wrong batch size
    ],
)
def test_inference_failures_and_invalid_embeddings_raise_embedding_error(outputs):
    with pytest.raises(EmbeddingError):
        _embedder_with(outputs).embed_query("hello")


# ----- model loading --------------------------------------------------------------------------


def test_missing_model_files_without_download_raise_model_load_error(tmp_path: Path):
    with pytest.raises(ModelLoadError):
        OnnxEncoder(ModelSpec("x/y", "a" * 40, 512), tmp_path, allow_download=False)


def test_corrupt_model_files_raise_model_load_error(tmp_path: Path):
    spec = ModelSpec("x/y", "a" * 40, 512)
    from src.retrieval.onnx_models import model_directory

    directory = model_directory(spec, tmp_path)
    (directory / "onnx").mkdir(parents=True)
    (directory / "onnx" / "model.onnx").write_bytes(b"not an onnx model")
    (directory / "tokenizer.json").write_text("{}")

    with pytest.raises(ModelLoadError):
        OnnxEncoder(spec, tmp_path, allow_download=False)


# ----- reranker ---------------------------------------------------------------------------------


def test_cross_encoder_scores_relevant_passages_above_irrelevant_ones(
    cross_encoder: OnnxCrossEncoder,
):
    scores = cross_encoder.score(
        "What is the minimum password length?",
        [
            "Passwords must be at least 14 characters long.",
            "The office cafeteria opens at 8am on weekdays.",
        ],
    )

    assert cross_encoder.model_id == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert len(scores) == 2 and scores[0] > scores[1] + 3  # raw logits, not similarities
    assert cross_encoder.score("anything", []) == []


@pytest.mark.parametrize(
    "outputs", [ModelInferenceError("boom"), {}, {"logits": np.array([[np.nan]], dtype=np.float32)}]
)
def test_reranker_failures_raise_reranker_error(outputs):
    reranker = OnnxCrossEncoder(_FakeEncoder(outputs))  # type: ignore[arg-type]

    with pytest.raises(RerankerError):
        reranker.score("query", ["passage"])


def test_reranker_rejects_empty_text(cross_encoder: OnnxCrossEncoder):
    with pytest.raises(RerankerError):
        cross_encoder.score("query", ["   "])


# ----- chunking ---------------------------------------------------------------------------------


def test_short_text_is_one_chunk_and_empty_text_is_none():
    config = ChunkingConfig(max_words=10, overlap_words=2)

    assert chunk_text("a b c", config) == ["a b c"]
    assert chunk_text("   ", config) == []


def test_long_text_is_split_with_overlap_and_no_lost_words():
    words = [f"w{i}" for i in range(50)]
    chunks = chunk_text(" ".join(words), ChunkingConfig(max_words=20, overlap_words=5))

    assert all(len(chunk.split()) <= 20 for chunk in chunks)
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]
    assert {w for chunk in chunks for w in chunk.split()} == set(words)


@pytest.mark.parametrize("max_words, overlap", [(0, 0), (5, 5), (5, -1)])
def test_invalid_chunking_config_is_rejected(max_words: int, overlap: int):
    with pytest.raises(ValueError):
        ChunkingConfig(max_words, overlap)


# ----- Qdrant filter translation ----------------------------------------------------------------


def test_filter_translation_includes_every_authorization_and_lifecycle_condition():
    lifecycle = LifecycleFilter(frozenset({DocumentStatus.CURRENT}), EVAL_AS_OF)
    qdrant_filter = build_qdrant_filter(
        RetrievalFilter(frozenset({C.HR, C.GENERAL}), tenant_id="acme", lifecycle=lifecycle)
    )

    rendered = qdrant_filter.model_dump_json()
    for expected in (
        "classification",
        "tenant_id",
        "status",
        "effective_ord",
        "expires_ord",
        "version",
    ):
        assert expected in rendered
    assert qdrant_filter.must and not qdrant_filter.should and not qdrant_filter.must_not


def test_filter_translation_rejects_empty_scope_and_wrong_types():
    with pytest.raises(ValueError):
        build_qdrant_filter(RetrievalFilter(frozenset()))
    with pytest.raises(TypeError):
        build_qdrant_filter(None)  # type: ignore[arg-type]


# ----- Qdrant store behaviour (embedded and Docker server) ---------------------------------------


def _section(
    chunk: str, text: str, classification: str = "general", tenant: str = "acme", **extra: object
):
    document_id, section_id = chunk.split(":")[0], chunk.split(":")[2]
    metadata: dict[str, object] = {
        "classification": classification,
        "tenant_id": tenant,
        "status": "current",
        "version": 1,
        "effective_ord": EVAL_AS_OF.toordinal() - 100,
        "expires_ord": None,
        **extra,
    }
    return IndexedSection(document_id, section_id, text, metadata, chunk_id=chunk)


def test_search_applies_classification_and_tenant_natively(vector_store: QdrantVectorStore):
    vector_store.add_sections(
        [
            _section("pay:v1:a:0", "Engineering salary bands for senior staff", "hr"),
            _section("fin:v1:a:0", "Quarterly revenue forecast and salary budget", "finance"),
            _section("gen:v1:a:0", "General salary payment dates each month", "general"),
            _section("oth:v1:a:0", "General salary payment dates each month", "general", "globex"),
        ]
    )

    general = vector_store.search("salary", RetrievalFilter(frozenset({C.GENERAL}), "acme"), 10)
    hr = vector_store.search("salary", RetrievalFilter(frozenset({C.HR, C.GENERAL}), "acme"), 10)
    other = vector_store.search("salary", RetrievalFilter(frozenset({C.GENERAL}), "globex"), 10)

    assert {s.chunk_id for s in general} == {"gen:v1:a:0"}
    assert {s.chunk_id for s in hr} == {"pay:v1:a:0", "gen:v1:a:0"}
    assert {s.chunk_id for s in other} == {"oth:v1:a:0"}
    assert all(s.score is not None for s in general + hr + other)


def test_empty_collection_returns_no_results(vector_store: QdrantVectorStore):
    assert vector_store.search("anything", RetrievalFilter(frozenset({C.GENERAL}), "acme"), 5) == []


def test_upsert_is_idempotent_and_point_ids_are_deterministic(vector_store: QdrantVectorStore):
    section = _section("doc:v1:s:0", "Some policy text about leave")
    vector_store.add_sections([section])
    vector_store.add_sections([section])

    assert vector_store.count() == 1
    assert point_id_for("doc:v1:s:0") == point_id_for("doc:v1:s:0") != point_id_for("doc:v1:s:1")


def test_chunks_without_ids_are_rejected(vector_store: QdrantVectorStore):
    with pytest.raises(ValueError):
        vector_store.add_sections([IndexedSection("d", "s", "text", {})])


def test_remove_and_status_update_are_scoped_to_one_version(vector_store: QdrantVectorStore):
    v1 = _section("doc:v1:s:0", "old leave policy text", version=1)
    v2 = _section("doc:v2:s:0", "new leave policy text", version=2)
    vector_store.add_sections([v1, v2])
    scope = RetrievalFilter(
        frozenset({C.GENERAL}),
        "acme",
        LifecycleFilter(frozenset({DocumentStatus.CURRENT}), EVAL_AS_OF),
    )

    vector_store.update_document_status("doc", 1, DocumentStatus.SUPERSEDED)
    assert {s.chunk_id for s in vector_store.search("leave policy", scope, 5)} == {"doc:v2:s:0"}

    vector_store.remove_document("doc", 2)
    assert vector_store.search("leave policy", scope, 5) == []
    assert vector_store.count() == 1  # v1 untouched by removing v2


def test_lifecycle_window_is_applied_natively(vector_store: QdrantVectorStore):
    today = EVAL_AS_OF.toordinal()
    vector_store.add_sections(
        [
            _section("ok:v1:s:0", "leave policy in force", effective_ord=today - 10),
            _section("future:v1:s:0", "leave policy not yet effective", effective_ord=today + 10),
            _section("expired:v1:s:0", "leave policy already expired", expires_ord=today - 1),
            _section("noexp:v1:s:0", "leave policy with later expiry", expires_ord=today + 30),
            _section("unversioned:v1:s:0", "leave policy without version", version=None),
        ]
    )
    scope = RetrievalFilter(
        frozenset({C.GENERAL}),
        "acme",
        LifecycleFilter(frozenset({DocumentStatus.CURRENT}), EVAL_AS_OF),
    )

    found = {s.chunk_id for s in vector_store.search("leave policy", scope, 10)}

    assert found == {"ok:v1:s:0", "noexp:v1:s:0"}


def test_search_validates_arguments(vector_store: QdrantVectorStore):
    with pytest.raises(TypeError):
        vector_store.search("q", None, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        vector_store.search("q", RetrievalFilter(frozenset({C.GENERAL})), 0)


def test_collection_dimension_mismatch_is_rejected(
    qdrant_client: QdrantClient, embedder: OnnxEmbedder
):
    name = f"mismatch_{uuid.uuid4().hex[:10]}"
    qdrant_client.create_collection(
        name, vectors_config=models.VectorParams(size=8, distance=models.Distance.COSINE)
    )
    try:
        with pytest.raises(VectorStoreError):
            QdrantVectorStore(qdrant_client, name, embedder).ensure_collection()
    finally:
        qdrant_client.delete_collection(name)


def test_collection_distance_mismatch_is_rejected(
    qdrant_client: QdrantClient, embedder: OnnxEmbedder
):
    name = f"distance_{uuid.uuid4().hex[:10]}"
    qdrant_client.create_collection(
        name, vectors_config=models.VectorParams(size=384, distance=models.Distance.EUCLID)
    )
    try:
        with pytest.raises(VectorStoreError):
            QdrantVectorStore(qdrant_client, name, embedder).ensure_collection()
    finally:
        qdrant_client.delete_collection(name)


def test_payload_indexes_exist_on_a_real_server(
    qdrant_client: QdrantClient, vector_store: QdrantVectorStore
):
    if getattr(qdrant_client, "_client", None).__class__.__name__ == "QdrantLocal":
        pytest.skip("embedded Qdrant has no payload indexes; verified on the server run")
    schema = qdrant_client.get_collection(vector_store._collection).payload_schema  # noqa: SLF001
    for key in (
        "document_id",
        "classification",
        "tenant_id",
        "status",
        "version",
        "effective_ord",
        "expires_ord",
    ):
        assert key in schema and schema[key].data_type is not None


def test_unreachable_database_raises_store_error_quickly(embedder: OnnxEmbedder):
    dead = QdrantClient(url="http://127.0.0.1:9", timeout=1)  # nothing listens on the discard port
    store = QdrantVectorStore(dead, "any", embedder, timeout_seconds=1)

    with pytest.raises(VectorStoreError):
        store.search("q", RetrievalFilter(frozenset({C.GENERAL}), "acme"), 3)
    with pytest.raises(VectorStoreError):
        store.ensure_collection()
    with pytest.raises(VectorStoreError):
        store.add_sections([_section("d:v1:s:0", "text")])


def test_unsupported_distance_is_rejected(qdrant_client: QdrantClient, embedder: OnnxEmbedder):
    with pytest.raises(ValueError):
        QdrantVectorStore(qdrant_client, "x", embedder, distance="manhattan")


# ----- configuration ------------------------------------------------------------------------------


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, app_env="development", **overrides)  # type: ignore[arg-type]


def test_default_retrieval_settings_are_valid_and_pinned(retrieval_settings: Settings):
    assert retrieval_settings.embedding_model_id == "BAAI/bge-small-en-v1.5"
    assert retrieval_settings.reranker_model_id == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert len(retrieval_settings.embedding_model_revision) == 40
    assert len(retrieval_settings.reranker_model_revision) == 40
    assert retrieval_settings.qdrant_api_key is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"retrieval_final_k": 25},  # > rerank_candidate_limit
        {"rerank_candidate_limit": 40},  # > candidate_k
        {"retrieval_candidate_k": 0},
        {"chunk_overlap_words": 180},
        {"chunk_max_words": 0},
        {"qdrant_timeout_seconds": 0},
        {"near_duplicate_threshold": 0},
        {"qdrant_distance": "manhattan"},
        {"rerank_fallback": "ignore"},
    ],
)
def test_invalid_retrieval_settings_are_rejected(overrides: dict[str, object]):
    with pytest.raises(ValidationError):
        _settings(**overrides)


def test_qdrant_api_key_is_never_shown_in_repr():
    settings = _settings(qdrant_api_key="super-secret-value")

    assert "super-secret-value" not in repr(settings)
    assert "super-secret-value" not in str(settings.model_dump())
