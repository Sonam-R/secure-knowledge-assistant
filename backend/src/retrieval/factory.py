"""Builds the production retrieval stack from `Settings` (one place, no duplicated wiring)."""

from qdrant_client import QdrantClient

from src.config import Settings
from src.ingestion.chunking import ChunkingConfig
from src.ingestion.models import DocumentCatalog
from src.retrieval.embeddings import OnnxEmbedder
from src.retrieval.onnx_models import ModelSpec, OnnxEncoder
from src.retrieval.pipeline import EvidenceRetriever, RetrievalConfig
from src.retrieval.qdrant_store import QdrantVectorStore
from src.retrieval.reranker import OnnxCrossEncoder
from src.retrieval.retriever import SecureRetriever


def build_qdrant_client(settings: Settings) -> QdrantClient:
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
        timeout=max(1, round(settings.qdrant_timeout_seconds)),
    )


def build_embedder(settings: Settings, *, allow_download: bool = True) -> OnnxEmbedder:
    spec = ModelSpec(
        settings.embedding_model_id,
        settings.embedding_model_revision,
        settings.embedding_max_tokens,
    )
    encoder = OnnxEncoder(spec, settings.data_models_dir, allow_download=allow_download)
    return OnnxEmbedder(
        encoder, dimension=settings.embedding_dimension, text_prefix=settings.embedding_text_prefix
    )


def build_reranker(settings: Settings, *, allow_download: bool = True) -> OnnxCrossEncoder:
    spec = ModelSpec(
        settings.reranker_model_id, settings.reranker_model_revision, settings.reranker_max_tokens
    )
    return OnnxCrossEncoder(
        OnnxEncoder(spec, settings.data_models_dir, allow_download=allow_download)
    )


def chunking_config(settings: Settings) -> ChunkingConfig:
    return ChunkingConfig(settings.chunk_max_words, settings.chunk_overlap_words)


def retrieval_config(settings: Settings) -> RetrievalConfig:
    return RetrievalConfig(
        candidate_k=settings.retrieval_candidate_k,
        rerank_candidate_limit=settings.rerank_candidate_limit,
        final_k=settings.retrieval_final_k,
        min_similarity=settings.retrieval_min_similarity,
        rerank_min_score=settings.rerank_min_score,
        fallback=settings.rerank_fallback,
        fallback_min_similarity=settings.rerank_fallback_min_similarity,
        near_duplicate_threshold=settings.near_duplicate_threshold,
    )


def build_vector_store(
    settings: Settings, client: QdrantClient, embedder: OnnxEmbedder
) -> QdrantVectorStore:
    store = QdrantVectorStore(
        client,
        settings.qdrant_collection,
        embedder,
        distance=settings.qdrant_distance,
        timeout_seconds=settings.qdrant_timeout_seconds,
    )
    store.ensure_collection()
    return store


def build_evidence_retriever(
    settings: Settings,
    store: QdrantVectorStore,
    reranker: OnnxCrossEncoder,
    catalog: DocumentCatalog | None = None,
) -> EvidenceRetriever:
    return EvidenceRetriever(
        SecureRetriever(store), reranker, retrieval_config(settings), catalog=catalog
    )
