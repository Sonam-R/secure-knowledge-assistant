"""Application settings, loaded from environment variables and an optional .env file.

Settings are validated at startup so the app fails fast with a clear message
instead of failing later in an unrelated place.
"""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.security.api_keys import ApiKeyConfigurationError, load_configured_api_key_records
from src.security.policy import DOCUMENTED_TENANT_ID, parse_tenant

# Backend root = folder that contains `src/` (the `backend/` package in the monorepo).
BACKEND_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_ROOT.parent
# Backward-compatible alias used across scripts and tests.
PROJECT_ROOT = BACKEND_ROOT


class Settings(BaseSettings):
    """All configuration for the application. Field names map to env vars (case-insensitive)."""

    model_config = SettingsConfigDict(
        # Monorepo: load repo-root `.env` first, then `backend/.env`.
        env_file=(REPO_ROOT / ".env", BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Required: no default, so the app refuses to start if APP_ENV is missing.
    app_env: Literal["development", "staging", "production"]

    # Optional, with safe defaults.
    app_name: str = "Secure Knowledge Assistant"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Data folders. Relative paths are resolved against BACKEND_ROOT.
    data_source_dir: Path = Path("data/source")
    data_processed_dir: Path = Path("data/processed")
    data_vector_store_dir: Path = Path("data/vector_store")

    # --- Models (run locally via ONNX Runtime; see docs/retrieval.md) --------------------------
    data_models_dir: Path = Path("data/models")
    # Pinned revisions make downloads reproducible and tamper-evident. Change both together.
    embedding_model_id: str = "BAAI/bge-small-en-v1.5"
    embedding_model_revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    embedding_dimension: int = 384
    embedding_max_tokens: int = 512
    # Applied identically to documents and queries unless a model needs an asymmetric prefix.
    embedding_text_prefix: str = ""
    reranker_model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_model_revision: str = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
    reranker_max_tokens: int = 512

    # --- Qdrant ------------------------------------------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "assignment_chunks"
    # Synthetic evaluation corpus (scripts.ingest_corpus); kept separate from assignment_chunks.
    evaluation_qdrant_collection: str = "knowledge_chunks"
    # Assignment Markdown and documented API keys share this tenant. Isolation is still exact-match.
    knowledge_tenant_id: str = DOCUMENTED_TENANT_ID
    qdrant_timeout_seconds: float = 10.0
    qdrant_distance: Literal["cosine", "dot", "euclid"] = "cosine"

    # --- Chunking and retrieval --------------------------------------------------------------
    chunk_max_words: int = 180
    chunk_overlap_words: int = 30
    retrieval_candidate_k: int = 30  # candidates fetched from the vector store
    rerank_candidate_limit: int = 20  # candidates sent to the cross-encoder
    retrieval_final_k: int = 5  # evidence items returned
    retrieval_min_similarity: float = 0.35  # embedding-similarity floor (cosine)
    rerank_min_score: float = 0.0  # cross-encoder logit floor (NOT comparable to similarity)
    rerank_fallback: Literal["embedding", "fail"] = "embedding"
    rerank_fallback_min_similarity: float = 0.55  # stricter floor when the reranker is down
    near_duplicate_threshold: float = 0.9  # word-shingle Jaccard above which chunks are dupes

    # JSON array of API key records. Hashes only, never plaintext keys (see docs/security.md).
    # Empty means no keys are configured, so every protected request is rejected (fail closed).
    api_key_records: str = ""
    # Optional dev-friendly keys (full ska_... value). ALL_API_KEY maps to team general.
    hr_api_key: SecretStr | None = None
    finance_api_key: SecretStr | None = None
    all_api_key: SecretStr | None = None

    # --- HTTP API (Milestone 5) --------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8080
    api_max_request_bytes: int = 16_384
    api_max_question_length: int = 2000  # must stay aligned with retrieval validate_query
    api_rate_limit_per_minute: int = 0  # 0 = disabled
    api_rate_limit_window_seconds: int = 60
    # Comma-separated browser origins allowed to call the API (e.g. local Next.js). Empty = no CORS.
    api_cors_origins: str = ""

    # --- MCP server --------------------------------------------------------------------------
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8090
    mcp_transport: Literal["stdio", "streamable-http"] = "stdio"
    # Stdio MCP credential (optional in .env; see ensure_stdio_api_key_in_environ in run_mcp).
    ska_api_key: SecretStr | None = None

    # --- LLM (Groq primary, Ollama fallback) -------------------------------------------------
    groq_api_key: SecretStr | None = None
    groq_chat_model: str = "llama-3.3-70b-versatile"
    # OpenAI-compatible Ollama listen address (OpenAI shim under /v1).
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: SecretStr | None = None  # Ollama often uses the placeholder "ollama"
    ollama_chat_model: str = "llama3.2"
    llm_request_timeout_seconds: float = 60.0
    llm_max_output_tokens: int = 1024

    @field_validator("knowledge_tenant_id")
    @classmethod
    def validate_knowledge_tenant(cls, value: str) -> str:
        try:
            return parse_tenant(value)
        except ValueError as error:
            raise ValueError(str(error)) from None

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        """Accept 'info', 'Info', etc. by upper-casing before validation."""
        return value.upper() if isinstance(value, str) else value

    @field_validator(
        "data_source_dir", "data_processed_dir", "data_vector_store_dir", "data_models_dir"
    )
    @classmethod
    def resolve_relative_to_project_root(cls, value: Path) -> Path:
        """Turn relative data paths into absolute paths under the project root."""
        return value if value.is_absolute() else (BACKEND_ROOT / value).resolve()

    @model_validator(mode="after")
    def validate_api_key_configuration(self) -> "Settings":
        """Fail fast on malformed key records or env keys."""
        try:
            self._resolved_api_key_records()
        except ApiKeyConfigurationError as error:
            raise ValueError(str(error)) from None
        return self

    def _resolved_api_key_records(self):
        return load_configured_api_key_records(
            json_records=self.api_key_records,
            hr_api_key=self._secret_or_none(self.hr_api_key),
            finance_api_key=self._secret_or_none(self.finance_api_key),
            all_api_key=self._secret_or_none(self.all_api_key),
            tenant_id=self.knowledge_tenant_id,
        )

    @staticmethod
    def _secret_or_none(value: SecretStr | None) -> str | None:
        return value.get_secret_value() if value is not None else None

    @model_validator(mode="after")
    def validate_retrieval_settings(self) -> "Settings":
        """Reject combinations that would silently weaken or break retrieval."""
        positive = {
            "embedding_dimension": self.embedding_dimension,
            "embedding_max_tokens": self.embedding_max_tokens,
            "reranker_max_tokens": self.reranker_max_tokens,
            "chunk_max_words": self.chunk_max_words,
            "retrieval_candidate_k": self.retrieval_candidate_k,
            "rerank_candidate_limit": self.rerank_candidate_limit,
            "retrieval_final_k": self.retrieval_final_k,
        }
        for name, value in positive.items():
            if value < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.qdrant_timeout_seconds <= 0:
            raise ValueError("qdrant_timeout_seconds must be positive")
        if not 0 <= self.chunk_overlap_words < self.chunk_max_words:
            raise ValueError("chunk_overlap_words must be >= 0 and < chunk_max_words")
        if not (
            self.retrieval_final_k <= self.rerank_candidate_limit <= self.retrieval_candidate_k
        ):
            raise ValueError("require retrieval_final_k <= rerank_candidate_limit <= candidate_k")
        if not 0 < self.near_duplicate_threshold <= 1:
            raise ValueError("near_duplicate_threshold must be in (0, 1]")
        if self.api_max_request_bytes < 256:
            raise ValueError("api_max_request_bytes must be at least 256")
        if self.api_max_question_length < 1:
            raise ValueError("api_max_question_length must be at least 1")
        if self.api_rate_limit_per_minute < 0:
            raise ValueError("api_rate_limit_per_minute must be >= 0")
        if self.api_rate_limit_window_seconds < 1:
            raise ValueError("api_rate_limit_window_seconds must be at least 1")
        if not 1 <= self.api_port <= 65535:
            raise ValueError("api_port must be between 1 and 65535")
        if not 1 <= self.mcp_port <= 65535:
            raise ValueError("mcp_port must be between 1 and 65535")
        if self.llm_request_timeout_seconds <= 0:
            raise ValueError("llm_request_timeout_seconds must be positive")
        if self.llm_max_output_tokens < 1:
            raise ValueError("llm_max_output_tokens must be at least 1")
        return self


def load_settings() -> Settings:
    """Load and validate settings. Raises pydantic.ValidationError if invalid."""
    return Settings()
