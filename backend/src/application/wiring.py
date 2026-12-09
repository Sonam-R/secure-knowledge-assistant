"""Build the shared KnowledgeAssistantService from Settings (single wiring path)."""

from __future__ import annotations

from src.assistant.conversations import ConversationStore
from src.assistant.chat_model import build_assistant_model
from src.assistant.model import AssistantModel
from src.assistant.service import KnowledgeAssistantService
from src.assistant.workflow import GroundedAnswerWorkflow
from src.application.index_alignment import verify_assignment_index_alignment
from src.config import Settings
from src.ingestion.markdown_source import discover_markdown_files, populate_catalog_from_directory
from src.ingestion.models import DocumentCatalog
from src.retrieval.cache import AuthorizedResultCache
from src.retrieval.factory import (
    build_embedder,
    build_evidence_retriever,
    build_qdrant_client,
    build_reranker,
    build_vector_store,
)
from src.retrieval.retriever import SecureRetriever, classification_of_section
from src.retrieval.tools import DocumentTools
from src.security.authentication import Authenticator
from src.security.rate_limit import RateLimiter


class _UnconfiguredAssistantModel:
    """Fails closed when no LLM is wired; retrieval and tools still work."""

    def rewrite_query(self, question: str, attempt: int) -> str:
        raise RuntimeError("assistant model is not configured")

    def propose_tool_calls(self, question: str, passages):  # noqa: ANN001
        return ()

    def generate_answer(  # noqa: ANN001
        self, question: str, history, passages, tool_results, *, repair_hint: str | None = None
    ):
        raise RuntimeError("assistant model is not configured")


def build_authenticator(settings: Settings) -> Authenticator:
    from src.security.api_keys import InMemoryApiKeyStore

    records = settings._resolved_api_key_records()
    store = InMemoryApiKeyStore(records)
    return Authenticator(store)


def build_knowledge_assistant_service(
    settings: Settings,
    *,
    model: AssistantModel | None = None,
    catalog: DocumentCatalog | None = None,
    enable_workflow: bool = True,
    allow_model_download: bool = True,
    verify_index_alignment: bool = True,
) -> KnowledgeAssistantService:
    """Compose authentication, retrieval, tools, and optional grounded workflow."""
    load_report = None
    if catalog is None:
        catalog = DocumentCatalog()
        if discover_markdown_files(settings.data_source_dir):
            load_report = populate_catalog_from_directory(
                catalog, settings.data_source_dir, tenant_id=settings.knowledge_tenant_id
            )
            if load_report.rejected_files:
                path, reason = load_report.rejected_files[0]
                raise RuntimeError(
                    f"Assignment source {path.name} failed validation: {reason}"
                )
    if model is None:
        assistant_model = build_assistant_model(settings) or _UnconfiguredAssistantModel()
    else:
        assistant_model = model
    use_workflow = enable_workflow and not isinstance(assistant_model, _UnconfiguredAssistantModel)

    client = build_qdrant_client(settings)
    embedder = build_embedder(settings, allow_download=allow_model_download)
    store = build_vector_store(settings, client, embedder)
    if verify_index_alignment and catalog is not None:
        verify_assignment_index_alignment(
            settings,
            store,
            catalog,
            source_dir=settings.data_source_dir,
            load_report=load_report,
        )
    reranker = build_reranker(settings, allow_download=allow_model_download)

    retrieval_cache: AuthorizedResultCache = AuthorizedResultCache(classification_of_section)
    retriever = SecureRetriever(store, retrieval_cache)
    evidence_retriever = build_evidence_retriever(settings, store, reranker, catalog=catalog)
    tools = DocumentTools(catalog)

    workflow = None
    if use_workflow:
        workflow = GroundedAnswerWorkflow(evidence_retriever, assistant_model)

    rate_limiter = RateLimiter(
        limit=settings.api_rate_limit_per_minute,
        window_seconds=settings.api_rate_limit_window_seconds,
    )
    return KnowledgeAssistantService(
        authenticator=build_authenticator(settings),
        retriever=retriever,
        tools=tools,
        catalog=catalog,
        model=assistant_model,
        conversations=ConversationStore(),
        evidence_retriever=evidence_retriever,
        workflow=workflow,
        rate_limiter=rate_limiter,
    )