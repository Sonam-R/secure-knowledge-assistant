"""Shared fixtures: a small three-team knowledge base wired through the real service."""

import os
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import pytest
from qdrant_client import QdrantClient

from src.assistant.conversations import ConversationStore
from src.assistant.model import ContextPassage, Message
from src.assistant.service import KnowledgeAssistantService
from src.config import PROJECT_ROOT, Settings
from src.ingestion.ingest import ingest_document
from src.ingestion.models import DocumentCatalog
from src.retrieval.cache import AuthorizedResultCache
from src.retrieval.embeddings import OnnxEmbedder
from src.retrieval.evaluation import CallerContexts, evaluation_as_of, ingest_corpus, load_corpus
from src.retrieval.factory import build_embedder, build_reranker
from src.retrieval.pipeline import EvidenceRetriever, RetrievalConfig
from src.retrieval.qdrant_store import QdrantVectorStore
from src.retrieval.reranker import OnnxCrossEncoder, Reranker
from src.retrieval.retriever import SecureRetriever, classification_of_section
from src.retrieval.tools import DocumentTools, ToolCall
from src.retrieval.vector_store import InMemoryVectorStore
from src.security.api_keys import GeneratedApiKey, InMemoryApiKeyStore, generate_api_key
from src.security.authentication import Authenticator
from src.security.context import AuthContext
from src.security.policy import Team

HR_DOCUMENT_ID = "hr-salary-bands"
FINANCE_DOCUMENT_ID = "finance-budget"
GENERAL_DOCUMENT_ID = "general-handbook"

DOCUMENTS: list[dict[str, object]] = [
    {
        "document_id": HR_DOCUMENT_ID,
        "title": "HR Salary Bands",
        "source_name": "hr_salary_bands.pdf",
        "classification": "hr",
        "sections": [{"section_id": "bands", "text": "salary bands for engineers level five"}],
    },
    {
        "document_id": FINANCE_DOCUMENT_ID,
        "title": "Finance Budget",
        "source_name": "finance_budget.xlsx",
        "classification": "finance",
        "sections": [{"section_id": "q1", "text": "quarterly budget forecast revenue"}],
    },
    {
        "document_id": GENERAL_DOCUMENT_ID,
        "title": "Employee Handbook",
        "source_name": "handbook.pdf",
        "classification": "general",
        "sections": [{"section_id": "holidays", "text": "company holidays and office policy"}],
    },
]


@dataclass
class ScriptedModel:
    """Fake LLM. Records everything it is shown; emits whatever tool calls the test scripts."""

    tool_calls: list[ToolCall] = field(default_factory=list)
    rewrites: list[str] = field(default_factory=list)
    seen_passages: list[list[ContextPassage]] = field(default_factory=list)
    seen_tool_results: list[list[str]] = field(default_factory=list)
    seen_history: list[tuple[Message, ...]] = field(default_factory=list)
    rewrite_calls: int = 0

    def rewrite_query(self, question: str, attempt: int) -> str:
        self.rewrite_calls += 1
        return self.rewrites.pop(0) if self.rewrites else question

    def propose_tool_calls(
        self, question: str, passages: Sequence[ContextPassage]
    ) -> Sequence[ToolCall]:
        return list(self.tool_calls)

    def generate_answer(
        self,
        question: str,
        history: Sequence[Message],
        passages: Sequence[ContextPassage],
        tool_results: Sequence[str],
        *,
        repair_hint: str | None = None,
    ) -> str:
        _ = repair_hint
        self.seen_passages.append(list(passages))
        self.seen_tool_results.append(list(tool_results))
        self.seen_history.append(tuple(history))
        return "answer"

    @property
    def all_text_seen(self) -> str:
        parts = [p.text for batch in self.seen_passages for p in batch]
        parts += [r for batch in self.seen_tool_results for r in batch]
        parts += [m.content for batch in self.seen_history for m in batch]
        return "\n".join(parts)


@dataclass
class World:
    catalog: DocumentCatalog
    store: InMemoryVectorStore
    api_keys: InMemoryApiKeyStore
    keys: dict[Team, GeneratedApiKey]
    retriever: SecureRetriever
    tools: DocumentTools
    model: ScriptedModel
    conversations: ConversationStore
    service: KnowledgeAssistantService
    authenticator: Authenticator
    retrieval_cache: AuthorizedResultCache
    section_cache: AuthorizedResultCache

    def headers(self, team: Team) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.keys[team].plaintext}"}

    def context(self, team: Team) -> AuthContext:
        return self.authenticator.authenticate(self.headers(team))


@pytest.fixture
def world() -> World:
    catalog = DocumentCatalog()
    store = InMemoryVectorStore()
    for document in DOCUMENTS:
        ingest_document(document, catalog, store)

    keys = {team: generate_api_key(principal_id=f"{team.value}-user", team=team) for team in Team}
    api_keys = InMemoryApiKeyStore([generated.record for generated in keys.values()])
    authenticator = Authenticator(api_keys)

    retrieval_cache: AuthorizedResultCache = AuthorizedResultCache(classification_of_section)
    section_cache: AuthorizedResultCache = AuthorizedResultCache(
        lambda result: result.classification
    )
    retriever = SecureRetriever(store, retrieval_cache)
    tools = DocumentTools(catalog, section_cache)
    model = ScriptedModel()
    conversations = ConversationStore()
    service = KnowledgeAssistantService(
        authenticator=authenticator,
        retriever=retriever,
        tools=tools,
        catalog=catalog,
        model=model,
        conversations=conversations,
    )
    return World(
        catalog,
        store,
        api_keys,
        keys,
        retriever,
        tools,
        model,
        conversations,
        service,
        authenticator,
        retrieval_cache,
        section_cache,
    )


def future(days: int = 30) -> datetime:
    return datetime.now(UTC) + timedelta(days=days)


# ----- Milestone 3 fixtures: real models and real Qdrant (server and embedded) ------------------

QDRANT_TEST_URL = os.environ.get("QDRANT_TEST_URL", "http://127.0.0.1:6333")
EVAL_AS_OF = evaluation_as_of()
ALL_CALLERS = [(team, tenant) for team in Team for tenant in ("acme", "globex", "default")]


@pytest.fixture(scope="session")
def retrieval_settings() -> Settings:
    """Real default settings, independent of any developer .env file."""
    return Settings(_env_file=None, app_env="development")  # type: ignore[call-arg]


@pytest.fixture(scope="session")
def embedder(retrieval_settings: Settings) -> OnnxEmbedder:
    return build_embedder(retrieval_settings)  # real BGE model (downloads once if missing)


@pytest.fixture(scope="session")
def cross_encoder(retrieval_settings: Settings) -> OnnxCrossEncoder:
    return build_reranker(retrieval_settings)  # real cross-encoder


@pytest.fixture(scope="session", params=["memory", "server"])
def qdrant_client(request: pytest.FixtureRequest) -> Iterator[QdrantClient]:
    """Runs every dependent test against embedded Qdrant AND the Docker server."""
    if request.param == "memory":
        client = QdrantClient(":memory:")
    else:
        client = QdrantClient(url=QDRANT_TEST_URL, timeout=10)
        try:
            client.get_collections()
        except Exception:
            pytest.skip(f"no Qdrant server at {QDRANT_TEST_URL}; run `docker compose up -d qdrant`")
    yield client
    client.close()


@pytest.fixture
def vector_store(
    qdrant_client: QdrantClient, embedder: OnnxEmbedder
) -> Iterator[QdrantVectorStore]:
    store = QdrantVectorStore(qdrant_client, f"test_{uuid.uuid4().hex[:12]}", embedder)
    store.ensure_collection()
    yield store
    try:
        store.delete_collection()
    except Exception:  # noqa: BLE001  (cleanup must not mask the test result)
        pass


class SpyReranker:
    """Wraps a real reranker and records every passage it is asked to score."""

    def __init__(self, inner: Reranker) -> None:
        self._inner = inner
        self.model_id = inner.model_id
        self.seen_passages: list[str] = []
        self.calls = 0

    def score(self, query: str, passages: list[str]) -> list[float]:  # type: ignore[override]
        self.calls += 1
        self.seen_passages.extend(passages)
        return self._inner.score(query, passages)


@dataclass
class RetrievalWorld:
    store: QdrantVectorStore
    catalog: DocumentCatalog
    contexts: CallerContexts
    reranker: Reranker

    def pipeline(
        self,
        config: RetrievalConfig | None = None,
        reranker: Reranker | None = None,
        today: Callable[[], date] = lambda: EVAL_AS_OF,
        use_catalog: bool = True,
    ) -> EvidenceRetriever:
        return EvidenceRetriever(
            SecureRetriever(self.store),
            reranker or self.reranker,
            config,
            catalog=self.catalog if use_catalog else None,
            today=today,
        )

    def context(self, team: Team, tenant: str = "acme") -> AuthContext:
        return self.contexts.context_for(team, tenant)


@pytest.fixture(scope="module")
def corpus_world(
    qdrant_client: QdrantClient, embedder: OnnxEmbedder, cross_encoder: OnnxCrossEncoder
) -> Iterator[RetrievalWorld]:
    """The synthetic evaluation corpus, ingested once per module and backend (read-only)."""
    store = QdrantVectorStore(qdrant_client, f"corpus_{uuid.uuid4().hex[:12]}", embedder)
    store.ensure_collection()
    catalog = DocumentCatalog()
    ingest_corpus(load_corpus(PROJECT_ROOT / "evaluation" / "corpus.json"), catalog, store)
    yield RetrievalWorld(store, catalog, CallerContexts(ALL_CALLERS), cross_encoder)
    store.delete_collection()


@pytest.fixture
def fresh_world(vector_store: QdrantVectorStore, cross_encoder: OnnxCrossEncoder) -> RetrievalWorld:
    """An empty, per-test world for tests that ingest their own documents."""
    return RetrievalWorld(
        vector_store, DocumentCatalog(), CallerContexts(ALL_CALLERS), cross_encoder
    )


def lifecycle_document(
    document_id: str = "doc",
    version: int = 1,
    status: str = "current",
    text: str = "Employees receive twenty five days of annual leave each year.",
    section_id: str = "s1",
    classification: str = "general",
    tenant_id: str = "acme",
    effective_date: str = "2024-01-01",
    expires_date: str | None = None,
) -> dict[str, object]:
    document: dict[str, object] = {
        "document_id": document_id,
        "title": f"{document_id} title",
        "source_name": f"{document_id}.pdf",
        "classification": classification,
        "tenant_id": tenant_id,
        "version": version,
        "status": status,
        "effective_date": effective_date,
        "published_date": effective_date,
        "sections": [{"section_id": section_id, "text": text}],
    }
    if expires_date:
        document["expires_date"] = expires_date
    return document
