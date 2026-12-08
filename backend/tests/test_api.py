"""REST API adapter tests for POST /ask."""

from http import HTTPStatus

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import Settings
from src.assistant.conversations import ConversationStore
from src.assistant.service import KnowledgeAssistantService
from src.assistant.workflow import GroundedAnswerWorkflow
from src.retrieval.retriever import SecureRetriever
from src.retrieval.tools import DocumentTools
from src.security.errors import InternalSecurityError as SecInternal
from src.security.policy import Team
from src.security.rate_limit import RateLimiter
from tests.conftest import RetrievalWorld, World
from tests.test_grounded_workflow import QUESTION, ScriptedAnswerModel, ScriptedRetriever


@pytest.fixture
def api_client(world: World) -> TestClient:
    app = create_app(service=world.service)
    return TestClient(app)


def test_cors_allows_configured_origin(world: World):
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="development",
        api_cors_origins="http://localhost:3000",
    )
    client = TestClient(create_app(settings=settings, service=world.service))
    response = client.options(
        "/ask",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_health_does_not_require_authentication(api_client: TestClient):
    response = api_client.get("/health")
    assert response.status_code == HTTPStatus.OK
    body = response.json()
    assert body["status"] == "ok"


def test_ask_requires_authentication(api_client: TestClient):
    response = api_client.post("/ask", json={"question": "company holidays"})
    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.json()["error"] == "Authentication required."


def test_ask_success_returns_contract(api_client: TestClient, world: World):
    response = api_client.post(
        "/ask",
        headers=world.headers(Team.GENERAL),
        json={"question": "company holidays"},
    )
    assert response.status_code == HTTPStatus.OK
    body = response.json()
    assert body["refusal_status"] == "none"
    assert isinstance(body["citations"], list)
    assert body["answer"]
    assert response.headers.get("X-Request-Id")


def test_ask_rejects_empty_question(api_client: TestClient, world: World):
    response = api_client.post(
        "/ask", headers=world.headers(Team.GENERAL), json={"question": "   "}
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


def test_ask_rejects_unexpected_fields(api_client: TestClient, world: World):
    response = api_client.post(
        "/ask",
        headers=world.headers(Team.GENERAL),
        json={"question": "holidays", "team": "hr"},
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


def test_ask_rejects_non_json_content_type(api_client: TestClient, world: World):
    response = api_client.post(
        "/ask",
        headers={**world.headers(Team.GENERAL), "Content-Type": "text/plain"},
        content="not json",
    )
    assert response.status_code == HTTPStatus.UNSUPPORTED_MEDIA_TYPE


def test_ask_rejects_oversized_content_length(api_client: TestClient, world: World):
    response = api_client.post(
        "/ask",
        headers={
            **world.headers(Team.GENERAL),
            "Content-Length": "1000000",
            "Content-Type": "application/json",
        },
        json={"question": "holidays"},
    )
    assert response.status_code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE


def test_rate_limit_returns_429(world: World):
    limited = KnowledgeAssistantService(
        authenticator=world.authenticator,
        retriever=world.retriever,
        tools=world.tools,
        catalog=world.catalog,
        model=world.model,
        conversations=world.conversations,
        rate_limiter=RateLimiter(limit=1, window_seconds=60),
    )
    client = TestClient(create_app(service=limited))
    headers = world.headers(Team.GENERAL)
    assert client.post("/ask", headers=headers, json={"question": "one"}).status_code == 200
    assert client.post("/ask", headers=headers, json={"question": "two"}).status_code == 429


def test_grounded_refusal_via_api(corpus_world: RetrievalWorld):
    model = ScriptedAnswerModel(rewrites=["salary range senior engineer"] * 3)
    workflow = GroundedAnswerWorkflow(corpus_world.pipeline(), model)
    service = KnowledgeAssistantService(
        authenticator=corpus_world.contexts.authenticator,
        retriever=SecureRetriever(corpus_world.store),
        tools=DocumentTools(corpus_world.catalog),
        catalog=corpus_world.catalog,
        model=model,
        conversations=ConversationStore(),
        workflow=workflow,
    )
    client = TestClient(create_app(service=service))
    response = client.post(
        "/ask",
        headers=corpus_world.contexts.headers_for(Team.GENERAL, "acme"),
        json={"question": "What is the salary range for a senior level 5 engineer?"},
    )
    assert response.status_code == HTTPStatus.OK
    body = response.json()
    assert body["refusal_status"] == "insufficient_evidence"
    assert body["citations"] == []
    assert "120000" not in str(body)


def test_openapi_documents_bearer_security(api_client: TestClient):
    schema = api_client.get("/openapi.json").json()
    assert "/ask" in schema["paths"]
    assert "BearerAuth" in schema["components"]["securitySchemes"]


def test_workflow_error_maps_to_500(corpus_world: RetrievalWorld):
    model = ScriptedAnswerModel()
    workflow = GroundedAnswerWorkflow(ScriptedRetriever([SecInternal("down")]), model)
    service = KnowledgeAssistantService(
        authenticator=corpus_world.contexts.authenticator,
        retriever=SecureRetriever(corpus_world.store),
        tools=DocumentTools(corpus_world.catalog),
        catalog=corpus_world.catalog,
        model=model,
        conversations=ConversationStore(),
        workflow=workflow,
    )
    client = TestClient(create_app(service=service))
    response = client.post(
        "/ask",
        headers=corpus_world.contexts.headers_for(Team.GENERAL, "acme"),
        json={"question": QUESTION},
    )
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.json()["error"] == "Internal error."


def test_hr_user_cannot_see_finance_in_search(world: World):
    service = world.service
    finance = service.search_knowledge(world.headers(Team.HR), {"query": "quarterly budget forecast"})
    assert finance.status_code == HTTPStatus.OK
    assert not any(r["document_id"] == "finance-budget" for r in finance.body["results"])