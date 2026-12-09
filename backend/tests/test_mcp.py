"""MCP server integration and security tests."""

import os
from http import HTTPStatus

import anyio
import pytest

from src.mcp.auth import (
    STDIO_API_KEY_ENV,
    bind_trusted_headers,
    ensure_stdio_api_key_in_environ,
    reset_trusted_headers,
)
from src.mcp.server import (
    GET_DOCUMENT_SECTION_TOOL,
    LIST_SOURCES_TOOL,
    REQUIRED_TOOL_NAMES,
    SEARCH_KNOWLEDGE_TOOL,
    create_mcp_server,
    list_registered_tool_names,
)
from src.security.policy import Team
from tests.conftest import World


def _tool_json(result: object) -> dict:
    if isinstance(result, tuple) and len(result) >= 2 and isinstance(result[1], dict):
        return result[1]
    if isinstance(result, dict):
        return result
    raise TypeError(f"unexpected tool result type: {type(result)!r}")


@pytest.fixture
def mcp_server(world: World):
    return create_mcp_server(world.service, world.authenticator)


def test_registers_exactly_three_tools(mcp_server):
    assert list_registered_tool_names(mcp_server) == REQUIRED_TOOL_NAMES


def test_tool_names_match_contract(mcp_server):
    tools = {tool.name: tool for tool in mcp_server._tool_manager.list_tools()}  # type: ignore[attr-defined]
    assert set(tools) == REQUIRED_TOOL_NAMES
    assert "query" in tools[SEARCH_KNOWLEDGE_TOOL].parameters["properties"]
    assert "document_id" in tools[GET_DOCUMENT_SECTION_TOOL].parameters["properties"]


def test_search_knowledge_requires_authentication(mcp_server, monkeypatch):
    monkeypatch.delenv("SKA_API_KEY", raising=False)
    async def run() -> dict:
        return await mcp_server.call_tool(SEARCH_KNOWLEDGE_TOOL, {"query": "company holidays"})

    payload = _tool_json(anyio.run(run))
    assert payload["status_code"] == HTTPStatus.UNAUTHORIZED


def test_authenticated_search_and_list(mcp_server, world: World):
    async def run() -> tuple[dict, dict]:
        token = bind_trusted_headers(world.headers(Team.GENERAL))
        try:
            search = await mcp_server.call_tool(
                SEARCH_KNOWLEDGE_TOOL, {"query": "company holidays and office policy"}
            )
            sources = await mcp_server.call_tool(LIST_SOURCES_TOOL, {"page": 1, "page_size": 10})
        finally:
            reset_trusted_headers(token)
        return search, sources

    search, sources = anyio.run(run)
    search, sources = _tool_json(search), _tool_json(sources)
    assert "results" in search and search["citations"]
    assert search["results"][0]["document_id"] == "general-handbook"
    assert sources["total_count"] >= 1
    assert all(s["document_id"] != "hr-salary-bands" for s in sources["sources"])


def test_cross_team_document_section_denied(mcp_server, world: World):
    async def run() -> dict:
        token = bind_trusted_headers(world.headers(Team.GENERAL))
        try:
            return await mcp_server.call_tool(
                GET_DOCUMENT_SECTION_TOOL,
                {"document_id": "hr-salary-bands", "section_id": "bands"},
            )
        finally:
            reset_trusted_headers(token)

    payload = _tool_json(anyio.run(run))
    assert payload["status_code"] == HTTPStatus.NOT_FOUND
    assert "salary" not in str(payload).lower()


def test_ensure_stdio_api_key_prefers_env_then_settings(monkeypatch):
    monkeypatch.delenv(STDIO_API_KEY_ENV, raising=False)
    ensure_stdio_api_key_in_environ(ska_api_key="ska_from_settings", fallback_api_key="ska_fallback")
    assert os.environ[STDIO_API_KEY_ENV] == "ska_from_settings"

    monkeypatch.setenv(STDIO_API_KEY_ENV, "ska_from_client")
    ensure_stdio_api_key_in_environ(ska_api_key="ska_from_settings", fallback_api_key=None)
    assert os.environ[STDIO_API_KEY_ENV] == "ska_from_client"


def test_stdio_api_key_authenticates_without_tool_arguments(mcp_server, world: World, monkeypatch):
    monkeypatch.setenv("SKA_API_KEY", world.keys[Team.GENERAL].plaintext)

    async def run() -> dict:
        return await mcp_server.call_tool(
            SEARCH_KNOWLEDGE_TOOL, {"query": "company holidays and office policy"}
        )

    payload = _tool_json(anyio.run(run))
    assert payload["results"][0]["document_id"] == "general-handbook"


def test_tool_schema_rejects_credential_arguments(mcp_server):
    tools = {tool.name: tool for tool in mcp_server._tool_manager.list_tools()}  # type: ignore[attr-defined]
    for name in REQUIRED_TOOL_NAMES:
        properties = tools[name].parameters.get("properties", {})
        assert "api_key" not in properties
        assert "authorization" not in properties
        assert "team" not in properties
        assert "tenant_id" not in properties


def test_forged_team_argument_is_not_in_tool_schema(mcp_server):
    tools = {tool.name: tool for tool in mcp_server._tool_manager.list_tools()}  # type: ignore[attr-defined]
    for name in REQUIRED_TOOL_NAMES:
        assert "team" not in tools[name].parameters.get("properties", {})


def test_concurrent_requests_do_not_leak_headers(mcp_server, world: World):
    async def run() -> tuple[dict, dict]:
        async def call(team: Team) -> dict:
            token = bind_trusted_headers(world.headers(team))
            try:
                return await mcp_server.call_tool(
                    LIST_SOURCES_TOOL, {"page": 1, "page_size": 50}
                )
            finally:
                reset_trusted_headers(token)

        import asyncio

        hr_payload, general_payload = await asyncio.gather(call(Team.HR), call(Team.GENERAL))
        return hr_payload, general_payload

    hr_payload, general_payload = anyio.run(run)
    hr_payload, general_payload = _tool_json(hr_payload), _tool_json(general_payload)
    hr_ids = {s["document_id"] for s in hr_payload["sources"]}
    general_ids = {s["document_id"] for s in general_payload["sources"]}
    assert "hr-salary-bands" in hr_ids
    assert "hr-salary-bands" not in general_ids


def test_api_and_mcp_share_search_implementation(world: World, monkeypatch):
    calls: list[str] = []

    original = world.service.search_knowledge

    def tracked(headers, body):  # noqa: ANN001
        calls.append("search")
        return original(headers, body)

    monkeypatch.setattr(world.service, "search_knowledge", tracked)

    mcp = create_mcp_server(world.service, world.authenticator)

    async def mcp_call() -> None:
        token = bind_trusted_headers(world.headers(Team.GENERAL))
        try:
            await mcp.call_tool(SEARCH_KNOWLEDGE_TOOL, {"query": "company holidays"})
        finally:
            reset_trusted_headers(token)

    anyio.run(mcp_call)
    world.service.search_knowledge(world.headers(Team.GENERAL), {"query": "company holidays"})
    assert calls == ["search", "search"]