"""FastMCP server with exactly three tools backed by KnowledgeAssistantService."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from http import HTTPStatus
from typing import Any, Iterator

from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from starlette.requests import Request

from src.assistant.service import ApiResponse, KnowledgeAssistantService
from src.mcp.auth import ApiKeyTokenVerifier, resolve_tool_headers
from src.security.request_context import bind_request_id, reset_request_id
from src.security.authentication import Authenticator

SEARCH_KNOWLEDGE_TOOL = "search_knowledge"
GET_DOCUMENT_SECTION_TOOL = "get_document_section"
LIST_SOURCES_TOOL = "list_sources"

REQUIRED_TOOL_NAMES = frozenset(
    {SEARCH_KNOWLEDGE_TOOL, GET_DOCUMENT_SECTION_TOOL, LIST_SOURCES_TOOL}
)


def create_mcp_server(
    service: KnowledgeAssistantService,
    authenticator: Authenticator,
    *,
    name: str = "Secure Knowledge Assistant",
) -> FastMCP:
    mcp = FastMCP(
        name=name,
        instructions=(
            "Search and read authorized knowledge sources. Authentication uses the same API keys "
            "as the REST API. Never supply team or tenant identifiers; access is enforced server-side."
        ),
        token_verifier=ApiKeyTokenVerifier(authenticator),
        auth=AuthSettings(
            issuer_url="https://secure-knowledge-assistant.local/",
            resource_server_url="http://127.0.0.1:8090/mcp",
            required_scopes=["mcp"],
        ),
    )
    mcp._service = service  # type: ignore[attr-defined]

    @mcp.tool(
        name=SEARCH_KNOWLEDGE_TOOL,
        description="Search the knowledge base and return authorized evidence passages with citations.",
    )
    async def search_knowledge(query: str) -> dict[str, Any]:
        with _mcp_audit_scope():
            headers = _headers_for_context(mcp)
            response = mcp._service.search_knowledge(headers, {"query": query})  # type: ignore[attr-defined]
            return _tool_payload(response)

    @mcp.tool(
        name=GET_DOCUMENT_SECTION_TOOL,
        description="Fetch one authorized section from a document by id.",
    )
    async def get_document_section(
        document_id: str, section_id: str, version: int | None = None
    ) -> dict[str, Any]:
        with _mcp_audit_scope():
            headers = _headers_for_context(mcp)
            response = mcp._service.get_document_section(  # type: ignore[attr-defined]
                headers, document_id, section_id, version
            )
            return _tool_payload(response)

    @mcp.tool(
        name=LIST_SOURCES_TOOL,
        description="List knowledge sources visible to the authenticated caller (paginated).",
    )
    async def list_sources(page: int = 1, page_size: int = 20) -> dict[str, Any]:
        with _mcp_audit_scope():
            headers = _headers_for_context(mcp)
            response = mcp._service.list_sources(headers, page, page_size)  # type: ignore[attr-defined]
            return _tool_payload(response)

    return mcp


def list_registered_tool_names(mcp: FastMCP) -> set[str]:
    return {tool.name for tool in mcp._tool_manager.list_tools()}  # type: ignore[attr-defined]


@contextmanager
def _mcp_audit_scope() -> Iterator[None]:
    token = bind_request_id(uuid.uuid4().hex)
    try:
        yield
    finally:
        reset_request_id(token)


def _headers_for_context(mcp: FastMCP) -> Mapping[str, str]:
    request: Request | None = None
    try:
        request = mcp.get_context().request_context.request  # type: ignore[assignment]
    except Exception:  # noqa: BLE001
        request = None
    return resolve_tool_headers(request)


def _tool_payload(response: ApiResponse) -> dict[str, Any]:
    if response.status_code == HTTPStatus.OK:
        return dict(response.body)
    return {"error": response.body.get("error", "Request failed."), "status_code": response.status_code}


def run_mcp_server(
    service: KnowledgeAssistantService,
    authenticator: Authenticator,
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8090,
) -> None:
    mcp = create_mcp_server(service, authenticator)
    if transport == "streamable-http":
        mcp.settings.host = host
        mcp.settings.port = port
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")