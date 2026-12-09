"""MCP bearer authentication mapped to the same API-key Authenticator."""

from __future__ import annotations

import contextvars
import os
from collections.abc import Mapping

from mcp.server.auth.provider import AccessToken
from starlette.requests import Request

from src.security.authentication import AUTHORIZATION_HEADER, BEARER_SCHEME, Authenticator
from src.security.context import AuthContext
from src.security.errors import AuthenticationError

# Per-request trusted headers for tool handlers (never global user state).
_trusted_headers: contextvars.ContextVar[Mapping[str, str] | None] = contextvars.ContextVar(
    "mcp_trusted_headers", default=None
)

_MCP_SCOPE = "mcp"
# Process environment for stdio transport only. Never read from tool arguments.
STDIO_API_KEY_ENV = "SKA_API_KEY"


class ApiKeyTokenVerifier:
    """Validates raw bearer tokens as project API keys."""

    def __init__(self, authenticator: Authenticator) -> None:
        self._authenticator = authenticator

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            auth = self._authenticator.authenticate(
                {AUTHORIZATION_HEADER: f"{BEARER_SCHEME.title()} {token}"}
            )
        except AuthenticationError:
            return None
        return AccessToken(
            token=token,
            client_id=auth.principal_id,
            scopes=[_MCP_SCOPE],
            expires_at=None,
        )


def bind_trusted_headers(headers: Mapping[str, str]) -> contextvars.Token:
    """Install headers for the current async/task context (tests and HTTP transport)."""
    return _trusted_headers.set(dict(headers))


def reset_trusted_headers(token: contextvars.Token) -> None:
    _trusted_headers.reset(token)


def ensure_stdio_api_key_in_environ(
    *,
    ska_api_key: str | None,
    fallback_api_key: str | None = None,
) -> None:
    """Copy configured keys into os.environ when the MCP client did not set SKA_API_KEY."""
    if os.environ.get(STDIO_API_KEY_ENV, "").strip():
        return
    for candidate in (ska_api_key, fallback_api_key):
        if candidate and candidate.strip():
            os.environ[STDIO_API_KEY_ENV] = candidate.strip()
            return


def headers_from_stdio_environment() -> dict[str, str]:
    """Credential for a stdio MCP process, supplied by the client that launched the server.

    HTTP requests must not fall through to this value. Tool arguments are never consulted.
    """
    raw = os.environ.get(STDIO_API_KEY_ENV, "").strip()
    if not raw:
        return {}
    if raw.lower().startswith(f"{BEARER_SCHEME} "):
        header = raw
    else:
        header = f"{BEARER_SCHEME.title()} {raw}"
    return {AUTHORIZATION_HEADER: header}


def resolve_tool_headers(request: Request | None) -> Mapping[str, str]:
    """Derive Authorization headers for a tool call without trusting tool arguments."""
    if request is not None:
        auth_header = next(
            (request.headers.get(key) for key in request.headers if key.lower() == AUTHORIZATION_HEADER),
            None,
        )
        if auth_header:
            return {AUTHORIZATION_HEADER: auth_header}
        # An HTTP request without a bearer token fails closed, even if stdio env is set.
        return {}
    bound = _trusted_headers.get()
    if bound is not None:
        return bound
    return headers_from_stdio_environment()


def trusted_auth_context(authenticator: Authenticator, headers: Mapping[str, str]) -> AuthContext:
    return authenticator.authenticate(headers)