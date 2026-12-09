"""Run the MCP server."""

import os

from src.application.wiring import build_authenticator, build_knowledge_assistant_service
from src.config import load_settings
from src.mcp.auth import ensure_stdio_api_key_in_environ
from src.mcp.server import run_mcp_server


def _secret(value) -> str | None:
    return value.get_secret_value() if value is not None else None


def main() -> None:
    os.environ.setdefault("APP_ENV", "development")
    settings = load_settings()
    ensure_stdio_api_key_in_environ(
        ska_api_key=_secret(settings.ska_api_key),
        fallback_api_key=_secret(settings.all_api_key),
    )
    service = build_knowledge_assistant_service(settings)
    authenticator = build_authenticator(settings)
    run_mcp_server(
        service,
        authenticator,
        transport=settings.mcp_transport,
        host=settings.mcp_host,
        port=settings.mcp_port,
    )


if __name__ == "__main__":
    main()