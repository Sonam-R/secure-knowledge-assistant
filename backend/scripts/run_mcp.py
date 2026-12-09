"""Run the MCP server."""

import os

from src.application.wiring import build_authenticator, build_knowledge_assistant_service
from src.config import load_settings
from src.mcp.server import run_mcp_server


def main() -> None:
    os.environ.setdefault("APP_ENV", "development")
    settings = load_settings()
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