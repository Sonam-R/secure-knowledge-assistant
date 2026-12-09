#!/usr/bin/env bash
# Claude / MCP stdio launcher: always runs from backend/ so `python -m scripts.run_mcp` resolves.
set -euo pipefail
BACKEND_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BACKEND_ROOT"
exec "${BACKEND_ROOT}/.venv/bin/python" -m scripts.run_mcp