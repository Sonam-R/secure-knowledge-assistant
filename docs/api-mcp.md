# REST API and MCP

Both interfaces are thin adapters over `KnowledgeAssistantService` in `src/assistant/service.py`.
Authentication, authorization, retrieval, tools, and grounded answers are **not** reimplemented in
the API or MCP layers.

## Authentication

Use the same API keys as every other protected entry point:

```http
Authorization: Bearer ska_<key_id>_<secret>
```

Team and tenant context come **only** from the stored key record (`API_KEY_RECORDS`). Request
bodies, query parameters, and MCP tool arguments must not include `team`, `tenant_id`, or
`classification` overrides.

## REST API

- **OpenAPI / Swagger:** `GET /docs` and `GET /openapi.json` after starting the server.
- **Endpoint:** `POST /ask`
- **Run:** `python -m scripts.run_api` (binds `API_HOST` / `API_PORT`, default `127.0.0.1:8080`).

### Example request

```bash
curl -sS -X POST "http://127.0.0.1:8080/ask" \
  -H "Authorization: Bearer ska_<key_id>_<secret>" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do employees receive?"}'
```

### Example success

```json
{
  "answer": "Employees receive 25 days of annual leave [1].",
  "citations": [
    {
      "marker": 1,
      "document_id": "leave-policy",
      "title": "Leave Policy",
      "section_id": "annual-leave",
      "version": 2
    }
  ],
  "refusal_status": "none",
  "request_id": "abc123",
  "status": "answered",
  "conversation_id": "…"
}
```

### Example refusal

```json
{
  "answer": "I couldn't find enough information in your authorized documents to answer that.",
  "citations": [],
  "refusal_status": "insufficient_evidence",
  "status": "refused",
  "refusal_reason": "insufficient_evidence",
  "request_id": "def456",
  "conversation_id": "…"
}
```

Limits (configurable in `src/config.py`): `API_MAX_REQUEST_BYTES`, `API_MAX_QUESTION_LENGTH`,
`API_RATE_LIMIT_PER_MINUTE`.

## LLM (grounded answers)

When `GROQ_API_KEY` and/or `LLM_BASE_URL` (Ollama OpenAI shim) are set, `POST /ask` uses the
grounded workflow. Completions call **Groq first**; on timeout, connection, or HTTP errors the
client **falls back to Ollama** automatically. Tool proposals are not sent to the model on this
path. See `src/assistant/chat_model.py` and `.env.example`.

## MCP server

- **Run (stdio):** `python -m scripts.run_mcp` from `backend/` with `MCP_TRANSPORT=stdio`, or
  `backend/scripts/run_mcp_stdio.sh` (fixes Claude launches that omit `cwd`).
- **Run (HTTP):** `MCP_TRANSPORT=streamable-http`, `MCP_HOST`, `MCP_PORT` (default `8090`)

Exactly three tools are registered:

| Tool | Service method |
|------|----------------|
| `search_knowledge` | `KnowledgeAssistantService.search_knowledge` |
| `get_document_section` | `KnowledgeAssistantService.get_document_section` |
| `list_sources` | `KnowledgeAssistantService.list_sources` |

For **streamable HTTP**, send the same `Authorization: Bearer …` header on MCP requests.

For **stdio**, set `SKA_API_KEY` on the MCP child process (Claude `env`, or `SKA_API_KEY` /
`ALL_API_KEY` in `backend/.env`, which `run_mcp` copies into the environment when unset).
Plaintext `ska_…` or a full `Bearer …` value. Do not pass the key, team, or tenant as tool arguments.

### Example tool call (`search_knowledge`)

```json
{ "query": "company holidays and office policy" }
```

Returns authorized `results`, `citations`, and `outcome` using the same retrieval stack as the
REST API.