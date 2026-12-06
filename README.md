# Secure Knowledge Assistant

A Python application that will answer questions over private documents using
Retrieval-Augmented Generation (RAG), with security built in from the start.

**Current milestone: REST API and MCP integration.** On top of the security boundary
(API-key authentication, centralized team- and tenant-based authorization, secured tools; see
[docs/security.md](docs/security.md)) there is now semantic retrieval with BGE embeddings, Qdrant
native authorization filters, cross-encoder reranking, document versioning and a measured
evaluation; see [docs/retrieval.md](docs/retrieval.md). A LangGraph workflow (opt-in on the service)
answers only from sufficient authorized evidence, with one query rewrite and validated citations;
see [docs/workflow.md](docs/workflow.md). A FastAPI `POST /ask` endpoint and an MCP server (three
tools) both call the same `KnowledgeAssistantService`; see [docs/api-mcp.md](docs/api-mcp.md).
Grounded answers use **Groq first**, then **Ollama** (OpenAI-compatible `/v1` APIs); see
`.env.example` and `src/assistant/chat_model.py`.

## Requirements

- Python 3.13 (other recent 3.x versions should also work)

## Setup

Run all commands from the project root.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Create your local configuration (.env is git-ignored)
cp .env.example .env
```

Edit `.env` if you want to change a setting. Never commit `.env` or put real secrets in `.env.example`.

## Run

```bash
python -m src.main
```

### API and MCP

```bash
python -m scripts.run_api   # REST: POST /ask, Swagger at /docs
python -m scripts.run_mcp   # MCP tools over stdio (or streamable HTTP via MCP_TRANSPORT)
```

See [docs/api-mcp.md](docs/api-mcp.md).

Expected output (timestamp will differ):

```
2026-12-06 12:00:00,000 | INFO     | __main__ | Secure Knowledge Assistant started (env=development)
```

If a required setting is missing or invalid, the app prints which setting is wrong and exits with code 1.

## Vector database (Docker)

Retrieval uses Qdrant. Start it for local development (binds to `127.0.0.1`, no API key or TLS, so
it is **not** a production setup):

```bash
docker compose up -d qdrant        # Qdrant on http://localhost:6333, data in data/vector_store/qdrant
```

Embedding and reranking models are downloaded on first use (pinned revisions) into `data/models/`.

## Test

```bash
python -m pytest
```

Retrieval tests run against both an embedded Qdrant and the Docker server. If the server is not
running its tests are skipped. To measure retrieval quality on the bundled synthetic dataset:

```bash
python -m scripts.run_retrieval_eval            # writes evaluation/results.json
python -m scripts.run_answer_eval --embedded    # Q01–Q35 answer + citation report
```

See [docs/evaluation.md](docs/evaluation.md) for Q01–Q35 / Q36–Q44 / A01–A06 harness details.

## Configuration

Settings are read from environment variables, or from `.env` if present (environment variables win).

| Variable                | Required | Default                      | Description                                      |
| ----------------------- | -------- | ---------------------------- | ------------------------------------------------ |
| `APP_ENV`               | Yes      | -                            | `development`, `staging` or `production`         |
| `APP_NAME`              | No       | `Secure Knowledge Assistant` | Name shown in logs                               |
| `LOG_LEVEL`             | No       | `INFO`                       | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`  |
| `DATA_SOURCE_DIR`       | No       | `data/source`                | Where source documents will be placed            |
| `DATA_PROCESSED_DIR`    | No       | `data/processed`             | Where processed documents will be stored         |
| `DATA_VECTOR_STORE_DIR` | No       | `data/vector_store`          | Where the vector index will be stored            |
| `API_KEY_RECORDS`       | No       | empty (all requests denied)  | JSON array of **hashed** API key records         |
| `QDRANT_URL`            | No       | `http://localhost:6333`      | Qdrant server URL                                |
| `QDRANT_API_KEY`        | No       | unset                        | Qdrant API key (secret; keep it in `.env`)       |
| `QDRANT_COLLECTION`     | No       | `knowledge_chunks`           | Collection name                                  |
| `EMBEDDING_MODEL_ID`    | No       | `BAAI/bge-small-en-v1.5`     | Local embedding model (revision pinned in config) |
| `RERANKER_MODEL_ID`     | No       | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local cross-encoder                     |
| `RETRIEVAL_*`, `RERANK_*` | No     | see `src/config.py`          | Candidate counts, thresholds, fallback           |
| `API_HOST`, `API_PORT`    | No     | `127.0.0.1`, `8080`          | REST API bind address                            |
| `API_MAX_REQUEST_BYTES`   | No     | `16384`                      | Maximum JSON body size                           |
| `API_RATE_LIMIT_PER_MINUTE` | No   | `0` (disabled)               | Per-principal rate limit shared by API and MCP   |
| `MCP_TRANSPORT`           | No     | `stdio`                      | `stdio` or `streamable-http`                     |
| `MCP_HOST`, `MCP_PORT`    | No     | `127.0.0.1`, `8090`          | MCP HTTP transport bind address                  |

Every retrieval setting and its default is listed in [docs/retrieval.md](docs/retrieval.md).

Generate a key with `python -m scripts.generate_api_key --principal alice --team hr`; it prints the
key once and a hash-only record to put in `API_KEY_RECORDS`. See [docs/security.md](docs/security.md).

Relative data paths are resolved from the project root. Contents of `data/` are git-ignored
because they may hold confidential documents.

## Project structure

```
src/
  config.py          Settings loading and validation
  logging_config.py  Logging setup
  main.py            Application entry point
  ingestion/         Metadata validation, versioned document catalog, chunking
  retrieval/         Embeddings, Qdrant store, reranking pipeline, evaluation, tools, cache
  security/          API keys, authentication, central authorization policy, audit logging
  assistant/         LLM interface, conversation isolation, transport-neutral service
  api/               FastAPI adapter (POST /ask)
  mcp/               MCP adapter (three tools)
  application/       Service wiring from Settings
scripts/             API key generation and evaluation runners
evaluation/          Synthetic corpus, questions and generated results
docs/security.md     Authentication and authorization documentation
docs/retrieval.md    Retrieval, reranking and versioning
docs/evaluation.md   Answer quality, refusal, attacks and chunking evaluation
docker-compose.yml   Local Qdrant (development only)
tests/               Automated tests (including tests/test_security_*.py)
data/                Local documents and indexes (git-ignored contents)
.env.example         Template for local configuration
requirements.txt     Pinned dependencies
pytest.ini           Test runner settings
```
