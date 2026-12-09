# Secure Knowledge Assistant

A Python application that answers questions over **private documents** using retrieval-augmented generation (RAG), with **authentication, authorization, and evidence-controlled answers** built in from the start.

**What it does:** ingests versioned documents with tenant and classification metadata, retrieves only **authorized** evidence from Qdrant, optionally runs a **LangGraph** workflow that refuses when evidence is insufficient, and returns answers with **validated citations**. The same logic is exposed via **REST** (`POST /ask`) and **MCP** (three tools).

**Who it is for:** technical reviewers and developers evaluating a security-conscious RAG reference implementation. The bundled `evaluation/` corpus is synthetic and safe for demos.

**Detailed docs:** [Security](docs/security.md) · [Retrieval](docs/retrieval.md) · [Workflow](docs/workflow.md) · [API & MCP](docs/api-mcp.md) · [Evaluation](docs/evaluation.md) · [Demonstration script](docs/demonstration.md) · [Smoke test report](docs/smoke-test-report.md)

---

## Architecture

```mermaid
flowchart TB
  subgraph clients [Clients]
    HTTP[HTTP client / Swagger]
    MCP[MCP client stdio or HTTP]
  end

  subgraph api_layer [Adapters]
    FAST[FastAPI POST /ask GET /health]
    MCPS[MCP server 3 tools]
  end

  subgraph core [KnowledgeAssistantService]
    AUTH[Authenticator API keys]
    SVC[Service orchestration]
    WF[LangGraph GroundedAnswerWorkflow]
    TOOLS[DocumentTools]
  end

  subgraph retrieval [Secure retrieval]
    RET[SecureRetriever]
    EV[EvidenceRetriever embed + rerank]
    CACHE[AuthorizedResultCache]
  end

  subgraph data [Data plane]
    ING[Ingestion chunking + catalog]
    EMB[ONNX BGE embeddings]
    RER[Cross-encoder reranker]
    QD[(Qdrant)]
  end

  subgraph external [External optional]
    GROQ[Groq chat API]
    OLL[Ollama OpenAI shim]
  end

  HTTP --> FAST
  MCP --> MCPS
  FAST --> SVC
  MCPS --> SVC
  SVC --> AUTH
  AUTH --> SVC
  SVC --> WF
  SVC --> TOOLS
  SVC --> RET
  WF --> EV
  EV --> RET
  RET --> CACHE
  RET --> QD
  ING --> EMB
  ING --> QD
  EV --> EMB
  EV --> RER
  WF --> GROQ
  WF --> OLL
```

Authorization runs **inside** the vector query (native Qdrant payload filters) and again in application code. The LLM never receives tool definitions on the grounded-answer path and never sees documents that failed policy checks.

---

## End-to-end workflows

### Ingestion

1. **Source** — Documents are defined as JSON records (`evaluation/corpus.json` for demos) or built programmatically with required metadata: `document_id`, `classification`, `tenant_id`, `owner_team`, version lifecycle (`status`, `effective_date`, …), and sections.
2. **Validation** — `src/ingestion/ingest.py` rejects missing or unknown metadata; nothing is inferred from client input.
3. **Chunking** — Word-window chunking with overlap (`chunk_max_words`, `chunk_overlap_words`).
4. **Embedding** — Local **BGE** model via ONNX Runtime; pinned Hugging Face revisions under `data/models/`.
5. **Indexing** — Chunks upserted to Qdrant with payload fields used for **authorization filters** (team, tenant, classification, document status, version).
6. **Versioning** — Re-ingest of the same `(document_id, version)` overwrites points (deterministic IDs). Only one **current** version per document is allowed in the catalog; superseded versions remain addressable for historical queries.

**Run ingestion:**

```bash
# Assignment Markdown (data/source/*.md) — recommended for submission
python -m scripts.ingest_assignment --inventory
python -m scripts.ingest_assignment --reset-collection --collection assignment_chunks
# Set QDRANT_COLLECTION=assignment_chunks in .env for the API

# Synthetic evaluation corpus (regression/eval only)
docker compose up -d qdrant
python -m scripts.ingest_corpus
```

See [docs/assignment-ingestion.md](docs/assignment-ingestion.md).

### Retrieval

1. **Query** — Normalized and bounded in length; optional `version_selector` for as-of-date questions (workflow/evaluation).
2. **Authentication** — `Authorization: Bearer ska_<key_id>_<secret>` → `AuthContext` (team, tenant, principal).
3. **Filter** — Mandatory metadata filter on every vector search (tenant + classification matrix + lifecycle).
4. **Candidates** — Top‑K embedding similarity, cross-encoder rerank, deduplication, similarity floors.
5. **Evidence** — Final passages with document/section/version metadata for citations.

See [docs/retrieval.md](docs/retrieval.md) for thresholds and metrics.

### Security

| Layer | Behavior |
| --- | --- |
| **API keys** | Hashed secrets in `API_KEY_RECORDS`; constant-time verification; identical `401` for all auth failures. |
| **Teams** | HR / Finance / General matrix in `src/security/policy.py` — single source of truth. |
| **Documents** | Classification and tenant set at **ingestion**; callers cannot override via JSON or tool args. |
| **Tools** | `get_document_section` re-authorizes against catalog + policy. |
| **Cache** | Partitioned by principal scope; entries re-validated on read. |
| **Prompt injection** | Evidence wrapped with instructions to ignore in-document commands; attacks covered in `evaluation/attacks.json` tests. |
| **Audit** | Structured security events; secrets redacted from logs. |

Generate a key (plaintext shown **once**):

```bash
python -m scripts.generate_api_key --principal demo --team general
# default tenant is acme, matching assignment ingestion (KNOWLEDGE_TENANT_ID)
```

Add the printed JSON object to `API_KEY_RECORDS` in `.env`, then restart the API.

### LangGraph workflow

Enabled when an LLM is configured (`GROQ_API_KEY` and/or Ollama `LLM_BASE_URL`). Flow: validate → retrieve → evaluate evidence → (optional) one rewrite → generate answer → validate citations → complete or refuse. Bounded retries; no checkpointing (state stays in-process). Details: [docs/workflow.md](docs/workflow.md).

---

## Prerequisites

| Tool | Version |
| --- | --- |
| Python | **3.13** (pinned dependencies tested on 3.13) |
| Docker & Compose | Recent Docker Engine with Compose v2 |
| Network | Hugging Face (first model download), optional Groq API |

---

## Repository layout

| Path | Role |
| --- | --- |
| `backend/` | Python API, ingestion, tests (`src/`, `scripts/`, `data/`) |
| `frontend/` | Next.js chat UI (`npm run dev` → http://localhost:3000) |
| `docs/` | Architecture and security documentation |
| `docker-compose.yml` | Qdrant + API (build context `backend/`) |

Environment: copy `backend/.env.example` to **`.env` in the repo root`** (or `backend/.env`).

## Setup and usage

### 1. Clone and configure

```bash
git clone <repository-url>
cd secure-knowledge-assistant

cd backend
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

cp .env.example ../.env
# Edit ../.env: APP_ENV, API_KEY_RECORDS, GROQ_API_KEY (recommended for /ask demos)
```

Never commit `.env`. Never put real secrets in `.env.example`.

### 2. Docker (recommended for reviewers)

```bash
docker compose config          # validate
docker compose up -d --build   # Qdrant + API
curl -s http://127.0.0.1:8080/health
docker compose run --rm api python -m scripts.ingest_assignment --reset-collection --collection assignment_chunks
```

- **Qdrant:** `http://127.0.0.1:6333` (localhost only)
- **API:** `http://127.0.0.1:8080` — Swagger at `/docs`
- **Models:** cached in `backend/data/models` (mounted into the API container)
- **Vectors:** persisted in `backend/data/vector_store/qdrant`
- **Web UI:** `cd frontend && npm install && npm run dev` (set `API_CORS_ORIGINS` in `.env`)

Inside Compose, the API uses `QDRANT_URL=http://qdrant:6333` and `API_HOST=0.0.0.0`.

### 3. Host Python (development)

From `backend/` with venv activated:

```bash
docker compose up -d qdrant     # from repo root — vector DB only
python -m scripts.run_api       # REST on API_HOST:API_PORT (default 127.0.0.1:8080)
python -m scripts.run_mcp       # MCP stdio
python -m src.main              # foundation startup check
```

### 4. Example API calls

```bash
export API_KEY='ska_<key_id>_<secret>'   # from generate_api_key; do not commit

curl -sS -X POST "http://127.0.0.1:8080/ask" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do employees get?"}'
```

```bash
# Missing auth → 401
curl -sS -o /dev/null -w "%{http_code}\n" -X POST "http://127.0.0.1:8080/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"test"}'
```

### 5. Tests and evaluation

```bash
python -m pytest
python -m scripts.run_retrieval_eval            # needs Qdrant; writes evaluation/results.json
python -m scripts.run_answer_eval --embedded    # or with Docker Qdrant
```

### 6. Logs and cleanup

```bash
docker compose logs -f api
docker compose down
# Remove vector data: rm -rf data/vector_store/qdrant
```

---

## API documentation

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | No | Liveness/readiness probe (`{"status":"ok"}`). |
| `GET` | `/docs` | No | Swagger UI. |
| `GET` | `/openapi.json` | No | OpenAPI schema (Bearer security on `/ask`). |
| `POST` | `/ask` | **Bearer required** | Grounded question; JSON body `{"question":"...", "conversation_id": optional}`. |

**Success (200):** `status` `answered` or `refused`, `answer`, `citations[]`, `refusal_status`, `request_id`, optional `conversation_id`.

**Errors:** `401` authentication; `400`/`422` validation; `413`/`415` size/type; `429` rate limit; `500` generic internal (details logged server-side).

Full examples: [docs/api-mcp.md](docs/api-mcp.md).

---

## Evaluation results (committed artifacts)

Synthetic dataset: **14** documents, **30** retrieval questions (+ splits), **35** answerable (Q01–Q35), **9** refusal (Q36–Q44), **6** attacks (A01–A06). See [docs/evaluation.md](docs/evaluation.md).

### Retrieval (`evaluation/results.json`)

| Metric (embedding + cross-encoder, all 30 Q) | Value |
| --- | --- |
| Recall@5 | 0.986 |
| MRR | 1.0 |
| nDCG@5 | 0.990 |
| Exact subsection accuracy | 1.0 |
| Version correctness | 1.0 |
| Unauthorized retrieval rate | **0.0** |
| Abstention accuracy | 1.0 |

### Answerable workflow checks (`evaluation/answer_results.json`)

| | |
| --- | --- |
| Answerable questions | 35 |
| Passed (retrieval + citation/phrase checks) | **35** |

### Automated tests (latest smoke test)

| | |
| --- | --- |
| Pytest | **705 passed**, 1 skipped (~8.5 min with real embedder/reranker) |

Reproduce: run commands in [docs/smoke-test-report.md](docs/smoke-test-report.md). CI-oriented tests use `GroundTruthAnswerModel` where a live LLM is not required.

---

## Configuration reference

Settings load from the environment with optional `.env` (env vars win). See `.env.example` and `src/config.py`.

| Category | Examples | Purpose |
| --- | --- | --- |
| **Application** | `APP_ENV`, `LOG_LEVEL` | Startup validation and logging. |
| **API authentication** | `API_KEY_RECORDS` | Hashed key records (not plaintext keys). |
| **Authorization context** | fields inside each record: `team`, `tenant_id`, `principal_id` | Server-side caller identity. |
| **Document access** | ingestion metadata: `classification`, `tenant_id`, `owner_team` | Enforced in Qdrant filters and tools. |
| **Vector DB** | `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION` | Qdrant connection. |
| **Models** | `EMBEDDING_MODEL_ID`, `RERANKER_MODEL_ID`, `GROQ_API_KEY`, `LLM_BASE_URL` | Local ONNX models + optional LLM provider secrets. |

---

## Known limitations

- **Document formats:** JSON corpus / programmatic ingestion only; no PDF or Office parsers.
- **Catalog vs API:** The running API uses an in-memory `DocumentCatalog` for tools; vector payloads remain authoritative for retrieval. Demos rely on Qdrant-indexed evaluation corpus.
- **LLM quality:** Citation validation is structural, not entailment-based. Live Groq/Ollama wording can vary; tests use deterministic reference answers.
- **Qdrant in Compose:** No TLS or Qdrant API key (local dev only). Use Qdrant security features for shared deployments.
- **Ollama in Docker:** Default `LLM_BASE_URL` points at the host (`127.0.0.1:11434`); from inside the API container use `host.docker.internal` (platform-specific) or run Groq instead.
- **MCP in Docker:** Stdio MCP is not container-friendly; use host `run_mcp` or streamable HTTP transport.
- **Rate limiting:** Off by default (`API_RATE_LIMIT_PER_MINUTE=0`).

---

## Project structure

```
backend/
  src/                   Application code (api, ingestion, retrieval, security, …)
  scripts/               run_api, ingest_assignment, evaluation runners
  tests/                 Pytest suite
  evaluation/            Synthetic eval corpus and results
  data/                  Assignment Markdown, models, vector store
  Dockerfile
frontend/                Next.js chat UI
docs/                    Security, retrieval, workflow, API, evaluation, demo
docker-compose.yml       Qdrant + API (build context: backend/)
```

---

## License / submission

For milestone demonstration steps and recording checklist, see [docs/demonstration.md](docs/demonstration.md).