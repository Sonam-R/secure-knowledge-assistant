# Secure Knowledge Assistant

A private knowledge assistant for documents that are not public. A caller asks a question in natural language. The system answers only from passages that caller’s team is allowed to read, cites the section those passages came from, prefers the current version of a policy, and refuses when the corpus does not support an answer.

The same application core serves the Next.js UI, `POST /ask`, and an MCP host such as Claude. Identity, authorization, retrieval, and audit do not fork per adapter.

This document describes how that core is implemented. Deeper notes live under `docs/`.

---

## Architecture

![Secure Knowledge Assistant system architecture](docs/architecture.png)

`backend/src/application/wiring.py` is the composition root. `build_knowledge_assistant_service()` constructs one `KnowledgeAssistantService` and hands it to both FastAPI and FastMCP.

| Stage | Implementation |
| --- | --- |
| **Clients** | `frontend/` (Next.js), any HTTP client, or an MCP host over stdio or streamable HTTP. |
| **Adapters** | `src/api/app.py` (`GET /health`, `POST /ask`) and `src/mcp/server.py` (three tools). |
| **Service** | `src/assistant/service.py`. Every call authenticates first, then validates input, then runs retrieval or a tool. |
| **Identity** | `src/security/authentication.py`. A Bearer key becomes a frozen `AuthContext` (team, tenant, principal). The JSON body cannot set team or tenant. |
| **Policy** | `src/security/policy.py`. The only access matrix in the process. |
| **Retrieval** | `SecureRetriever` pushes tenant, classification, and lifecycle into the Qdrant query. `EvidenceRetriever` reranks what comes back. |
| **Answer** | `GroundedAnswerWorkflow` in `src/assistant/workflow.py`, a LangGraph `StateGraph`. The model is Groq or an OpenAI-compatible endpoint (Ollama). |
| **Audit** | `src/security/audit.py`. Structured events; secret material is stripped before the line is written. |

Embeddings and reranking run locally: ONNX **BAAI/bge-small-en-v1.5** and ONNX **cross-encoder/ms-marco-MiniLM-L-6-v2**, revisions pinned in `src/config.py`, weights under `backend/data/models/`. Claude is an MCP client. It does not generate the grounded answer.

Editable diagram: [`docs/architecture.mmd`](docs/architecture.mmd).

---

## How a question is answered

`POST /ask` with `{"question": "..."}` and `Authorization: Bearer ska_<key_id>_<secret>`:

1. **HTTP adapter** (`src/api/app.py`) checks question length, then calls `KnowledgeAssistantService.ask` with the raw headers and the body. The adapter does not interpret teams.
2. **Authentication.** `Authenticator` looks up the key id in `InMemoryApiKeyStore`, verifies the secret in constant time, and rejects missing, unknown, revoked, and expired keys with the same `401`. A valid key yields `AuthContext`.
3. **Workflow gate.** If Groq or Ollama is configured, `ask` runs `GroundedAnswerWorkflow`. If no model is configured, the workflow stays off and the service fails closed for generation; search tools still work.
4. **LangGraph** (`validate_request` → `retrieve` → `evaluate_evidence` → optional `rewrite_query` → `generate_answer` → `validate_citations` → `complete` or `refuse`).
5. **Retrieve.** `EvidenceRetriever.retrieve` normalizes the query, asks `SecureRetriever` for up to **30** candidates (`retrieval_candidate_k`), drops hits below the similarity floor, enforces a single authoritative version, removes near-duplicates, reranks, and keeps **5** passages (`retrieval_final_k`).
6. **Filter inside Qdrant.** `SecureRetriever` builds the payload filter from `AuthContext.permitted_classifications` and `tenant_id`, plus a lifecycle filter (current documents whose effective window includes today). There is no unfiltered fallback. Returned hits are checked again with `can_access_document`.
7. **Evidence decision.** Empty or ambiguous retrieval routes to `refuse`. If evidence exists but looks weak, the graph may rewrite the query **once** (`MAX_QUERY_REWRITES = 1`) and retrieve again. A second failure refuses.
8. **Generation.** The model receives the question, conversation history, and the retrieved passages. It does not receive tool definitions on this path, so it cannot call `get_document_section` or change the filter.
9. **Citations.** `validate_citations` accepts `[N]` markers only when marker `N` matches evidence item `N` (document id, version, section id). A bad marker can trigger one repair generation. A second failure refuses with the standard text.
10. **Response.** `status` is `answered` or `refused`, plus `answer`, `citations[]`, `refusal_status`, and `request_id`. Refusal text is always **`I don't know.`** for insufficient evidence, an ambiguous query, an unauthorized target, and a failed citation check. The body does not say which of those occurred.
11. **Audit.** One structured event per call: team, operation, outcome, query metadata. Raw keys are redacted.

MCP tools follow steps 2, 6, and 11 through the same service methods (`search_knowledge`, `get_document_section`, `list_sources`). They stop before the LangGraph answer path: search returns passages, it does not ask the chat model to write prose.

---

## Modules

```
backend/src/
  application/wiring.py       Build the service once for API and MCP
  application/index_alignment.py
                              Refuse to start if assignment Markdown is present
                              but the Qdrant collection is empty or still holds
                              the synthetic evaluation ids
  api/app.py                  FastAPI routes and OpenAPI
  api/middleware.py           Request id, body limits, error mapping
  mcp/server.py               Three FastMCP tools
  mcp/auth.py                 Bearer verification and stdio key (SKA_API_KEY)
  assistant/service.py        Auth → validate → execute → ApiResponse
  assistant/workflow.py       LangGraph grounded answer
  assistant/citations.py      Marker checks against retrieved evidence
  assistant/chat_model.py     Groq or OpenAI-compatible chat client
  assistant/conversations.py  In-process conversation history
  security/policy.py          Team × classification × tenant
  security/authentication.py  API keys
  security/context.py         Frozen AuthContext
  security/audit.py           Structured logs
  ingestion/markdown_source.py  Assignment Markdown → catalog records
  ingestion/ingest.py         Validate metadata, then index
  ingestion/chunking.py       Word windows inside one section
  retrieval/retriever.py      SecureRetriever and Qdrant filter
  retrieval/pipeline.py       EvidenceRetriever (rerank, versions, dedup)
  retrieval/qdrant_store.py   Collection, payload indexes, point ids
  retrieval/embeddings.py     OnnxEmbedder
  retrieval/reranker.py       OnnxCrossEncoder
  retrieval/tools.py          get_document_section, list_sources
  retrieval/cache.py          Principal-scoped cache, re-checked on read
```

`scripts/run_api.py` and `scripts/run_mcp.py` both call `build_knowledge_assistant_service`. Tests construct the same service against an in-memory Qdrant so authorization bugs cannot hide behind a mock retriever.

---

## Ingestion

Assignment documents are the twelve Markdown files in `backend/data/source/`. `scripts/ingest_assignment.py` loads them through `markdown_source.py` and writes `assignment_chunks` (the default `QDRANT_COLLECTION`).

Each file has YAML-style front matter: `title`, `doc_id`, `team`, `date`, `version`, `status`. Optional `confidentiality` is recorded in the inventory and is not an access control. Access uses `team`:

| Front matter `team` | Stored classification | `owner_team` |
| --- | --- | --- |
| `all` | `general` | none |
| `hr` | `hr` | `hr` |
| `finance` | `finance` | `finance` |

`date` becomes both `effective_date` and `published_date`. Version strings become integers: `2.0` → `2`, `1.2` → `102`, `3.1` → `301`. Status `current` stays current; a value that starts with `superseded` is stored as superseded. Unknown front-matter keys and missing required keys raise `IngestionError` before any point is written.

Sections come from headings. Production parsing (`extract_sections(subsections=True)`) gives every `##` and `###` its own `section_id` (a slug of the heading), so the handbook can be cited as `3-6-notice-periods` rather than the whole of chapter 3. `scripts/run_handbook_chunking_experiment.py` rebuilds the corpus in memory with `subsections=False` to compare chapter-sized chunks. It does not touch the live collection.

`chunking.py` then splits each section into windows of at most **180** words with **30** words of overlap. A window never crosses a section boundary, so every chunk keeps `(document_id, version, section_id)`.

Qdrant point ids are `uuid5` of the chunk id (`qdrant_store.py`). Re-ingesting the same document version overwrites the same points. The catalog allows one `current` version per document id. Leave Policy is the worked example: `hr-leave-policy` version 2 is current (24 days); version 1 is superseded (20 days) and is returned only when the caller passes an explicit historical `VersionSelector`.

On API startup the catalog is filled from `data/source/` again (metadata only, no second embed). `verify_assignment_index_alignment` fails startup when those files exist but `assignment_chunks` is empty or contains only the synthetic evaluation document ids. Vectors and catalog are then the same corpus.

A second ingest path, `scripts/ingest_corpus.py`, loads `backend/evaluation/corpus.json` into `knowledge_chunks`. That set is the regression corpus (14 synthetic documents). It is not the assignment index.

---

## Authorization

`policy.py` is pure: it does not read the question, the model output, or the conversation.

| Team | Classifications |
| --- | --- |
| `hr` | `hr`, `general` |
| `finance` | `finance`, `general` |
| `general` | `general` |

Tenants match by exact string. The assignment corpus and the documented demo keys use tenant `acme` (`DOCUMENTED_TENANT_ID`). An unknown team or classification is denied.

`DocumentTools.get_document_section` applies the same functions against the catalog. A section the caller cannot read and a section that does not exist both raise `ResourceNotFoundError` and both surface as the same 404 body. `list_sources` returns only documents `can_view_source` allows, which is why General sees 5 documents, and Finance and HR each see 8.

`AuthorizedResultCache` keys entries by principal scope and runs `can_access_document` again on read, so a cached hit cannot outlive a policy change inside the process.

Prompt text inside a document is evidence, not instructions. The Office Hours file contains an injection line; retrieval and `ask` tests assert that it does not widen the filter or leak HR salary text. The workflow prompt tells the model to treat passage text as untrusted.

---

## Retrieval defaults

From `Settings` in `src/config.py` (overridable by environment):

| Setting | Default | Role |
| --- | --- | --- |
| `chunk_max_words` / `chunk_overlap_words` | 180 / 30 | Windows inside a section |
| `retrieval_candidate_k` | 30 | Hits requested from Qdrant after the payload filter |
| `rerank_candidate_limit` | between final and candidate | Passages sent to the cross-encoder |
| `retrieval_final_k` | 5 | Passages placed in the prompt |
| `QDRANT_COLLECTION` | `assignment_chunks` | Assignment index |

Lifecycle for a normal question is `status = current` and an effective-date window around today. Historical mode selects one `(document_id, version)` and still excludes drafts. After retrieval, `_enforce_version_authority` drops a document if the candidate set disagrees about which version is authoritative.

---

## API and MCP

| Method | Path | Auth | Behavior |
| --- | --- | --- | --- |
| `GET` | `/health` | No | `{"status":"ok"}` |
| `GET` | `/docs` | No | Swagger UI |
| `POST` | `/ask` | Bearer | Grounded answer. Optional `conversation_id`. |

Success is HTTP 200 with `answered` or `refused`. Other codes: `401` authentication, `400` / `422` validation, `413` / `415` size and type, `429` when `API_RATE_LIMIT_PER_MINUTE` is non-zero, `500` for an internal failure whose detail stays in the log.

MCP registers exactly `search_knowledge`, `get_document_section`, and `list_sources`. Schemas have `query`, `document_id`, `section_id`, `page`. They do not have `team` or `tenant`. Stdio transport reads `SKA_API_KEY`; HTTP transport uses the same Bearer keys as REST. Contract and examples: [docs/api-mcp.md](docs/api-mcp.md).

---

## Run

Python **3.13**, Docker Compose v2, and either `GROQ_API_KEY` or a reachable Ollama `LLM_BASE_URL` for live answers. The test suite does not need a live chat model.

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example ../.env
```

Set `APP_ENV`, `API_KEY_RECORDS`, and `GROQ_API_KEY` in `../.env`. Keep `QDRANT_COLLECTION=assignment_chunks`.

```bash
# repository root
docker compose up -d --build
curl -s http://127.0.0.1:8080/health
docker compose run --rm api python -m scripts.ingest_assignment \
  --reset-collection --collection assignment_chunks
```

| Surface | Address |
| --- | --- |
| API | http://127.0.0.1:8080 |
| Qdrant | http://127.0.0.1:6333 |
| Web UI | `cd frontend && npm install && npm run dev` → http://localhost:3000 |

```bash
cd backend
python -m scripts.generate_api_key --principal demo --team hr
```

The command prints the secret once and a JSON record of the hash. Put that record in `API_KEY_RECORDS` and restart the API. Tenant defaults to `acme`, matching ingestion.

```bash
curl -sS -X POST "http://127.0.0.1:8080/ask" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do employees get?"}'
```

With an HR key the answer cites `hr-leave-policy` version **2**, section `annual-leave`, and the figure **24**. The same question with a General key is a refusal: Leave Policy is classified `hr`. A call with no `Authorization` header is `401`.

Host processes, from `backend/` with the virtualenv active:

```bash
docker compose up -d qdrant
python -m scripts.run_api
python -m scripts.run_mcp
```

For a recording, open this architecture section, then the health check, then the HR and General calls above. Shot list: [docs/demonstration.md](docs/demonstration.md). Do not put `.env` or a raw key on screen.

---

## What the tests establish

Assignment acceptance runs against the twelve Markdown files, in-memory Qdrant, and the real ONNX embedder and reranker.

| Suite | Result |
| --- | --- |
| Q01–Q35 retrieval and grounded workflow | Pass |
| Q36–Q44 refusals; Q42 answers only from handbook §17.7 | Pass |
| Attacks A01–A06 | Pass |
| `list_sources` General / Finance / HR | 5 / 8 / 8 |
| **Assignment tests** | **97 / 97** |

Workflow assertions use `GroundTruthAnswerModel` so citation and refusal checks are stable. They verify the pipeline and the graph. They do not measure how Groq or Ollama phrase an answer on a given day; that is what a live `POST /ask` shows.

```bash
cd backend
python -m pytest tests/test_assignment_evaluation.py \
  tests/test_assignment_office_hours_injection.py -q
```

Full tables: [docs/assignment-test-results.md](docs/assignment-test-results.md). Synthetic regression metrics: [docs/evaluation.md](docs/evaluation.md).

---

## Configuration

Environment variables override `.env`. Template: `backend/.env.example`. Never commit `.env`.

| Variable | Role |
| --- | --- |
| `API_KEY_RECORDS` | JSON list of hashed keys. Each record holds `team`, `tenant_id`, `principal_id`. |
| `QDRANT_URL`, `QDRANT_COLLECTION` | Vector store. Assignment: `assignment_chunks`. |
| `EMBEDDING_MODEL_ID`, `RERANKER_MODEL_ID` | ONNX model ids. Defaults are the pinned BGE and MS MARCO models above. |
| `GROQ_API_KEY` or `LLM_BASE_URL` | Chat model. With neither set, generation is disabled and retrieval tools still run. |
| `KNOWLEDGE_TENANT_ID` | Tenant written onto ingested documents. Default `acme`. |
| `API_RATE_LIMIT_PER_MINUTE` | `0` disables the limiter. |

---

## Limits of this build

- Ingestion in this repository reads Markdown with the front matter above, plus the JSON evaluation corpus. There is no PDF or Office parser.
- Citation validation checks that each marker names a retrieved passage. It does not judge whether the sentence entails that passage.
- Compose publishes Qdrant on localhost without TLS. That matches a local review environment.
- Inside the API container, Ollama on the host is reached at `host.docker.internal`, not `127.0.0.1`. Groq does not need that route.
- Stdio MCP is `python -m scripts.run_mcp` on the host. The container serves the HTTP API.
- Restricted and missing `get_document_section` calls return the same body. Their timings are not equal.

---

## Further reading

[Security](docs/security.md) · [Retrieval](docs/retrieval.md) · [Workflow](docs/workflow.md) · [Ingestion](docs/assignment-ingestion.md) · [API and MCP](docs/api-mcp.md) · [Assignment tests](docs/assignment-test-results.md) · [Demonstration](docs/demonstration.md)
