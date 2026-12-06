# Smoke Test Report

**Date:** 2026-12-06  
**Branch:** `cursor/docker-docs-demo`  
**Environment:** macOS, Docker Compose, Python 3.13 (`.venv`)

| Check | Status | Notes |
| --- | --- | --- |
| `docker compose config` | **PASS** | Valid compose file; services `qdrant` and `api` on network `ska`. |
| `docker compose build api` | **PASS** | Multi-stage `python:3.13-slim-bookworm` image `secure-knowledge-assistant:local`. |
| `docker compose up -d` | **PASS** | Qdrant healthy via TCP check; API starts after `depends_on` condition. |
| `GET /health` | **PASS** | `{"status":"ok","service":"Secure Knowledge Assistant"}` without authentication. |
| Authentication rejects missing/invalid key | **PASS** | `POST /ask` without `Authorization` → `401`; invalid Bearer → `401`. |
| `scripts.ingest_corpus` in container | **PASS** | 14 documents → collection `knowledge_chunks`, 39 vector points. |
| Vector persistence (Qdrant volume) | **PASS** | Data under `data/vector_store/qdrant` (pre-existing dev volume reused). |
| `python -m pytest` | **PASS** | **705 passed**, 1 skipped, in ~511s (Qdrant server tests included). |
| Live `POST /ask` with grounded LLM via Docker | **NOT RUN** | Requires reviewer `API_KEY_RECORDS` + `GROQ_API_KEY` (or Ollama) in `.env`; empty/mismatched keys correctly return `401`. |
| `run_retrieval_eval` / `run_answer_eval` re-run | **NOT RUN** | Committed `evaluation/results.json` and `evaluation/answer_results.json` reflect last verified local runs (see README). |

## Automated test summary

```
705 passed, 1 skipped, 2 warnings in 511.32s
```

Skipped test: Qdrant server parametrization when server unreachable (not applicable while Compose Qdrant was running).

## Security notes

- `.env` is excluded from the Docker **build context** (`.dockerignore`); it is only loaded at **runtime** via Compose `env_file`.
- Do not commit `.env` or paste secrets into documentation, logs, or this report.

## Reviewer quick path

```bash
cp .env.example .env
# Set APP_ENV=development, API_KEY_RECORDS, GROQ_API_KEY
python -m scripts.generate_api_key --principal demo --team general --tenant acme
docker compose up -d --build
docker compose run --rm api python -m scripts.ingest_corpus
docker compose up -d api
curl -s http://127.0.0.1:8080/health
curl -sS -X POST http://127.0.0.1:8080/ask \
  -H "Authorization: Bearer <your-key>" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do employees get?"}'
```