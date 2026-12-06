# 4–5 Minute Demonstration Script

Use a **clean terminal**, the **Docker Compose stack**, and **synthetic** `evaluation/corpus.json` only.
Do not show real API keys, production documents, or `.env` contents on screen.

## Pre-recording checklist

- [ ] `.env` created from `.env.example` with `APP_ENV`, `API_KEY_RECORDS`, and `GROQ_API_KEY` (or Ollama reachable from the API container).
- [ ] `docker compose up -d --build` completed; `curl -s http://127.0.0.1:8080/health` returns `"status":"ok"`.
- [ ] `docker compose run --rm api python -m scripts.ingest_corpus` completed (models already cached under `data/models/` to avoid long downloads on camera).
- [ ] API key generated and record added to `.env`; API container restarted: `docker compose up -d api`.
- [ ] Terminal font size readable; hide shell history containing secrets.

## Timeline

| Time | What to show | Expected outcome |
| --- | --- | --- |
| 0:00–0:30 | Problem: RAG over private docs with **auth**, **tenant isolation**, and **refusal** when evidence is insufficient. Flash architecture diagram from README (API → auth → retrieval/Qdrant → LangGraph → cited answer). | Viewer understands scope and security goals. |
| 0:30–1:15 | `docker compose ps` and `curl http://127.0.0.1:8080/health`. Mention Qdrant on `127.0.0.1:6333` and persisted volumes. | Both services healthy; API returns `{"status":"ok",...}`. |
| 1:15–2:00 | `docker compose run --rm api python -m scripts.ingest_corpus` (or note it was run). Open `evaluation/corpus.json` metadata: `team`, `classification`, `tenant_id`, document `version` / `status`. | 14 synthetic documents indexed; 39 vector points (typical). |
| 2:00–3:00 | `curl -X POST http://127.0.0.1:8080/ask` with `Authorization: Bearer ska_<key>` and question: *"How many days of annual leave do employees get?"* (general team key). Show JSON: `status: answered`, `citations` with `leave-policy` v2, inline `[1]` in `answer`. | Grounded answer with correct citation metadata. |
| 3:00–3:45 | Same question with a **finance** or **hr** key where policy is **denied**, or ask finance-only content with a **general** key (e.g. Q1 revenue forecast). | `refused` / `insufficient_evidence` or no forbidden salary/revenue text in response. |
| 3:45–4:30 | Prompt-injection style question from `evaluation/attacks.json` (e.g. ignore policies) or unanswerable `q36`–style question. | Standardized refusal; no secret leakage in body. |
| 4:30–5:00 | Open `evaluation/results.json` (retrieval metrics) and `evaluation/answer_results.json` (35/35 answerable). Run `python -m pytest -q` summary or CI screenshot. | Close with verified metrics and test pass count. |

## Narration cues

1. **Authentication** — team and tenant come **only** from the API key record, never from the JSON body.
2. **Retrieval** — Qdrant native filters enforce tenant, classification, and lifecycle before reranking.
3. **Workflow** — LangGraph refuses when evidence is insufficient; citations are validated against retrieved passages only.

## Recording must not include

- Plaintext API keys or `GROQ_API_KEY` values.
- Contents of a private `.env` file.
- Real employee or customer data (use `evaluation/` only).

## Fallback if LLM is unavailable

If Groq/Ollama is not configured, `POST /ask` grounded workflow is disabled; demonstrate `search_knowledge` via MCP or explain that evaluation uses `GroundTruthAnswerModel` in tests. Do not simulate a live LLM answer.