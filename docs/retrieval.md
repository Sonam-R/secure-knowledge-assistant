# Retrieval and Reranking

This milestone adds semantic retrieval, authorization-filtered vector search, cross-encoder
reranking, document versioning and a measured evaluation on top of the existing security boundary
(see [security.md](security.md)). Nothing here replaces the authentication or authorization logic:
`src/security/policy.py` is still the single source of truth.

## 1. Architecture

```
question ─► Authenticator ─► AuthContext (team + tenant from the stored key, never from the request)
                                │
                                ▼
EvidenceRetriever (src/retrieval/pipeline.py)
  1. validate + normalize query; ambiguous? ─► AMBIGUOUS_QUERY, nothing is searched
  2. SecureRetriever ─► QdrantVectorStore.search
       embed query (BGE) ─► Qdrant search with a NATIVE filter:
         classification ∈ permitted  AND  tenant == caller's  AND  lifecycle (status, dates, version)
       every returned row is re-verified (classification, tenant, lifecycle); any violation raises
       InternalSecurityError ─► fail closed, no unfiltered fallback
  3. embedding-similarity floor (min_similarity)
  4. version authority: exactly one current version per document, else the document is excluded
     and reported as a conflict (optionally cross-checked against the catalog)
  5. near-duplicate removal (word 3-shingle Jaccard, deterministic), capped to rerank_candidate_limit
  6. cross-encoder rerank (ms-marco-MiniLM-L-6-v2) ─► rerank-score floor (rerank_min_score) ─► final_k
       reranker failure ─► documented fallback (section 5)
  7. Evidence(document_id, version, status, section_id, chunk_id, ..., similarity_score, rerank_score)
```

Authorization happens inside step 2, before ranking, so unauthorized chunks never reach the
similarity floor, the reranker, the model prompt, the cache or the response.

| Module | Responsibility |
| --- | --- |
| `src/retrieval/pipeline.py` | `EvidenceRetriever`, version selectors, thresholds, dedup, fallback, outcomes |
| `src/retrieval/qdrant_store.py` | Qdrant `VectorStore` implementation; native filter translation; payload indexes |
| `src/retrieval/vector_store.py` | Backend-neutral `VectorStore` protocol, filter types, in-memory test double |
| `src/retrieval/embeddings.py` | `OnnxEmbedder` (BGE), shared preprocessing, dimension and error handling |
| `src/retrieval/reranker.py` | `OnnxCrossEncoder` (raw logits) |
| `src/retrieval/onnx_models.py` | Pinned-revision model download and ONNX inference |
| `src/retrieval/factory.py` | Builds clients, embedder, reranker, store and pipeline from `Settings` |
| `src/retrieval/evaluation.py` | Metrics and the evaluation harness |
| `src/ingestion/models.py` | `DocumentRecord`, lifecycle `DocumentStatus`, version-aware `DocumentCatalog` |
| `src/ingestion/ingest.py` | Metadata validation, chunk indexing, publish/supersede/delete transitions |
| `src/ingestion/chunking.py` | Word-window chunking with overlap |

Business logic depends only on the `VectorStore` protocol (`add_sections`, `remove_document`,
`update_document_status`, `search`); only `qdrant_store.py` imports `qdrant_client`.

## 2. Running it

```bash
python -m pip install -r requirements.txt
docker compose up -d qdrant                  # Qdrant 1.20.0 on 127.0.0.1:6333
python -m scripts.run_retrieval_eval         # real models + Docker Qdrant, writes evaluation/results.json
python -m scripts.run_retrieval_eval --embedded   # same, with embedded Qdrant (no Docker)
python -m scripts.run_answer_eval --embedded # Q01–Q35 grounded-answer report (see evaluation.md)
python -m pytest                             # tests run against BOTH embedded and the Docker server
```

Answer-level evaluation (ground truth phrases, citations, refusals, attacks) is documented in
[evaluation.md](evaluation.md).

Models are downloaded on first use at pinned revisions into `data/models/` (git-ignored). If the
Docker server is not running, tests parameterised on the server backend are skipped, not faked.
Set `QDRANT_TEST_URL` to point the tests at a different server.

`docker-compose.yml` is for **local development only**: it binds to `127.0.0.1`, enables no API key
and no TLS. A shared or production deployment must enable Qdrant's API key and TLS and set
`QDRANT_API_KEY` / an `https://` `QDRANT_URL`.

## 3. Models

| Role | Model | Notes |
| --- | --- | --- |
| Embedding | `BAAI/bge-small-en-v1.5` | 384 dimensions, CLS pooling, L2-normalized. No query prefix: documents and queries share one preprocessing path (NFKC, control characters removed, whitespace collapsed). |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Outputs a raw relevance logit, **not** a probability and **not** comparable to cosine similarity. |

Both run locally through ONNX Runtime plus `tokenizers`. Dimension is validated when the model
loads and again for every vector; the collection stores its dimension and distance and refuses to
start against a mismatching collection. Chunks record which embedding model produced them
(`embedding_models_in_use`). Empty input, invalid/NaN vectors, missing model files and inference
errors raise typed errors (`EmbeddingError`, `RerankerError`, `ModelLoadError`) and the pipeline
fails closed.

## 4. Versioning

Each document has `document_id`, `version`, `status`, `effective_date`, `published_date`, optional
`expires_date`, `tenant_id`, `owner_team` and `classification`.

| Status | Returned for a "current" query | Returned for an explicit historical query |
| --- | --- | --- |
| `current` and in force (`effective <= today < expires`) | yes | only if it is the named version |
| `superseded` | no | yes, only the named `(document_id, version)` |
| `draft` | no | no |
| `deleted` | no | no |
| `current` but expired or not yet effective | no | no |
| `unversioned` (legacy, no metadata) | no (never authoritative) | no |

* **One current version.** Ingestion rejects a second `current` version of a document.
  `publish_version` supersedes the old current version first. If a corrupt index nevertheless has
  two current versions, the pipeline returns *neither* and reports the document in
  `RetrievalResult.version_conflicts` rather than picking one.
* **Conflict with the catalog.** When a catalog is supplied, a chunk whose indexed status disagrees
  with the catalog is treated as a conflict and excluded.
* **Historical queries** require an explicit `VersionSelector(HISTORICAL, document_id, version)`.
  They still go through the same authorization, tenant and draft/deleted filters.
* **Missing or conflicting metadata** (version without status, bad dates, `expires <= effective`,
  unknown fields, bad tenant slug) is rejected at ingestion; nothing is guessed.
* Dates are stored as integer ordinals in the payload so Qdrant can range-filter them natively.

## 5. Thresholds and fallback

| Setting | Default | Meaning |
| --- | --- | --- |
| `RETRIEVAL_CANDIDATE_K` | 30 | Candidates fetched from the vector store |
| `RERANK_CANDIDATE_LIMIT` | 20 | Candidates sent to the cross-encoder |
| `RETRIEVAL_FINAL_K` | 5 | Evidence items returned |
| `RETRIEVAL_MIN_SIMILARITY` | 0.35 | Cosine floor (embedding score) |
| `RERANK_MIN_SCORE` | 0.0 | Cross-encoder logit floor (a different scale) |
| `RERANK_FALLBACK` | `embedding` | `embedding` or `fail` when the reranker is unavailable |
| `RERANK_FALLBACK_MIN_SIMILARITY` | 0.55 | Stricter cosine floor used only in fallback |
| `NEAR_DUPLICATE_THRESHOLD` | 0.9 | Word-shingle Jaccard above which chunks are duplicates |

`final_k <= rerank_candidate_limit <= candidate_k` is enforced at startup. Similarity and rerank
scores are separate fields on `Evidence` and are never compared or mixed.

If the reranker raises or returns the wrong number of scores:
* `embedding` — results are ordered by similarity, filtered by the **stricter** fallback floor,
  flagged `ranking_method = embedding_fallback`, and `rerank_score` is `None`. Authorization,
  tenant, lifecycle and version checks have already run and are not repeated or skipped.
* `fail` — the request fails closed with `InternalSecurityError`.

Defaults were set **before** looking at evaluation data. A threshold sweep on the tune split was
flat (every grid point scored identically on 15 questions), so it gave no basis for changing them
and they were deliberately not changed. The thresholds are therefore reasoned, not data-tuned.

## 6. Evidence and outcomes

Every `Evidence` carries `document_id`, `version`, `status`, `section_id`, `chunk_id`, title, source
name, classification, text and both scores. Chunk IDs are `{document_id}:v{version}:{section_id}:{index}`,
and Qdrant point IDs are derived from them (uuid5), so re-ingesting is idempotent.
Outcomes: `evidence_found`, `insufficient_evidence`, `ambiguous_query`. The service returns the
outcome as `retrieval_outcome` and lists `version` and `section_id` in `sources`.
Ambiguity detection is a crude deterministic heuristic (no content words, or a single very short
token); it is not a language-understanding component.

## 7. Evaluation

**The dataset is synthetic.** The assignment's own documents and questions are not in this
repository, so `evaluation/corpus.json` (14 documents, 39 chunks) and `evaluation/questions.json`
(30 questions, 15 `tune` / 15 `test`) were written for this project. They cover: current vs
superseded vs draft vs expired versions, explicit historical queries, cross-team and cross-tenant
callers, insufficient evidence, ambiguous queries, similar-but-wrong documents and multi-section
answers. Results below describe this small corpus only; they are not evidence of performance on
real documents.

Reproduce: `python -m scripts.run_retrieval_eval` (real models, Docker Qdrant, fixed as-of date
2026-03-01). Output is written to `evaluation/results.json`. K = 5. Numbers below are from that
run (all 30 questions); the two variants differ **only** in the reranker (the baseline forces the
embedding fallback with the fallback floor equal to `min_similarity`).

| Metric | Embedding only | Embedding + cross-encoder |
| --- | --- | --- |
| Recall@5 | 1.000 | 0.986 |
| Precision@5 (hits / 5) | 0.233 | 0.225 |
| Precision of returned items | 0.271 | 0.906 |
| MRR | 0.958 | 1.000 |
| NDCG@5 | 0.963 | 0.990 |
| Exact subsection accuracy (top-1) | 0.917 | 1.000 |
| Version correctness | 1.000 | 1.000 |
| Unauthorized retrieval rate | 0.000 | 0.000 |
| Abstention accuracy | 0.167 | 1.000 |
| False abstention rate | 0.000 | 0.000 |

How to read it honestly:
* Precision@5 is low for both because most questions have only one or two relevant sections; the
  "returned items" row is the more informative precision figure.
* Reranking improved ordering (MRR, top-1, NDCG) and returned far fewer irrelevant items, and it
  slightly **reduced** recall: one of the three relevant sections for one multi-section question
  was dropped (Recall 1.000 -> 0.986).
* The abstention gain is partly a threshold effect: the baseline at the default cosine floor
  almost never abstains, and a baseline with a higher floor would also abstain. The cross-encoder
  is what makes abstention work *at the default settings* without a hand-picked cosine value.
* With 15 questions per split there is no statistical power. No claim of significance is made.
* Unauthorized rate is judged from corpus metadata through the central policy, independent of the
  retrieval path. Version correctness is 1.000 for both variants because the lifecycle filter
  runs before ranking in both.

## 8. Tests

`tests/test_retrieval_components.py` (embedder, reranker, chunking, filters, Qdrant behavior,
config), `tests/test_retrieval_pipeline.py` (versions, authorization, tenants, thresholds,
fallback, dedup, ambiguity, failures, service integration), `tests/test_retrieval_versions.py`
(version-aware tools, lifecycle transitions, metadata validation) and
`tests/test_retrieval_evaluation.py` (metric definitions with hand-computed values, dataset
integrity, a real evaluation run with safety invariants and loose regression floors). Backend
fixtures run each store test against embedded Qdrant **and** the Docker server.

## 9. Decisions that differ from, or extend, the earlier implementation

* **ONNX Runtime instead of `sentence-transformers`.** PyTorch publishes no wheel for this
  platform (Intel macOS, Python 3.13). The *same two pinned models* run through ONNX Runtime. The
  embeddings were not numerically compared against a `sentence-transformers` run.
* **Questionnaire answers vs written decisions.** The form answers (OpenAI, Chroma) conflicted with
  the written decisions (BGE, Qdrant); the written decisions were followed.
* **Tenants were added.** The earlier milestone had teams only. `tenant_id` comes from the stored
  API-key record, defaults to `default`, and is part of every filter and cache scope.
* **Catalog keyed by `(document_id, version)`.** Unversioned lookups still work for legacy
  records; with versions, an unversioned lookup resolves to the single current version or nothing.
* **Backward-compatible contract changes.** `get_document_section(..., version=None)`,
  `VectorStore.remove_document(document_id, version=None)`, `ContextPassage.version` and
  `list_sources` (now only in-force documents) gained optional behavior; the earlier 195 tests
  pass; the only edits to them are two cache tests in `tests/test_security_isolation.py` that now
  build their key with `section_cache_key()` because the key gained a version element.
* **The earlier keyword path still exists.** The service uses `EvidenceRetriever` only when one is
  supplied, so nothing is forced onto the new path.

## 10. Known limitations and risks

* Synthetic evaluation corpus; the real assignment data was unavailable.
* Catalog, API-key store and conversations are in memory. The Qdrant payload is the system of
  record for retrieval; a restart loses the catalog cross-check (it is optional).
* Thresholds are reasoned defaults, not data-tuned (the tune-split sweep was flat).
* Qdrant payload indexes are created but have no effect in embedded mode, so their *performance*
  effect is untested; they were verified to exist on the server.
* Docker Qdrant runs without an API key or TLS (development only).
* Ambiguity detection is a heuristic. Near-duplicate detection is lexical (word shingles), so
  paraphrased duplicates are not collapsed.
* ONNX models are pinned by revision but model files are fetched from the Hugging Face Hub on
  first use; air-gapped deployments must pre-populate `data/models/`.
* The cross-encoder truncates at its maximum token length; very long chunks are scored on their
  beginning only (chunking keeps chunks well below this by default).
* `mypy --strict` reports one error, at the bare `Settings()` call in `src/config.py` (pydantic-settings
  reads `app_env` from the environment, which mypy cannot see). It predates this work and is unchanged.
