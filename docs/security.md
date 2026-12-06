# Security: Authentication and Authorization

The security boundary lives entirely in application code. The LLM receives only data that has
already been authorized, and it has no input through which it could change who the caller is or
what they may read.

## 1. Architecture

```
request ──► Authenticator ──► AuthContext ──► policy (single source of truth)
 (headers)   (src/security/    (server-issued,   │
              authentication)   immutable)       ├─► SecureRetriever ──► VectorStore(filter=REQUIRED)
                                                 ├─► DocumentTools.get_document_section
                                                 ├─► DocumentTools.list_sources
                                                 ├─► AuthorizedResultCache (re-authorizes hits)
                                                 └─► ConversationStore (owner-bound)
```

| Module | Responsibility |
| --- | --- |
| `src/security/api_keys.py` | Key generation, hashing, records, revocation, rotation, env loading |
| `src/security/authentication.py` | `Authorization: Bearer` parsing, validation, `AuthContext` issuing |
| `src/security/context.py` | Immutable, server-issued `AuthContext` |
| `src/security/policy.py` | Teams, classifications, **all** access decisions |
| `src/security/errors.py` | Errors with fixed generic public messages and HTTP statuses |
| `src/security/audit.py` | Structured JSON security audit + point-in-time signals |
| `src/security/request_context.py` | Per-request correlation IDs (`contextvars`) |
| `src/retrieval/vector_store.py` | Store protocol with a mandatory metadata filter; in-memory reference store |
| `src/retrieval/retriever.py` | Pre-retrieval filtering, post-verification, fail-closed handling |
| `src/retrieval/tools.py` | `get_document_section`, `list_sources`, `ToolExecutor` |
| `src/retrieval/cache.py` | Scope-partitioned, re-authorizing, expiring cache |
| `src/ingestion/` | Metadata validation and server-side document catalog |
| `src/assistant/` | LLM protocol, conversation isolation, transport-neutral service |

Authentication ("who are you?") and authorization ("what may you read?") are separate modules.

## 2. API keys

Header: `Authorization: Bearer ska_<key_id>_<secret>`. Keys are accepted from this header only.
There is no code path that reads a key from a query string, request body, tool argument or prompt;
a body containing extra fields such as `api_key` or `team` is rejected with 400.

- `key_id` (16 hex chars) is a non-secret lookup handle and is safe to log.
- `secret` is 256 bits from Python's `secrets` module.
- Only `SHA-256(secret)` is stored. The secret is high-entropy, so a fast hash is appropriate.
- Hashes are compared with `hmac.compare_digest`. Unknown key IDs are compared against a dummy
  hash so lookups cost the same whether or not the key exists.
- Missing, malformed, unknown, wrong-secret, revoked and expired keys all return an identical
  `401 {"error": "Authentication required."}` with `WWW-Authenticate: Bearer`. The specific
  reason appears only in the audit log.

### Generating a key

```bash
python -m scripts.generate_api_key --principal alice --team hr --expires-in-days 90
```

The plaintext key is printed once. Give it to the owner through a secure channel and do not store
it. Put the printed JSON record (hash only) into `API_KEY_RECORDS`:

```
API_KEY_RECORDS=[{"key_id":"...","principal_id":"alice","team":"hr","key_hash":"<sha256 hex>","expires_at":"2027-03-01T00:00:00+00:00"}]
```

Records are validated at startup (unknown teams, plaintext in `key_hash`, naive dates, duplicate IDs
and unknown fields all fail with a message that never contains key material). With no records
configured, every protected request is rejected.

### Revocation and rotation

- `InMemoryApiKeyStore.revoke(key_id)` (or `"revoked": true` in the record) takes effect on the next
  request, because every request authenticates from scratch. There are no long-lived sessions.
- `InMemoryApiKeyStore.rotate(old_key_id)` issues a new key for the **same principal and team** and
  revokes the old one. It has no team parameter, so rotation cannot widen permissions. Pass
  `revoke_old=False` for an overlap window, then revoke the old key explicitly.
- Changing a principal's team is a separate, explicit record change. Conversations started under the
  old team become inaccessible (see section 7).

## 3. Access matrix

| Authenticated team | HR docs | Finance docs | General docs |
| --- | --- | --- | --- |
| HR | Allow | Deny | Allow |
| Finance | Deny | Allow | Allow |
| General | Deny | Deny | Allow |

Defined once in `src/security/policy.py` as an immutable mapping. Unknown teams and classifications
are denied. No other module contains a team or classification comparison.

## 4. Authorization flow

1. `Authenticator.authenticate(headers)` validates the key and issues an `AuthContext`. The team
   comes only from the stored key record.
2. Every retrieval, tool, cache and conversation function takes the `AuthContext` as a
   **server-supplied** parameter and rejects anything that is not a genuine context (HTTP 401).
3. Each of them asks `policy` for the decision. Nothing reads model output, question text or history.

## 5. Vector-store metadata filtering

- `VectorStore.search(query, metadata_filter, top_k)` has **no unfiltered form**; the filter is a
  required argument built from `policy.permitted_classifications(team)`.
- The in-memory store filters candidates before scoring. A row whose classification is missing, null,
  malformed or unknown never matches any filter.
- After the query, every returned row is re-checked against the policy. A violation (a backend that
  ignored the filter) raises `InternalSecurityError` (HTTP 500) and nothing is returned.
- If the store reports `supports_metadata_filter = False`, or the query raises, retrieval fails closed.
  There is no fallback to unfiltered retrieval anywhere.
- Retries and rewritten queries call the same `retrieve(context, query)`, so each attempt gets the same
  trusted context. A rewritten query is untrusted text and is re-validated.
- Implementing a real backend (Chroma, pgvector, ...): translate `RetrievalFilter` into the
  backend's native pre-filter and keep the post-verification.

## 6. Tool authorization

Both tools re-check authorization on every call, independently of retrieval.

- `get_document_section(context, document_id, section_id)`: ids are validated (`^[A-Za-z0-9._-]{1,64}$`,
  exact match, no aliases, case-sensitive), resolved from the server-side catalog, and the section
  must belong to that document and pass `policy.can_access_section`. A missing document, a restricted
  document, a missing section and a section of another document all return the same
  `404 {"error": "Resource not found."}`.
- `list_sources(context, page, page_size)`: filters by policy **before** paginating, so pages and
  `total_count` cover only visible sources. Invalid pagination returns 400 and is never clamped.
- `ToolExecutor` runs model-proposed calls with the server's context. Any argument outside the
  documented schema (for example `team`, `classification`, `api_key`) is rejected with 400, and the
  number of calls per request is capped.
- Tools take no team parameter at all.

## 7. Cache, session and conversation isolation

- Cache keys are partitioned by the caller's effective authorization scope. Every hit is re-authorized
  against the policy; a failing entry is evicted and treated as a miss. Entries expire (default 300 s).
- Conversations are bound to `principal_id` **and** the team at creation. Any other principal, or the
  same principal under a different team, gets the generic 404. Rotation keeps `principal_id`, so
  rotated keys keep their conversations without gaining permissions.
- Retrieval re-runs with the current context each turn. History is never used as an identity source
  and never as a source of retrieved content.
- **Authorization-change policy:** key revocation is immediate. A team change takes effect on the
  next request (new scope and conversation binding); stale cache entries are bounded by the TTL.
- No ambient state: contexts are passed explicitly, never stored in globals or thread-locals, so
  concurrent requests and background tasks cannot inherit each other's permissions.

## 8. Error handling

| Scenario | Status | Body |
| --- | --- | --- |
| Missing / invalid / malformed / revoked / expired key | 401 | `Authentication required.` |
| Unauthorized or nonexistent document, section or conversation | 404 | `Resource not found.` |
| Invalid request format, unknown body fields, bad pagination | 400 | `Invalid request.` |
| Authorization control cannot be applied or verified, backend failure | 500 | `Internal error.` |

Authentication runs before input validation, so unauthenticated callers learn nothing else. Public messages are fixed strings; internal reason codes go only to the audit log.

### Audit logging

- **Operational logs** (`logging_config.py`): human-readable console lines for engineering.
- **Security audit records** (`src/security/audit.py`): one JSON object per line on the
  `src.security.audit` logger.
- Each completed service operation emits `event_type=request_completed` with UTC ISO timestamp,
  `request_id`, `operation`, `team`, `tenant_id`, `principal_id`, `key_id`, `outcome`,
  `authorization`, `duration_ms`, optional sanitized `query_meta`, and internal `error_code`.
- Point-in-time signals (`authentication_failed`, `access_denied`, …) use `event_type=security_signal`.
- Queries are sanitized (control-character stripping, API-key/Bearer redaction, length cap). Document
  text, embeddings, prompts, and secrets are never logged.
- Correlation IDs are propagated with `contextvars` (HTTP `X-Request-Id`, MCP per-tool scope).
- If JSON emission fails, a minimal fallback line is written to stderr and an in-process counter
  increments (`audit_failure_count()`); requests still fail closed on auth errors.

## 9. Limitations and assumptions

> Update: a real vector database (Qdrant), local embedding and reranking models and document
> versioning have since been added; see [retrieval.md](retrieval.md). The first bullet below
> describes the repository as it was when the security boundary was built. There is still no HTTP
> server or real LLM.

- This repository had no HTTP server, vector database, LangChain/LangGraph or real LLM when this work
  was done. The service (`src/assistant/service.py`) is transport-neutral and returns status codes;
  a web-framework adapter, a real vector store and a real model must be wired to the same interfaces.
  Streaming is not implemented, so a streaming adapter must authenticate before opening the stream.
- Key and document stores are in-memory. Production needs persistent, access-controlled storage
  (hashes only for keys) and a shared cache if running multiple processes.
- `AuthContext` forgery is prevented against accidental misuse, not against code already running
  inside the server process.
- API keys are bearer tokens. Use TLS in front of any real deployment (terminate it at the proxy or
  server; not configured here) and rate-limit authentication failures at the edge. This repo has no
  rate limiting.
- Keys without `expires_at` never expire; set an expiry for production keys.
- Timing differences between a malformed key (rejected early) and a well-formed unknown key are not
  hidden. The key space is not guessable, so this is judged acceptable.
- Answers produced by the LLM can paraphrase authorized content. Authorization controls what the
  model sees; it does not control what a user does with legitimately authorized content.
- `DocumentCatalog.all_records()` and `VectorStore.search` are unfiltered internal interfaces. Callers
  outside the tools and retriever must apply the policy, and a code review gate should enforce that.

## 10. Running the security tests

```bash
python -m pytest                      # everything
python -m pytest tests/test_security_*.py -v
```

| File | Covers |
| --- | --- |
| `tests/test_security_authentication.py` | 401 cases, key lifecycle, log hygiene |
| `tests/test_security_policy.py` | Full team x classification matrix, deny-by-default |
| `tests/test_security_retrieval.py` | Pre-filtering, rewrites/retries, fail-closed behavior |
| `tests/test_security_tools.py` | Section and source tools, argument override attempts |
| `tests/test_security_prompt_injection.py` | Attack prompts, injected documents, malicious tool calls |
| `tests/test_security_isolation.py` | Cache, conversation, revocation and concurrency isolation |
| `tests/test_security_ingestion_config.py` | Metadata validation, configuration, key script |
| `tests/test_audit_logging.py` | JSON audit schema, sanitization, correlation, emit failures |
| `tests/test_security_adversarial_office_hours.py` | Poisoned Office Hours section, indirect injection |

Safe development configuration: run `python -m scripts.generate_api_key` for each test user and put
the printed hash records in your git-ignored `.env`. Never commit `.env` or real keys.
