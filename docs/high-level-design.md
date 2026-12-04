# COALAI High-Level Design

**Status:** Describes the code on `main` as of 2026-12-03.
**Scope:** The gateway service, its data stores, its external providers and its deployment. Operational steps are in [production-deployment.md](production-deployment.md).

## 1. Purpose

COALAI is an OpenAI-compatible gateway for LLM traffic. Client applications send `POST /v1/chat/completions` requests to COALAI instead of to a model provider. COALAI then:

- authenticates the caller and identifies the tenant,
- enforces rate, daily and monthly limits,
- enforces a model allowlist,
- serves deterministic repeat requests from cache,
- routes each request through an ordered provider chain with circuit breakers,
- records every completed request in a durable ledger with its token counts and cost.

## 2. Goals and non-goals

**Goals**

- Keep working when a single provider fails.
- Never let a request run without quota enforcement, and never let a successful response go out without a ledger record.
- Make cost visible per tenant and per request.
- Stay drop-in compatible with OpenAI clients.

**Non-goals (current release)**

- Multi-region failover or autoscaling.
- A web admin UI.
- Embeddings, image or audio endpoints.
- Row-level security in PostgreSQL (planned, not built).

## 3. Context diagram

```mermaid
flowchart LR
    client["Client apps and agents<br/>(OpenAI SDK or HTTP)"]
    subgraph edge["Edge (prod)"]
        caddy["Caddy<br/>TLS, HTTP/2 and HTTP/3"]
    end
    subgraph core["COALAI gateway (FastAPI, 2 workers)"]
        gw["Gateway pipeline"]
        bg["Reconciliation loop<br/>(background)"]
    end
    subgraph providers["Model providers (tiered)"]
        ollama["Tier 1: Ollama<br/>local, $0"]
        groq["Tier 2: Groq<br/>cloud, opt-in"]
        openrouter["Tier 3: OpenRouter<br/>cloud, opt-in"]
    end
    pg[("PostgreSQL<br/>tenants, keys, ledger, budgets")]
    redis[("Redis<br/>quotas, idempotency,<br/>cache, breaker state")]
    prom["Prometheus"]
    graf["Grafana"]

    client -->|HTTPS| caddy --> gw
    gw --> pg
    gw --> redis
    gw --> ollama
    gw -.->|fallback| groq
    gw -.->|fallback| openrouter
    bg --> pg
    prom -->|scrape /metrics<br/>bearer token| gw
    graf --> prom
```

## 4. Components

| Component | Location | Responsibility |
|---|---|---|
| HTTP layer | `gateway/router.py` | Parses requests, calls the pipeline in order, translates errors to HTTP. Contains no business logic. |
| Pipeline | `gateway/pipeline.py` | Builds the request context, checks idempotency, validates the model, runs execution and accounting. |
| Auth | `auth/service.py` | Verifies API keys. Keys are stored as SHA-256 hashes, and verified tenant contexts are cached in Redis. |
| Quotas | `gateway/pipeline.py`, Redis Lua | Atomic per-minute (RPM) and per-day (RPD) counters per tenant. |
| Budget | `accounting/service.py` | Enforces a monthly spend cap per tenant. Refuses routes whose price is unknown. |
| Exact cache | `cache/response_cache.py` | Serves deterministic non-streaming responses (`temperature=0` or a `seed`), scoped per tenant. |
| Routing | `reliability/routing.py` | Tries each target in order. Streaming can fall back only before the first chunk is sent. |
| Circuit breaker | `reliability/circuit_breaker.py` | Per-target state machine (closed, open, half-open). State can be shared through Redis. |
| Retry | `reliability/retry.py` | Exponential backoff with jitter for retryable errors. |
| Providers | `providers/` | Ollama, Groq and OpenRouter adapters behind one interface. |
| Accounting | `accounting/service.py` | Writes ledger rows: `CONFIRMED` before a non-streaming response, `PENDING` then finalized for streams. |
| Reconciliation | `accounting/recovery.py` | Marks stale `PENDING` rows as `TIMED_OUT`. Runs every 5 minutes in every worker. |
| Observability | `observability/` | Prometheus metrics, structured JSON logs, W3C `traceparent` propagation. |
| Config | `config.py` | All settings from environment variables. Secrets can be read from files. |

## 5. Request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway
    participant R as Redis
    participant D as PostgreSQL
    participant P as Provider chain

    C->>G: POST /v1/chat/completions (Bearer key)
    G->>D: Verify key (or Redis cache hit)
    G->>R: RPM and RPD check (atomic). Fails closed.
    G->>R: Idempotency reservation (if key sent)
    alt Idempotent replay
        G-->>C: Stored response (200, Idempotency-Replayed)
    end
    G->>D: Model allowlist and registry check
    alt Exact cache hit (temperature=0 or seed, buffered)
        G-->>C: Cached response (no provider cost)
    else Cache miss
        G->>D: Monthly budget check (402 if exhausted)
        alt Non-streaming
            G->>P: Try Ollama, then Groq, then OpenRouter
            P-->>G: Result
            G->>D: INSERT ledger (CONFIRMED)
            G->>R: Store cache and idempotency result
            G-->>C: 200 with coalai metadata
        else Streaming
            G->>P: Open stream (fallback only before first chunk)
            G->>D: INSERT ledger (PENDING)
            G-->>C: SSE chunks
            G->>D: UPDATE ledger (CONFIRMED / CANCELLED / FAILED)
        end
    end
```

**Failure behaviour**

- If Redis is unavailable, quotas and idempotency return 503. The response cache fails open, so it simply misses.
- If the ledger write fails for a non-streaming request, the request returns 503. The client never receives an unrecorded answer.
- If a stream ends without a final update (crash, dropped connection), the `PENDING` row is marked `TIMED_OUT` by the reconciliation loop.
- If a provider's breaker is open, that target is skipped and the next one is tried.

## 6. Data model

```mermaid
erDiagram
    TENANTS ||--o{ API_KEYS : has
    TENANTS ||--o{ ACCOUNTING_LEDGER : incurs
    TENANTS ||--o| BUDGETS : "has at most one"
    MODEL_REGISTRY ||..o{ ACCOUNTING_LEDGER : "referenced by model_id"

    TENANTS {
        uuid tenant_id PK
        string name
        string status
    }
    API_KEYS {
        uuid key_id PK
        uuid tenant_id FK
        string key_hash "SHA-256, unique"
        int requests_per_minute
        int requests_per_day
        bool revoked
    }
    ACCOUNTING_LEDGER {
        uuid event_id PK
        uuid request_id "unique"
        uuid tenant_id FK
        string status "PENDING, CONFIRMED, CANCELLED, FAILED, TIMED_OUT"
        numeric estimated_cost_usd "NULL = unknown price"
        bool cache_hit
    }
    BUDGETS {
        uuid tenant_id FK "unique"
        numeric limit_usd
        string period
    }
    MODEL_REGISTRY {
        string model_id PK
        string provider
        bool enabled
    }
```

**Redis keys**

| Pattern | Purpose | Lifetime |
|---|---|---|
| `coal:ratelimit:{tenant}:{minute}` | RPM counter | 2 minutes |
| `coal:rpd:{tenant}:{date}` | RPD counter | 2 days |
| `coal:idempotency:{tenant}:{key}` | Reservation, then stored result | 15 min in flight, 24 h completed |
| Response cache entries | Deterministic responses | `CACHE_TTL_SECONDS` (default 1 h) |
| Circuit breaker state | Shared breaker state across workers | 7 days |
| Auth cache | Verified tenant context | `API_KEY_CACHE_TTL_SECONDS` (default 5 min) |

Migrations are in `migrations/versions/` (`001` initial schema, `002` nullable unknown costs).

## 7. Deployment

**Local development** (`docker-compose.yml`): Postgres, Redis, Ollama, the gateway, Prometheus and Grafana. Postgres publishes on host port 5433. Other services publish on localhost only.

**Production** (`docker-compose.prod.yml`): Caddy terminates TLS, and the gateway is reachable only through it. Postgres and Redis are external, reached through secret-file URLs. Ollama runs locally in the stack. A one-off `migrate` service runs `alembic upgrade head`, and the gateway starts only after it succeeds.

Two gateway workers run per container. Every worker runs the reconciliation loop, which is safe because its update is idempotent.

On shutdown, new requests get 503 and in-flight requests and streams drain for up to `SHUTDOWN_DRAIN_TIMEOUT_SECONDS` (default 30) before connections close.

## 8. Interfaces

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | Bearer API key | Chat, buffered or streaming (SSE) |
| `GET /v1/models` | Bearer API key | Models allowed for the tenant |
| `GET /health` | None | Liveness |
| `GET /ready` | None | Readiness: Postgres and Redis reachable |
| `GET /metrics` | Bearer metrics token | Prometheus metrics. Returns 404 if no token is configured. |

Errors use one JSON shape with `error_type`, `message` and `request_id`. Status codes: 401, 402, 403, 404, 409, 429, 503 and 504.

Responses include a `coalai` block with `provider_used`, `routing_reason`, `fallback_triggered`, `cache_hit`, `estimated_cost_usd` and latency fields.

## 9. Configuration

All settings come from environment variables, optionally read from `.env`. Settings with defaults and their purpose are in `src/coalai/config.py`.

Secrets should not be set directly in the environment in production. The gateway can read `DATABASE_URL_FILE`, `REDIS_URL_FILE` and `METRICS_API_KEY_FILE`, which Compose mounts from secret files.

## 10. Quality attributes

| Attribute | How it is addressed |
|---|---|
| Availability | Provider fallback, circuit breakers, `/ready`, graceful drain |
| Cost control | Monthly budget, exact cache, unknown prices refused for budgeted tenants |
| Correctness of billing | Two-phase ledger, `UNIQUE(request_id)`, idempotency keys |
| Security | Hashed keys, per-tenant scoping, fail-closed quotas, protected metrics, CORS allowlist |
| Observability | Prometheus metrics, JSON logs, `traceparent` propagation, Grafana |
| Testability | Unit tests with no external services. Integration tests against real Postgres and Redis. |

## 11. Known limitations and open decisions

- **Model allowlists are not enforced.** `auth/service.py` always sets `enabled_models` to an empty list, and nothing loads the allowlist from the database. Every tenant can call every model, despite the README and the 403 path in `pipeline.py`. This is the most important open defect.
- **Auth cache can outlive expiry and suspension.** Revocation evicts the cache entry immediately. Expiry and tenant suspension are checked only on a cache miss, so a cached context stays valid for up to `API_KEY_CACHE_TTL_SECONDS` (default 5 minutes).
- **Budget pricing covers few routes.** Only two Groq models have rates in `cost.py`, and the default Groq model is not one of them. A budget-capped tenant is refused on any unpriced route, so budgets currently work mainly for Ollama.
- **Stale streams are priced conservatively.** Swept `PENDING` rows are marked `TIMED_OUT` and priced as if the output were as long as the prompt. Cancelled, failed and timed-out streams all count toward spend.
- **Row-level security** in PostgreSQL is not implemented. Tenant isolation is enforced in application code.
- **OpenTelemetry spans** are not implemented. Trace IDs are propagated, not exported.
- **Single-host profile.** Compose is a starting point, not multi-host or multi-region.
- **Review coverage.** `auth/service.py`, `cost.py` and `response_cache.py` have been reviewed. The provider adapters and `redis_client.py` have not been reviewed in full.

## 12. Glossary

- **Tenant:** a customer or internal team that owns API keys, quotas and a budget.
- **Ledger:** the `accounting_ledger` table. One row per completed request.
- **Breaker:** a circuit breaker. Stops calls to a failing target for a cool-down period.
- **Exact cache:** a cache keyed on the full request, used only for deterministic requests.
