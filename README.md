<div align="center">

# COALAI

**Cost-Optimized AI Infrastructure — A Production-Grade Gateway for LLM Applications**

Route OpenAI-compatible chat requests through local or hosted models with multi-tenant governance, quotas, circuit-broken failovers, tool calling, and durable usage accounting.

[![CI](https://github.com/ARYANRAJ1121/COALAI/actions/workflows/ci.yml/badge.svg)](https://github.com/ARYANRAJ1121/COALAI/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

</div>

---

## Why COALAI?

Every production AI application inevitably confronts provider outages, rate limits, spiraling costs, tenant isolation needs, and opaque usage tracking. COALAI sits between client applications and LLMs as an intelligent, cost-aware reverse proxy that consolidates these operational concerns:

- **OpenAI-Compatible Endpoints** — Native drop-in support for `/v1/chat/completions` (buffered & streaming SSE) and `/v1/models`.
- **Local-First Zero-Cost Execution** — Ollama runs models locally at strictly **$0.00**; development and tests run without paid API keys.
- **Resilient Multi-Provider Fallback** — Automatic, circuit-breaker-protected failover across an ordered tier chain: **Ollama (local)** &rarr; **Groq (cloud)** &rarr; **OpenRouter (cloud emergency)**.
- **Function & Tool Calling** — End-to-end support for OpenAI tool definitions (`tools`, `tool_choice`, `tool_calls`) across all adapters.
- **Explainable Routing** — Every response includes `coalai.routing_reason` (`primary_target`, `fallback_groq:...`, etc.) for transparent routing rationale.
- **Multi-Tenant Governance** — Dual-window rate limits (RPM & RPD), database-backed model allowlists, and instant API key revocation and tenant suspension, both evicted from the Redis cache immediately.
- **Built-in Web Console** — A dependency-free chat UI at `/console` with streaming replies, model picker, token and routing details, and a strict Content-Security-Policy.
- **Monthly Budget Enforcement** — Tenant spending limits enforced at request ingress with `402 Payment Required` rejection when limits are exceeded.
- **Idempotency Protection** — Pass `coalai_idempotency_key` to avoid duplicate model executions. Successful buffered responses up to 256 KiB replay for 24 hours when retried with the same key and payload; reusing a key with a different payload returns 409. Streaming and larger responses are deduplicated but are not replayable.
- **Exact Response Cache** — Deterministic, non-streaming requests (`temperature=0` or a supplied `seed`) can be served from a tenant-scoped Redis cache. Cache hits incur no estimated provider cost; caching fails open if Redis is unavailable.
- **Production Request Controls** — Configurable CORS origins, W3C `traceparent` propagation to providers, and graceful HTTP/SSE draining on shutdown.
- **Durable Two-Phase Accounting** — Guaranteed usage auditing: non-streaming requests persist before returning; streaming requests insert a `PENDING` record before the first SSE chunk and finalize as `CONFIRMED`, `CANCELLED`, or `FAILED`.
- **Observability** — Built-in Prometheus `/metrics`, `/health`, and `/ready` probes with structured JSON logs.

---

## Architecture Overview

```text
 Client Apps / Agents (OpenAI SDK / HTTP)
                     │
                     ▼
         ┌───────────────────────┐
         │     COALAI GATEWAY    │
         └───────────┬───────────┘
                     │
   ┌─────────────────┼─────────────────┐
   ▼                 ▼                 ▼
Stage 1: Auth    Stage 2: Budget   Stage 3: Quotas & Idempotency
(API Key / Redis) (Monthly Cap)     (RPM / RPD / In-flight check)
   │
   ▼
Stage 4: Policy & Model Validation
(Allowlist check / ModelRegistry)
   │
   ▼
Stage 5: Circuit-Broken Fallback Router
   │
   ├── Tier 1: Ollama (Local default, $0.00)
   ├── Tier 2: Groq (Cloud high-throughput fallback)
   └── Tier 3: OpenRouter (Cloud emergency fallback)
   │
   ▼
Stage 6: Two-Phase Accounting & Recovery
(PostgreSQL Ledger / Cost Engine / Stale Reconciliation)
   │
   ▼
 Client Response (OpenAI Payload + `coalai` Metadata Extension)
```

---

## Quickstart

### Prerequisites

- [Docker](https://www.docker.com/) & Docker Compose
- Python 3.11+

### 1. Configure Secure Local Secrets

```powershell
# Windows PowerShell
Copy-Item .env.example .env
# macOS / Linux: cp .env.example .env
```

Set unique values for `POSTGRES_PASSWORD`, `REDIS_PASSWORD`, and
`GRAFANA_ADMIN_PASSWORD` in `.env`. Use URL-safe random strings so they can be
embedded in the database and Redis URLs. Generate the Prometheus scrape token
once with:

```bash
python scripts/create_metrics_secret.py
```

The generated `.secrets/metrics_token` is ignored by Git and mounted into the
gateway and Prometheus containers. Compose services bind to localhost by
default. Set `CORS_ALLOWED_ORIGINS` only to trusted browser origins if needed.

### 2. Start Infrastructure Services

```bash
docker compose up -d postgres redis ollama
```

### 3. Pull a Local Model

```bash
docker exec coalai_ollama ollama pull llama3.2:3b
```

### 4. Setup Virtual Environment & Install

```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install -e ".[dev]"
```

### 5. Run Database Migrations & Provision a Tenant

```bash
alembic upgrade head

# Create tenant and generate an API key
python scripts/provision.py create --name "my-app" --rpm 60 --rpd 10000
```

> **Note:** The provisioning tool outputs your API key (`coal_sk_...`) **once**. Store it securely; COALAI hashes keys using SHA-256 and cannot display the raw key again.

### 6. Start Gateway

```bash
uvicorn coalai.main:app --reload --port 8000
```

Then open the built-in chat console at **http://localhost:8000/console**, paste your API key, pick a model, and start chatting. See [Web Console](#web-console).

---

## API Reference

### 1. Chat Completions (`POST /v1/chat/completions`)

Accepts standard OpenAI chat completion payloads with support for streaming, function calling, and COALAI extensions.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer coal_sk_your_key_here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:3b",
    "messages": [
      {"role": "user", "content": "Explain circuit breakers in distributed systems."}
    ],
    "temperature": 0.7,
    "coalai_idempotency_key": "user-turn-9821"
  }'
```

#### Example Response:

```json
{
  "id": "chatcmpl-e28f1c84-91f3-4f9e-9907-28d844c8d5a1",
  "object": "chat.completion",
  "model": "llama3.2:3b",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "A circuit breaker prevents an application from repeatedly attempting an operation that is likely to fail...",
        "tool_calls": null
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 14,
    "completion_tokens": 82,
    "total_tokens": 96
  },
  "coalai": {
    "request_id": "e28f1c84-91f3-4f9e-9907-28d844c8d5a1",
    "trace_id": "84d59a930fd145ccbb258602b9e6aa85",
    "provider_used": "ollama",
    "model_used": "llama3.2:3b",
    "routing_reason": "primary_target",
    "fallback_triggered": false,
    "attempt_number": 1,
    "cache_hit": false,
    "cache_type": null,
    "estimated_cost_usd": 0.0,
    "gateway_latency_ms": 1.4,
    "provider_latency_ms": 142.1,
    "total_latency_ms": 143.5,
    "ttft_ms": null
  }
}
```

`estimated_cost_usd` is `0.0` for local Ollama and explicitly free models,
a calculated amount when a cloud model has a configured rate, and `null` when
pricing is unknown. A tenant with a monthly budget cannot use a route whose
price is unknown because the gateway cannot safely enforce that cap.

For single-host TLS deployment, secret-file configuration, backups, migrations,
and load checks, see [Production Deployment](docs/production-deployment.md).

### 2. List Models (`GET /v1/models`)

Returns all models registered and accessible to the calling tenant (dynamically filtered by the tenant's allowlist):

```bash
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer coal_sk_your_key_here"
```

```json
{
  "object": "list",
  "data": [
    {
      "id": "llama3.2:3b",
      "object": "model",
      "created": 1710000000,
      "owned_by": "ollama",
      "context_window": 128000,
      "supports_tools": false,
      "supports_streaming": true
    }
  ]
}
```

### 3. Health & Observability

- `GET /health` — Liveness probe (HTTP 200 when service is running).
- `GET /ready` — Readiness probe (checks PostgreSQL pool and Redis connectivity).
- `GET /metrics` — Prometheus metrics (request counters, latencies, token consumption, fallback events).

---

## Error Handling & Status Codes

All errors return structured JSON with an `error_type`, descriptive `message`, and correlation `request_id`:

```json
{
  "error": {
    "error_type": "rate_limited",
    "message": "Rate limit exceeded: 65/60 requests per minute",
    "request_id": "902d1891-b3b0-4663-8a35-4309a6ee6302"
  }
}
```

| HTTP Status | Error Type | Scenario |
|---|---|---|
| `401 Unauthorized` | `authentication_failed` | Missing, malformed, or revoked API key |
| `402 Payment Required` | `budget_exceeded` | Tenant monthly spending limit reached |
| `403 Forbidden` | `model_access_denied` | Model not permitted in tenant's allowlist |
| `404 Not Found` | `model_not_found` | Requested model disabled or unregistered |
| `409 Conflict` | `idempotency_conflict` | Key is in-flight, reused with a different payload, or the original was a non-replayable stream |
| `429 Too Many Requests` | `rate_limited` / `daily_quota_exceeded` | Tenant exceeded minute (RPM) or daily (RPD) quota |
| `503 Service Unavailable` | `all_providers_failed` / `accounting_write_failed` | All fallback tiers failed or ledger could not be persisted |
| `504 Gateway Timeout` | `provider_timeout` | Provider did not respond within configured timeout |

---

## Multi-Provider Fallback Configuration

Ollama is enabled by default. Enable hosted cloud fallbacks by setting their keys in `.env`:

```dotenv
# Cloud Tier 2: Groq (ultra-fast open models)
GROQ_ENABLED=true
GROQ_API_KEY=gsk_your_groq_api_key
GROQ_DEFAULT_MODEL=llama-3.1-8b-instant

# Cloud Tier 3: OpenRouter (broad model aggregator & emergency fallback)
OPENROUTER_ENABLED=true
OPENROUTER_API_KEY=sk-or-v1-your_openrouter_api_key
OPENROUTER_DEFAULT_MODEL=meta-llama/llama-3.1-8b-instruct:free
```

When enabled, requests targeting `"default"` or `llama3.2:3b` automatically fail over across the active providers if a primary tier errors or its circuit breaker trips.

---

## Web Console

Open **`/console`** on a running gateway for a chat interface built into the service. It has no build step and no external dependencies.

- Paste an API key to connect. The key stays in the page; tick *Keep for this browser tab only* to keep it across reloads in that tab.
- Pick one of the models your key is allowed to use.
- Chat with streamed or buffered replies. Each reply shows token counts and the routing reason.
- Press **Stop** to cancel a reply, or **Enter** to send (**Shift+Enter** for a new line). If a request fails, your text is restored so you can resend.

The console is served only from a fixed allowlist of files, with a strict Content-Security-Policy (no inline scripts, no framing). It calls the same `/v1` endpoints as any other client.

---

## Provisioning CLI

Use `scripts/provision.py` to manage tenants and API keys:

```bash
# 1. Create a tenant and generate an initial key.
#    --allow-model is repeatable; omit it to allow every routable model.
python scripts/provision.py create --name "analytics-team" --rpm 120 --rpd 50000 \
  --allow-model llama3.2:3b --allow-model llama3.2:1b

# 2. Issue an additional key for an existing tenant
python scripts/provision.py issue-key --tenant-id "<TENANT_UUID>" --label "staging"

# 3. List all registered tenants
python scripts/provision.py list

# 4. Revoke a compromised key (immediately evicts the key from the Redis cache)
python scripts/provision.py revoke-key --key-id "<KEY_UUID>"

# 5. Suspend a tenant (every cached key is evicted, so access stops immediately)
python scripts/provision.py set-tenant-status --tenant-id "<TENANT_UUID>" --status suspended

# 6. Reactivate a tenant
python scripts/provision.py set-tenant-status --tenant-id "<TENANT_UUID>" --status active
```

An empty allowlist means the tenant can use every routable model. Changing a tenant's allowlist takes effect when its cached key entry is refreshed (up to `API_KEY_CACHE_TTL_SECONDS`, 300 seconds by default).

---

## Testing & Verification

COALAI maintains high test coverage with fast, self-contained unit tests and database-backed integration suites:

```bash
# Run unit tests (178 tests, ~15s, no external dependencies required)
pytest tests/unit/ -v --tb=short

# Run integration tests (requires PostgreSQL & Redis)
pytest tests/integration/ -m integration -v
```

---

## Project Roadmap

| Phase | Milestone | Status | Key Features |
|---|---|---|---|
| **Phase 1** | **Test Foundation & Provider Verification** | ✅ Completed | OpenRouter adapter tests, regression suite, fallback verification |
| **Phase 2** | **Model Policy & Tenant Controls** | ✅ Completed | Daily RPD quotas, tenant model allowlist, idempotency protection, key revocation |
| **Phase 3** | **Cost Engine & Ledger Recovery** | ✅ Completed | Real-time token pricing, monthly budget caps, two-phase stream accounting, stale reconciler |
| **Phase 4** | **Dynamic Routing & API Expansion** | ✅ Completed | `GET /v1/models` catalog, tool & function calling, explainable `routing_reason` |
| **Phase 5** | **Caching & Production Hardening** | ⏳ In Progress | Exact cache with savings metrics, Redis-shared circuit state, CORS, W3C trace propagation, and shutdown draining; full OpenTelemetry spans remain |
| **Phase 6** | **Operator Experience** | ✅ Completed | Built-in web console, immediate tenant suspension, database-backed model allowlists |

### Not yet built

- Row-level security for tenant data isolation
- Full OpenTelemetry spans and exporter
- Embeddings endpoint
- Admin UI for tenant management (the CLI covers this for now)
- Pricing for Groq models beyond `openai/gpt-oss-120b` and `openai/gpt-oss-20b`

---

## License

MIT © [Aryan Raj](https://github.com/ARYANRAJ1121)
