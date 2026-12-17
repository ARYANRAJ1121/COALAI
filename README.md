<div align="center">

# COALAI

### Cost-Optimized AI Infrastructure

**One OpenAI-compatible endpoint in front of every model, with the controls a team needs: budgets, allowlists, failover, and an audit trail.**

[**Live site**](https://coalai-site.vercel.app) &nbsp;·&nbsp; [**Live demo**](https://coalai-site.vercel.app/#live) &nbsp;·&nbsp; [**Quickstart**](#quickstart) &nbsp;·&nbsp; [**API reference**](#api-reference) &nbsp;·&nbsp; [**Deploy**](docs/deploy-render-vercel.md)

[![CI](https://github.com/ARYANRAJ1121/COALAI/actions/workflows/ci.yml/badge.svg)](https://github.com/ARYANRAJ1121/COALAI/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![OpenAI compatible](https://img.shields.io/badge/API-OpenAI--compatible-151A17)
![License: All rights reserved](https://img.shields.io/badge/license-all%20rights%20reserved-red)

</div>

<br>

COALAI sits between your applications and your LLM providers. Your apps keep using the OpenAI client they already have. COALAI decides which model answers, stops a request that would break a tenant's budget, falls back when a provider fails, and records every request with its cost.

```python
from openai import OpenAI

client = OpenAI(base_url="https://your-gateway.example.com/v1", api_key="coal_sk_...")
reply = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Explain circuit breakers in one paragraph."}],
)
print(reply.choices[0].message.content)
```

---

## At a glance

| | |
|---|---|
| **Drop-in API** | `/v1/chat/completions` (buffered and streaming) and `/v1/models`, with tool calling |
| **Cost control** | Monthly budget per tenant, a `402` when it is used up, and a per-request check so a fallback cannot overshoot the remaining budget |
| **Reliability** | Ordered provider chain with circuit breakers: Ollama, then Groq, then OpenRouter |
| **Governance** | Per-tenant keys, rate limits per minute and per day, model allowlists that also limit routing, instant key revocation and tenant suspension |
| **Per-company routing** | Each tenant can set its own provider order, including Anthropic (Claude) |
| **Accountability** | Two-phase usage ledger in Postgres, with a reconciler for requests that never finished and optional monthly roll-up of old rows |
| **Operations** | Prometheus `/metrics`, `/health`, `/ready`, structured JSON logs, W3C trace propagation |

---

## Live demo

The website is deployed on **Vercel** and talks to a gateway deployed on **Render**.

- **Site:** https://coalai-site.vercel.app
- The **Live demo** section sends a message through the real gateway. The request is authenticated, rate limited, routed, and logged like any other.
- The demo uses a public key with tight limits: 20 requests a minute, 200 a day, and only two models allowed.

The hosted gateway runs on free plans, so expect two things: the first request after 15 idle minutes can take up to a minute while the service wakes up, and the free Postgres database is deleted 30 days after creation. Ollama cannot run on Render, so the hosted gateway answers through Groq. See [Deploying to Render and Vercel](docs/deploy-render-vercel.md).

---

## Why COALAI?

Every production AI application runs into provider outages, rate limits, rising costs, tenant isolation, and opaque usage. COALAI consolidates those concerns in one reverse proxy.

- **OpenAI-compatible endpoints.** Native drop-in support for `/v1/chat/completions` (buffered and streaming SSE) and `/v1/models`.
- **Local-first execution.** Ollama runs models locally at $0.00. Development and tests need no paid API keys.
- **Resilient multi-provider fallback.** Circuit-breaker-protected failover across an ordered chain: **Ollama (local)**, then **Groq (cloud)**, then **OpenRouter (cloud emergency)**.
- **Per-company route order.** A tenant can override the global chain with its own order of `provider:model` targets, set with the provisioning CLI.
- **Anthropic (Claude) adapter.** Opt-in and not part of the global chain. Companies reach it through their own route order. It is tested with mocks only so far.
- **Function and tool calling.** Support for OpenAI tool definitions (`tools`, `tool_choice`, `tool_calls`) across the adapters.
- **Explainable routing.** Every response includes `coalai.routing_reason` (`primary_target`, `fallback_groq:...`, and so on).
- **Multi-tenant governance.** Dual-window rate limits (RPM and RPD), database-backed model allowlists that apply to the models a request can be routed to, and instant API key revocation and tenant suspension, both evicted from the Redis cache immediately.
- **Monthly budget enforcement.** Tenant spending limits are enforced at ingress with `402 Payment Required`. A per-request check caps what a fallback may spend against the remaining budget.
- **Idempotency protection.** Pass `coalai_idempotency_key` to avoid duplicate executions. Successful buffered responses up to 256 KiB replay for 24 hours when retried with the same key and payload. Reusing a key with a different payload returns 409. Streaming and larger responses are deduplicated but not replayable.
- **Exact response cache.** Deterministic, non-streaming requests (`temperature=0` or a supplied `seed`) can be served from a tenant-scoped Redis cache. Cache hits incur no estimated provider cost, and caching fails open if Redis is unavailable. Send `X-COALAI-Cache: any` to opt in for sampled requests too: identical prompts then get the same stored answer, and the response carries `X-COALAI-Cache: hit` or `miss`.
- **Built-in web console.** A dependency-free chat UI at `/console` with streaming replies, a model picker, token and routing details, and a strict Content-Security-Policy.
- **Production request controls.** Configurable CORS origins, W3C `traceparent` propagation to providers, and graceful HTTP and SSE draining on shutdown.
- **Credential hygiene.** Provider keys are trimmed on load, and credentials are redacted from error text returned to callers.
- **Durable two-phase accounting.** Non-streaming requests persist before returning. Streaming requests insert a `PENDING` record before the first SSE chunk and finalize as `CONFIRMED`, `CANCELLED`, or `FAILED`.
- **Budget reservation.** Before a provider call, the request's worst-case cost is held against the tenant's remaining monthly budget in Redis, so requests that overlap cannot overshoot the cap together. The hold is released when the call or stream ends and expires by itself if the process dies. If Redis is down, the older ledger-only check applies. Tested on a real Redis, including 10 concurrent requests.
- **Context-window guard.** A route whose context window is too small for the conversation is skipped, so the request falls through to a larger model. Optionally, old turns are dropped, or summarized by a zero-cost local model, to fit. Both are off by default, and the response reports the tokens saved.
- **Learned token counts.** Token estimates start from a fixed guess and then learn each model's real characters-per-token ratio from provider-reported usage, so budget checks and trimming are less wasteful (and safer for code and non-English text).
- **Ledger retention.** Optional (`LEDGER_RETENTION_DAYS`, off by default): finished rows older than the window are folded into monthly totals per tenant, provider and model, then deleted in one atomic statement. The current month and in-progress rows are never touched. Run on a real Postgres in testing.
- **Project memory for coding agents.** `scripts/project_memory.py` builds a small code graph plus markdown task, decision and rule files, so an agent starts a session with a short brief (a few hundred tokens) instead of re-reading the source.
- **Anthropic-format endpoint.** `POST /v1/messages` (streaming and buffered, tool use, system prompts) and `POST /v1/messages/count_tokens` let the Anthropic SDKs and tools that speak that format use COALAI, with the same auth, limits, budget, routing and ledger. A model name starting with `claude` routes as `default`, and the response names the model that really answered. Images are refused. Tested with the official Anthropic Python SDK against a local `llama3`.
- **Observability.** Prometheus `/metrics`, `/health`, and `/ready` probes with structured JSON logs.

---

## How a request flows

```text
 Client apps and agents (OpenAI SDK or plain HTTP)
                      │
                      ▼
          ┌───────────────────────┐
          │    COALAI GATEWAY     │
          └───────────┬───────────┘
                      │
   1  Authenticate        API key lookup, Redis-cached, instantly revocable
   2  Rate limit          requests per minute and per day, fails closed
   3  Idempotency         duplicate and replay protection
   4  Model policy        tenant allowlist, model registry
   5  Exact cache         deterministic requests, or opt-in with X-COALAI-Cache: any; fails open
   6  Budget              monthly cap, 402 when used up; worst-case cost reserved in Redis
   7  Route               tenant route order or the global chain, with circuit breakers
        ├── Ollama        local, $0.00
        ├── Groq          cloud fallback
        ├── OpenRouter    cloud emergency fallback
        └── Anthropic     opt-in, through a tenant's route order
   8  Ledger              two-phase usage record, cost engine, stale-request reconciler
                      │
                      ▼
 OpenAI-shaped response plus a `coalai` metadata block
```

A deeper walkthrough is in [docs/high-level-design.md](docs/high-level-design.md).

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

- `GET /health`: Liveness probe (HTTP 200 when service is running).
- `GET /ready`: Readiness probe (checks PostgreSQL pool and Redis connectivity).
- `GET /metrics`: Prometheus metrics (request counters, latencies, token consumption, fallback events).

---

### Anthropic-format endpoint

```python
import anthropic

client = anthropic.Anthropic(base_url="https://your-gateway.example.com", api_key="coal_sk_...")
reply = client.messages.create(
    model="claude-sonnet-5-5",   # any claude-* name routes as "default"
    max_tokens=200,
    messages=[{"role": "user", "content": "Hello"}],
)
print(reply.content[0].text, reply.model)   # reply.model is the model that actually answered
```

Both `x-api-key` and `Authorization: Bearer` work, so tools configured with `ANTHROPIC_BASE_URL` (and a token or key) can point at COALAI. Images and documents are not supported. Errors use Anthropic's error format.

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
GROQ_DEFAULT_MODEL=openai/gpt-oss-20b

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

# 7. Set a company's own model order for 'default' requests (repeat --route, highest priority first)
python scripts/provision.py set-route-order --tenant-id "<TENANT_UUID>" \
  --route groq:openai/gpt-oss-120b --route ollama:llama3.2:3b

# 8. Go back to the global order
python scripts/provision.py set-route-order --tenant-id "<TENANT_UUID>" --clear
```

An empty allowlist means the tenant can use every routable model. Changing a tenant's allowlist takes effect when its cached key entry is refreshed (up to `API_KEY_CACHE_TTL_SECONDS`, 300 seconds by default).

---

## Testing & Verification

COALAI maintains high test coverage with fast, self-contained unit tests and database-backed integration suites:

```bash
# Run unit tests (298 tests, about 30s, no external dependencies required)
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
| **Phase 7** | **Routing and Hosted Deployment** | ✅ Completed | Per-company route order, per-request budget guard, allowlist applied to routing, Anthropic adapter (mock-tested), Render and Vercel deployment with a live demo |
| **Phase 8** | **Cost and Memory Efficiency** | ✅ Completed | Budget reservation, context-window guard, learned token counts, compressed cache entries, ledger retention, opt-in caching for sampled requests, project memory tool |

### Not yet built

- Row-level security for tenant data isolation
- Full OpenTelemetry spans and exporter
- Embeddings endpoint
- Admin UI for tenant management (the CLI covers this for now)
- Pricing for Groq models beyond `openai/gpt-oss-120b` and `openai/gpt-oss-20b`
- Claude pricing: a tenant with a monthly budget is refused on Claude routes until rates are configured
- Live testing of the Anthropic adapter (it passes mock tests only; a check script is ready in `scripts/check_anthropic.py`, and it needs an Anthropic API key)
- Tool calls through `/v1/messages` against a real model (translation is unit-tested, and the only local model tried, `llama3`, does not support tools)
- An OpenAI adapter
- Exact provider tokenizers (token counts are learned estimates)
- Streaming requests do not yet feed the learned token counts

---

## License

All rights reserved. © 2026 [Aryan Raj](https://github.com/ARYANRAJ1121). The source is visible for reading and evaluation only. Copying, modifying, redistributing or running it as a service requires written permission. See [LICENSE](LICENSE).
