<div align="center">

<img src="docs/assets/hero.svg" alt="COALAI: one endpoint in front of every model" width="100%">

<br><br>

**One OpenAI-compatible endpoint in front of every model, with the controls a team needs: budgets, allowlists, failover, and an audit trail.**

<br>

[![CI](https://github.com/ARYANRAJ1121/COALAI/actions/workflows/ci.yml/badge.svg)](https://github.com/ARYANRAJ1121/COALAI/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![OpenAI compatible](https://img.shields.io/badge/API-OpenAI--compatible-10a37f)
![Anthropic format](https://img.shields.io/badge/API-Anthropic--format-d97757)
![License: All rights reserved](https://img.shields.io/badge/license-all%20rights%20reserved-red)

[**Live site**](https://coalai-site.vercel.app) &nbsp;·&nbsp; [**Live demo**](https://coalai-site.vercel.app/#live) &nbsp;·&nbsp; [**Quickstart**](#quickstart) &nbsp;·&nbsp; [**API reference**](#api-reference) &nbsp;·&nbsp; [**Deploy**](docs/deploy-render-vercel.md) &nbsp;·&nbsp; [**Design**](docs/high-level-design.md)

</div>

<br>

## Point your app at COALAI. Change nothing else.

Your apps keep the client they already have. COALAI decides which model answers, stops a request that would break a tenant's budget, falls back when a provider fails, and records every request with its cost.

```python
from openai import OpenAI

client = OpenAI(base_url="https://your-gateway.example.com/v1", api_key="coal_sk_...")

reply = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Explain circuit breakers in one paragraph."}],
)
print(reply.choices[0].message.content)
```

Prefer the Anthropic SDK? The same gateway speaks that format too. See [Anthropic-format endpoint](#anthropic-format-endpoint).

<br>

## What you get

<table>
<tr>
<td width="33%" valign="top">

### Spend with a ceiling
A monthly budget per tenant, a `402` when it is used up, and a worst-case hold in Redis so overlapping requests cannot overshoot the cap together.

</td>
<td width="33%" valign="top">

### Stay up when a provider is down
An ordered chain with circuit breakers: **Ollama**, then **Groq**, then **OpenRouter**. Each company can set its own order, including **Anthropic**.

</td>
<td width="33%" valign="top">

### Know who used what
A two-phase usage ledger in Postgres, a reconciler for requests that never finished, and optional monthly roll-ups of old rows.

</td>
</tr>
<tr>
<td width="33%" valign="top">

### Per-tenant control
Keys, rate limits per minute and per day, model allowlists that also limit routing, instant key revocation, and tenant suspension.

</td>
<td width="33%" valign="top">

### Cheaper by design
Local models at $0.00, an exact response cache, learned token counts, a context-window guard, and compressed cache entries.

</td>
<td width="33%" valign="top">

### Built to be operated
Prometheus `/metrics`, `/health`, `/ready`, structured JSON logs, W3C trace propagation, and a built-in web console.

</td>
</tr>
</table>

<br>

## How a request flows

<div align="center">
<img src="docs/assets/pipeline.svg" alt="A request passes through authentication, rate limit, idempotency, model policy, cache, budget, routing and the ledger" width="100%">
</div>

| # | Step | What happens |
|---|---|---|
| 1 | **Authenticate** | API key lookup, cached in Redis, instantly revocable |
| 2 | **Rate limit** | Requests per minute and per day. Fails closed |
| 3 | **Idempotency** | Duplicate and replay protection |
| 4 | **Model policy** | Tenant allowlist and the model registry |
| 5 | **Exact cache** | Deterministic requests, or opt in with `X-COALAI-Cache: any`. Fails open |
| 6 | **Budget** | Monthly cap, `402` when used up, worst-case cost reserved in Redis |
| 7 | **Route** | Tenant route order or the global chain, with circuit breakers |
| 8 | **Ledger** | Two-phase usage record, cost engine, stale-request reconciler |

The answer comes back OpenAI-shaped, plus a `coalai` block that says which provider answered, why, and what it cost. A deeper walkthrough is in [docs/high-level-design.md](docs/high-level-design.md).

<br>

## Failover you can see

<div align="center">
<img src="docs/assets/failover.svg" alt="When the first provider times out its circuit opens and the request is answered by the next provider" width="100%">
</div>

Every response says what happened. `coalai.routing_reason` is `primary_target` when the first choice answered, or something like `fallback_groq:...` when it did not.

Each company can override the global chain with its own order of `provider:model` targets, set with the [provisioning CLI](#provisioning-cli). The Anthropic (Claude) adapter is opt-in and not part of the global chain. Companies reach it through their own route order. It is tested with mocks only so far.

<br>

## Live demo

The website is deployed on **Vercel** and talks to a gateway deployed on **Render**.

- **Site:** https://coalai-site.vercel.app
- The **Live demo** section sends a message through the real gateway. The request is authenticated, rate limited, routed, and logged like any other.
- The demo uses a public key with tight limits: 20 requests a minute, 200 a day, and only two models allowed.

The hosted gateway runs on free plans, so expect two things: the first request after 15 idle minutes can take up to a minute while the service wakes up, and the free Postgres database is deleted 30 days after creation. Ollama cannot run on Render, so the hosted gateway answers through Groq. See [Deploying to Render and Vercel](docs/deploy-render-vercel.md).

<br>

## Quickstart

**You need:** [Docker](https://www.docker.com/) with Compose, and Python 3.11+.

### 1. Configure secure local secrets

```powershell
# Windows PowerShell
Copy-Item .env.example .env
# macOS / Linux: cp .env.example .env
```

Set unique values for `POSTGRES_PASSWORD`, `REDIS_PASSWORD`, and `GRAFANA_ADMIN_PASSWORD` in `.env`. Use URL-safe random strings so they can be embedded in the database and Redis URLs. Generate the Prometheus scrape token once with:

```bash
python scripts/create_metrics_secret.py
```

The generated `.secrets/metrics_token` is ignored by Git and mounted into the gateway and Prometheus containers. Compose services bind to localhost by default. Set `CORS_ALLOWED_ORIGINS` only to trusted browser origins if needed.

### 2. Start infrastructure services

```bash
docker compose up -d postgres redis ollama
```

### 3. Pull a local model

```bash
docker exec coalai_ollama ollama pull llama3.2:3b
```

### 4. Set up a virtual environment and install

```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install -e ".[dev]"
```

### 5. Run migrations and provision a tenant

```bash
alembic upgrade head

# Create tenant and generate an API key
python scripts/provision.py create --name "my-app" --rpm 60 --rpd 10000
```

> **Note:** The provisioning tool prints your API key (`coal_sk_...`) **once**. Store it securely. COALAI hashes keys with SHA-256 and cannot show the raw key again.

### 6. Start the gateway

```bash
uvicorn coalai.main:app --reload --port 8000
```

Open the built-in chat console at **http://localhost:8000/console**, paste your API key, pick a model, and start chatting. See [Web console](#web-console).

<br>

## API reference

### Chat completions: `POST /v1/chat/completions`

Accepts standard OpenAI chat completion payloads, with streaming, tool calling, and COALAI extensions.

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

<details>
<summary><b>Example response</b></summary>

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

</details>

`estimated_cost_usd` is `0.0` for local Ollama and explicitly free models, a calculated amount when a cloud model has a configured rate, and `null` when pricing is unknown. A tenant with a monthly budget cannot use a route whose price is unknown, because the gateway cannot safely enforce that cap.

For single-host TLS deployment, secret-file configuration, backups, migrations, and load checks, see [Production deployment](docs/production-deployment.md).

### List models: `GET /v1/models`

Returns the models registered and accessible to the calling tenant, filtered by the tenant's allowlist.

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

### Health and observability

- `GET /health`: liveness probe (HTTP 200 when the service is running).
- `GET /ready`: readiness probe (checks the PostgreSQL pool and Redis connectivity).
- `GET /metrics`: Prometheus metrics (request counters, latencies, token consumption, fallback events).

### Anthropic-format endpoint

`POST /v1/messages` (streaming and buffered, tool use, system prompts) and `POST /v1/messages/count_tokens` let the Anthropic SDKs, and tools that speak that format, use COALAI with the same auth, limits, budget, routing and ledger.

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

Both `x-api-key` and `Authorization: Bearer` work, so tools configured with `ANTHROPIC_BASE_URL` (and a token or key) can point at COALAI. A model name starting with `claude` routes as `default`, and the response names the model that really answered. Images and documents are not supported. Errors use Anthropic's error format.

Tested with the official Anthropic Python SDK against local models: `llama3` for plain and streaming chat, and `llama3.1:8b` for tool use (a tool call, a tool result sent back, streamed tool calls and a forced `tool_choice` all passed). Not yet tested against Claude itself.

### Errors and status codes

All errors return structured JSON with an `error_type`, a descriptive `message`, and a correlation `request_id`:

```json
{
  "error": {
    "error_type": "rate_limited",
    "message": "Rate limit exceeded: 65/60 requests per minute",
    "request_id": "902d1891-b3b0-4663-8a35-4309a6ee6302"
  }
}
```

| HTTP status | Error type | Scenario |
|---|---|---|
| `401 Unauthorized` | `authentication_failed` | Missing, malformed, or revoked API key |
| `402 Payment Required` | `budget_exceeded` | Tenant monthly spending limit reached |
| `403 Forbidden` | `model_access_denied` | Model not permitted in the tenant's allowlist |
| `404 Not Found` | `model_not_found` | Requested model disabled or unregistered |
| `409 Conflict` | `idempotency_conflict` | Key is in flight, reused with a different payload, or the original was a non-replayable stream |
| `429 Too Many Requests` | `rate_limited` / `daily_quota_exceeded` | Tenant exceeded the minute (RPM) or daily (RPD) quota |
| `503 Service Unavailable` | `all_providers_failed` / `accounting_write_failed` | All fallback tiers failed or the ledger could not be persisted |
| `504 Gateway Timeout` | `provider_timeout` | Provider did not respond within the configured timeout |

<br>

## Configure providers

Ollama is enabled by default. Enable hosted cloud fallbacks by setting their keys in `.env`:

```dotenv
# Cloud tier 2: Groq (fast open models)
GROQ_ENABLED=true
GROQ_API_KEY=gsk_your_groq_api_key
GROQ_DEFAULT_MODEL=openai/gpt-oss-20b

# Cloud tier 3: OpenRouter (broad model aggregator and emergency fallback)
OPENROUTER_ENABLED=true
OPENROUTER_API_KEY=sk-or-v1-your_openrouter_api_key
OPENROUTER_DEFAULT_MODEL=meta-llama/llama-3.1-8b-instruct:free
```

When enabled, requests targeting `"default"` or `llama3.2:3b` fail over across the active providers if a primary tier errors or its circuit breaker trips.

<br>

## Web console

Open **`/console`** on a running gateway for a chat interface built into the service. It has no build step and no external dependencies.

- Paste an API key to connect. The key stays in the page. Tick *Keep for this browser tab only* to keep it across reloads in that tab.
- Pick one of the models your key is allowed to use.
- Chat with streamed or buffered replies. Each reply shows token counts and the routing reason.
- Press **Stop** to cancel a reply, or **Enter** to send (**Shift+Enter** for a new line). If a request fails, your text is restored so you can resend.

The console is served only from a fixed allowlist of files, with a strict Content-Security-Policy (no inline scripts, no framing). It calls the same `/v1` endpoints as any other client.

<br>

## Provisioning CLI

Use `scripts/provision.py` to manage tenants and API keys.

<details>
<summary><b>Show all commands</b></summary>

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

</details>

An empty allowlist means the tenant can use every routable model. Changing a tenant's allowlist takes effect when its cached key entry is refreshed (up to `API_KEY_CACHE_TTL_SECONDS`, 300 seconds by default).

<br>

## Under the hood

<details>
<summary><b>Money: budgets, reservation, accounting, retention</b></summary>

<br>

- **Monthly budget enforcement.** Tenant spending limits are enforced at ingress with `402 Payment Required`. A per-request check caps what a fallback may spend against the remaining budget.
- **Budget reservation.** Before a provider call, the request's worst-case cost is held against the tenant's remaining monthly budget in Redis, so requests that overlap cannot overshoot the cap together. The hold is released when the call or stream ends and expires by itself if the process dies. If Redis is down, the older ledger-only check applies. Tested on a real Redis, including 10 concurrent requests.
- **Durable two-phase accounting.** Non-streaming requests persist before returning. Streaming requests insert a `PENDING` record before the first SSE chunk and finalize as `CONFIRMED`, `CANCELLED`, or `FAILED`.
- **Ledger retention.** Optional (`LEDGER_RETENTION_DAYS`, off by default): finished rows older than the window are folded into monthly totals per tenant, provider and model, then deleted in one atomic statement. The current month and in-progress rows are never touched. Run on a real Postgres in testing.

</details>

<details>
<summary><b>Speed and cost: caching, tokens, context</b></summary>

<br>

- **Exact response cache.** Deterministic, non-streaming requests (`temperature=0` or a supplied `seed`) can be served from a tenant-scoped Redis cache. Cache hits incur no estimated provider cost, and caching fails open if Redis is unavailable. Send `X-COALAI-Cache: any` to opt in for sampled requests too: identical prompts then get the same stored answer, and the response carries `X-COALAI-Cache: hit` or `miss`.
- **Learned token counts.** Token estimates start from a fixed guess and then learn each model's real characters-per-token ratio from provider-reported usage, so budget checks and trimming are less wasteful (and safer for code and non-English text).
- **Context-window guard.** A route whose context window is too small for the conversation is skipped, so the request falls through to a larger model. Optionally, old turns are dropped, or summarized by a zero-cost local model, to fit. Both are off by default, and the response reports the tokens saved.
- **Idempotency protection.** Pass `coalai_idempotency_key` to avoid duplicate executions. Successful buffered responses up to 256 KiB replay for 24 hours when retried with the same key and payload. Reusing a key with a different payload returns 409. Streaming and larger responses are deduplicated but not replayable.

</details>

<details>
<summary><b>Governance and safety</b></summary>

<br>

- **Multi-tenant governance.** Dual-window rate limits (RPM and RPD), database-backed model allowlists that apply to the models a request can be routed to, and instant API key revocation and tenant suspension, both evicted from the Redis cache immediately.
- **Production request controls.** Configurable CORS origins, W3C `traceparent` propagation to providers, and graceful HTTP and SSE draining on shutdown.
- **Credential hygiene.** Provider keys are trimmed on load, and credentials (Groq, OpenRouter, Anthropic and COALAI key formats, and `Bearer` or `x-api-key` values) are redacted from error text returned to callers.
- **Abuse limits.** Request bodies over `MAX_REQUEST_BODY_BYTES` (2 MiB by default) get a `413` before they are read into memory, and a request may carry at most 2000 messages, 128 tools and 16 stop sequences. Lookups for API keys that do not exist are capped at `AUTH_FAILURE_LIMIT_PER_SECOND` (20 by default) across all instances, so a flood of random keys cannot use up the database connections. Keys that are already cached keep working during a flood. The API schema at `/openapi.json` is served only when `APP_DEBUG` is on.
- **Observability.** Prometheus `/metrics`, `/health`, and `/ready` probes with structured JSON logs.

</details>

<details>
<summary><b>For coding agents: project memory</b></summary>

<br>

`scripts/project_memory.py` builds a small code graph plus markdown task, decision and rule files, so an agent starts a session with a short brief (a few hundred tokens) instead of re-reading the source.

</details>

<br>

## Verified so far

| What | How it was checked |
|---|---|
| Unit tests | **322** tests, no external services needed |
| Database migrations | All 6 apply, and the last two roll back and forward again, on a throwaway **Postgres 16** |
| Ledger retention and budget query | Run against seeded data on that Postgres, including the index the planner chose |
| Budget reservation | A real **Redis 7.4**: 10 concurrent $0.30 requests against a $1.00 limit let exactly 3 through, and it fails open when Redis is stopped |
| Full stack | Gateway, Postgres, Redis and a local Ollama `llama3`: 20 checks passed, covering auth, caching, streaming, the ledger, idempotency, limits, allowlist, and the budget `402` |
| Anthropic-format endpoint | The official Anthropic Python SDK against local models, including tool use on `llama3.1:8b` |
| Abuse limits | A 30 MB upload with and without `Content-Length` gets a clean `413` from a real server, and 300 random keys against a real Postgres and Redis were mostly refused without a database lookup while a cached key kept working |

These checks ran on local Docker containers and local models. They are not load tests, and they did not use Claude.

<br>

## Testing

```bash
# Unit tests (322 tests, about 35s, no external dependencies required)
pytest tests/unit/ -v --tb=short

# Integration tests (requires PostgreSQL and Redis)
pytest tests/integration/ -m integration -v
```

<br>

## Status

| Milestone | Status | Key features |
|---|---|---|
| **Test foundation and provider verification** | ✅ Completed | OpenRouter adapter tests, regression suite, fallback verification |
| **Model policy and tenant controls** | ✅ Completed | Daily RPD quotas, tenant model allowlist, idempotency protection, key revocation |
| **Cost engine and ledger recovery** | ✅ Completed | Real-time token pricing, monthly budget caps, two-phase stream accounting, stale reconciler |
| **Dynamic routing and API expansion** | ✅ Completed | `GET /v1/models` catalog, tool and function calling, explainable `routing_reason` |
| **Caching and production hardening** | ⏳ In progress | Exact cache with savings metrics, Redis-shared circuit state, CORS, W3C trace propagation, and shutdown draining; full OpenTelemetry spans remain |
| **Operator experience** | ✅ Completed | Built-in web console, immediate tenant suspension, database-backed model allowlists |
| **Routing and hosted deployment** | ✅ Completed | Per-company route order, per-request budget guard, allowlist applied to routing, Anthropic adapter (mock-tested), Render and Vercel deployment with a live demo |
| **Cost and memory efficiency** | ✅ Completed | Budget reservation, context-window guard, learned token counts, compressed cache entries, ledger retention, opt-in caching for sampled requests, project memory tool |

### Not yet built

- Row-level security for tenant data isolation
- Full OpenTelemetry spans and exporter
- Embeddings endpoint
- Admin UI for tenant management (the CLI covers this for now)
- Pricing for Groq models beyond `openai/gpt-oss-120b` and `openai/gpt-oss-20b`
- Claude pricing: a tenant with a monthly budget is refused on Claude routes until rates are configured
- Live testing of the Anthropic adapter (it passes mock tests only; a check script is ready in `scripts/check_anthropic.py`, and it needs an Anthropic API key)
- Tool calls through `/v1/messages` against Claude, and multi-step tool chains (single tool round trips pass on a local `llama3.1:8b`)
- An OpenAI adapter
- Exact provider tokenizers (token counts are learned estimates)
- Streaming requests do not yet feed the learned token counts

<br>

## License

All rights reserved. © 2026 [Aryan Raj](https://github.com/ARYANRAJ1121). The source is visible for reading and evaluation only. Copying, modifying, redistributing or running it as a service requires written permission. See [LICENSE](LICENSE).

<sub>COALAI is an independent project. OpenAI and Anthropic are trademarks of their respective owners, and COALAI is not affiliated with either. "OpenAI-compatible" and "Anthropic-format" describe the request shapes the gateway accepts.</sub>
