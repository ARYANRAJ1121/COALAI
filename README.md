<div align="center">

# COALAI

**A cost-aware gateway for LLM applications**

Route OpenAI-compatible chat requests through local or optional hosted models, with tenant keys, quotas, retries, provider fallback, and durable usage records.

[![CI](https://github.com/ARYANRAJ1121/COALAI/actions/workflows/ci.yml/badge.svg)](https://github.com/ARYANRAJ1121/COALAI/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

</div>

---

## Why COALAI?

Every AI application eventually needs provider routing, access control, quotas, reliability handling, and usage tracking. COALAI puts those concerns behind one API so an application can call a single gateway instead of integrating each provider directly.

- **OpenAI-compatible chat endpoint** — use the familiar `/v1/chat/completions` request format.
- **Local-first inference** — Ollama runs models on your machine; development can run without paid inference APIs.
- **Optional provider fallback** — enable Groq or OpenRouter and route the default model through an ordered chain.
- **Tenant API keys and rate limits** — provision keys with per-tenant request limits.
- **Durable usage accounting** — non-streaming requests are recorded before success is returned; streaming requests start with a pending record and are finalized after completion.
- **Reliability and visibility** — retries, circuit breaking, structured logs, Prometheus metrics, and Grafana dashboards.

> COALAI is an active, early-stage project. Some features in the roadmap are partial or planned; see [Project status](#project-status).

## How it fits together

```text
Your app ── OpenAI-compatible API ──> COALAI ──> Ollama (local)
                                         ├─────> Groq (optional)
                                         └─────> OpenRouter (optional)

                         PostgreSQL: tenants and usage records
                         Redis: cache and rate-limit support
```

COALAI can run entirely on local inference with Ollama. PostgreSQL and Redis are used by the gateway infrastructure. Hosted providers are optional and require their own credentials and are subject to their providers' terms and limits.

## Quickstart

### Requirements

- Docker with Docker Compose
- Python 3.11 or newer
- Enough memory and disk space for the Ollama model you choose

### 1. Start the dependencies

```bash
docker compose up -d postgres redis ollama
```

### 2. Download a local model

```bash
docker exec coalai_ollama ollama pull llama3.2:3b
```

For a smaller model, try `qwen2.5:0.5b` if it is available for your hardware.

### 3. Install COALAI and configure it

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate

python -m pip install -e ".[dev]"
Copy-Item .env.example .env  # PowerShell
```

On macOS or Linux, use `cp .env.example .env` instead of `Copy-Item`. The example configuration uses local PostgreSQL, Redis, and Ollama defaults. Adjust `.env` if your setup differs.

### 4. Migrate the database and create an API key

```bash
alembic upgrade head
python scripts/provision.py --name "my-app"
```

The provisioning command prints the API key once. Save it securely; COALAI stores a hash and cannot show the raw key again.

### 5. Run the gateway

```bash
uvicorn coalai.main:app --reload --port 8000
```

### 6. Send a chat request

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer coal_sk_your_key_here" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:3b",
    "messages": [{"role": "user", "content": "Hello from COALAI"}]
  }'
```

Use `"model": "default"` to select the configured default route. Add `"stream": true` for server-sent event streaming.

## API

### `POST /v1/chat/completions`

Accepts an OpenAI-style chat completion request, including `model`, `messages`, `stream`, `max_tokens`, and `temperature`. Responses include a `coalai` object with request and trace IDs, the provider and model used, fallback status, and latency details.

### Health and metrics

- `GET /health` — process liveness.
- `GET /ready` — readiness status for PostgreSQL and Redis.
- `GET /metrics` — Prometheus metrics.

### Authentication errors

Errors use a consistent structure with an `error_type`, message, and request ID. Common statuses include `401` for invalid API keys, `429` for quota limits, `503` when accounting cannot be durably written or all provider attempts fail, and `504` for provider timeouts.

## Optional hosted providers

Ollama is enabled by default. To add hosted fallbacks, set the provider's `*_ENABLED=true` flag and API key in `.env`:

```dotenv
GROQ_ENABLED=true
GROQ_API_KEY=your_key

OPENROUTER_ENABLED=true
OPENROUTER_API_KEY=your_key
```

The default route is ordered Ollama → Groq → OpenRouter, including only providers that are enabled and configured. Hosted inference is optional; COALAI itself does not provide free API credits, and each provider controls its own model access, quotas, and pricing.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://coalai:coalai@localhost:5432/coalai` | PostgreSQL connection |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_DEFAULT_MODEL` | `llama3.2:3b` | Local default model |
| `GROQ_ENABLED` / `GROQ_API_KEY` | `false` / empty | Optional Groq fallback |
| `OPENROUTER_ENABLED` / `OPENROUTER_API_KEY` | `false` / empty | Optional OpenRouter fallback |
| `PROVIDER_TIMEOUT_SECONDS` | `30.0` | Non-streaming provider timeout |
| `PROVIDER_STREAMING_TIMEOUT_SECONDS` | `300.0` | Streaming provider timeout |
| `RETRY_MAX_ATTEMPTS` | `3` | Retry attempts per route target |
| `APP_DEBUG` | `false` | Debug logging and API docs |

See [`.env.example`](.env.example) for all settings.

## Provisioning

```bash
# Create a tenant and issue its first API key
python scripts/provision.py --name "my-app"

# Customize the key label and tenant limits
python scripts/provision.py --name "my-app" --key-label "dev" --rpm 120 --rpd 50000

# List tenants
python scripts/provision.py --list
```

## Development

```bash
# Unit tests (no external services required)
pytest tests/unit/ -q

# Integration tests (requires PostgreSQL; provider calls are mocked)
pytest tests/integration/ -m integration -q

```

The CI workflow runs unit tests and PostgreSQL-backed integration tests on pushes and pull requests.

## Project status

| Area | Status | Notes |
|---|---|---|
| Gateway, tenant auth, quotas, and accounting | Implemented | OpenAI-compatible chat endpoint; PostgreSQL-backed usage records |
| Local and hosted provider adapters | Implemented | Ollama, Groq, and OpenRouter; hosted providers are opt-in |
| Retries, fallback, and circuit breaking | Implemented / partial | In-process circuit breaker; shared multi-worker state remains future work |
| Metrics and dashboards | Partial | Prometheus and Grafana are included; distributed metrics and OpenTelemetry tracing remain future work |
| Response caching | Planned | Exact-match cache, then semantic cache |
| Tenant budget enforcement | Planned | Monetary budgets and policy controls |
| Admin HTTP API | Planned | Tenant and key management control plane |

See [GitHub issues](https://github.com/ARYANRAJ1121/COALAI/issues) for current work and discussion.

## License

MIT