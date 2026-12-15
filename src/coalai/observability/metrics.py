"""
Prometheus metrics for COALAI — Milestone 2.

All metrics are defined here as module-level singletons.
No other module imports prometheus_client directly.

Usage pattern:
    from coalai.observability.metrics import record_request_complete
    record_request_complete(ctx, status="success")

Design rules:
  - Labels must be low-cardinality (no request_id, no raw content).
  - Tenant identifiers are excluded from metric labels to protect tenant
    identity and avoid unbounded tenant cardinality.
  - All record_* functions are synchronous and non-blocking.
    They never raise — a metrics failure must never affect a request.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

if TYPE_CHECKING:
    from coalai.models.contracts import PipelineContext

# ── Latency buckets (seconds) ─────────────────────────────────────────────────
# Tuned for LLM workloads: from sub-100ms (cache hit) to 120s (long generation)
_LATENCY_BUCKETS = (
    0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0
)

_TTFT_BUCKETS = (
    0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0
)

_TOKEN_BUCKETS = (
    10, 50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000
)

# ── Request metrics ───────────────────────────────────────────────────────────

requests_total = Counter(
    "coalai_requests_total",
    "Total number of COALAI requests by outcome.",
    ["model", "provider", "status"],   # status: success | error_type
)

request_duration_seconds = Histogram(
    "coalai_request_duration_seconds",
    "End-to-end gateway latency (client in → response out).",
    ["model", "provider", "stream"],
    buckets=_LATENCY_BUCKETS,
)

provider_latency_seconds = Histogram(
    "coalai_provider_latency_seconds",
    "Time spent waiting for the provider (excludes gateway overhead).",
    ["provider", "model"],
    buckets=_LATENCY_BUCKETS,
)

# ── Token metrics ─────────────────────────────────────────────────────────────

tokens_total = Counter(
    "coalai_tokens_total",
    "Total tokens processed (input and output separately).",
    ["model", "provider", "token_type"],   # token_type: input | output
)

tokens_per_request = Histogram(
    "coalai_tokens_per_request",
    "Token count distribution per request.",
    ["model", "token_type"],
    buckets=_TOKEN_BUCKETS,
)

# ── Context-window guard ─────────────────────────────────────────────────────

context_events_total = Counter(
    "coalai_context_events_total",
    "Context-window guard events.",
    ["event"],  # skipped | compacted | summary_built | summary_cache_hit | summary_failed
)

context_tokens_saved_total = Counter(
    "coalai_context_tokens_saved_total",
    "Estimated prompt tokens removed by context compaction (estimate, not billed usage).",
)


def record_context_event(event: str) -> None:
    context_events_total.labels(event=event).inc()


def record_context_tokens_saved(tokens: int) -> None:
    if tokens > 0:
        context_tokens_saved_total.inc(tokens)


# ── Streaming metrics ─────────────────────────────────────────────────────────

ttft_seconds = Histogram(
    "coalai_ttft_seconds",
    "Time-to-first-token for streaming requests.",
    ["provider", "model"],
    buckets=_TTFT_BUCKETS,
)

# ── Reliability metrics ───────────────────────────────────────────────────────

retry_attempts_total = Counter(
    "coalai_retry_attempts_total",
    "Number of provider retry attempts.",
    ["provider", "error_type"],
)

provider_errors_total = Counter(
    "coalai_provider_errors_total",
    "Provider errors by type (after all retries exhausted).",
    ["provider", "error_type"],
)

# ── Cache metrics (prep for M3) ───────────────────────────────────────────────

cache_hits_total = Counter(
    "coalai_cache_hits_total",
    "Cache hits by cache type.",
    ["cache_type"],   # exact | semantic
)

cache_misses_total = Counter(
    "coalai_cache_misses_total",
    "Cache misses by cache type.",
    ["cache_type"],
)

# ── Infrastructure health metrics ─────────────────────────────────────────────

redis_failures_total = Counter(
    "coalai_redis_failures_total",
    "Redis operation failures by use case (fail-open incidents).",
    ["use_case", "operation"],   # operation: get | set | incr | delete
)

accounting_failures_total = Counter(
    "coalai_accounting_failures_total",
    "Accounting write failures (triggers 503 for confirmed, logged for pending confirm).",
    ["phase"],   # confirmed | pending | confirm
)

auth_cache_hits_total = Counter(
    "coalai_auth_cache_hits_total",
    "Auth key cache hits (Redis fast path).",
)

auth_cache_misses_total = Counter(
    "coalai_auth_cache_misses_total",
    "Auth key cache misses (fell back to Postgres).",
)

rate_limit_exceeded_total = Counter(
    "coalai_rate_limit_exceeded_total",
    "Rate limit rejections.",
)

# ── Active requests gauge ─────────────────────────────────────────────────────

active_requests = Gauge(
    "coalai_active_requests",
    "Number of requests currently in-flight.",
)


# ── High-level record helpers ─────────────────────────────────────────────────


def record_request_complete(ctx: "PipelineContext", *, status: str) -> None:
    """
    Record all metrics for a completed request.

    Call this once per request after the response has been sent.
    status = "success" | error_type string (e.g. "provider_timeout")
    Never raises — metric failures must not affect request handling.
    """
    try:
        provider = ctx.result.provider_used if ctx.result else (ctx.selected_provider or "unknown")
        model = ctx.result.model_used if ctx.result else (ctx.selected_model or ctx.model_hint or "unknown")
        stream = str(ctx.stream).lower()

        # Request counter
        requests_total.labels(
            model=model,
            provider=provider,
            status=status,
        ).inc()

        # Latency histograms
        total_latency = ctx.total_latency_ms / 1000.0
        if total_latency > 0:
            request_duration_seconds.labels(
                model=model, provider=provider, stream=stream
            ).observe(total_latency)

        if ctx.result or ctx.provider_started_at:
            prov_latency = ctx.provider_latency_ms / 1000.0
            if prov_latency > 0:
                provider_latency_seconds.labels(
                    provider=provider, model=model
                ).observe(prov_latency)

        # Token counters (buffered and streaming requests).
        if ctx.input_tokens:
            tokens_total.labels(
                model=model, provider=provider, token_type="input"
            ).inc(ctx.input_tokens)
            tokens_per_request.labels(model=model, token_type="input").observe(ctx.input_tokens)

        if ctx.output_tokens:
            tokens_total.labels(
                model=model, provider=provider, token_type="output"
            ).inc(ctx.output_tokens)
            tokens_per_request.labels(model=model, token_type="output").observe(ctx.output_tokens)

        # TTFT (streaming only).
        if ctx.stream and ctx.first_token_at and ctx.provider_started_at:
            ttft_ms = (ctx.first_token_at - ctx.provider_started_at).total_seconds() * 1000.0
            ttft_seconds.labels(provider=provider, model=model).observe(ttft_ms / 1000.0)

    except Exception:
        # Metrics must never crash a request
        pass


def record_retry(*, provider: str, error_type: str) -> None:
    """Record a single retry attempt."""
    try:
        retry_attempts_total.labels(provider=provider, error_type=error_type).inc()
    except Exception:
        pass


def record_provider_error(*, provider: str, error_type: str) -> None:
    """Record a terminal provider error (after all retries)."""
    try:
        provider_errors_total.labels(provider=provider, error_type=error_type).inc()
    except Exception:
        pass


def record_redis_failure(*, use_case: str, operation: str) -> None:
    """Record a Redis fail-open incident."""
    try:
        redis_failures_total.labels(use_case=use_case, operation=operation).inc()
    except Exception:
        pass


def record_accounting_failure(*, phase: str) -> None:
    """Record an accounting write failure."""
    try:
        accounting_failures_total.labels(phase=phase).inc()
    except Exception:
        pass


def record_rate_limit_exceeded(*, tenant_id: str) -> None:
    """Record a rate-limit rejection without labeling it by tenant."""
    try:
        rate_limit_exceeded_total.inc()
    except Exception:
        pass


def record_cache_hit(*, cache_type: str) -> None:
    """Record a response cache hit."""
    try:
        cache_hits_total.labels(cache_type=cache_type).inc()
    except Exception:
        pass


def record_cache_miss(*, cache_type: str) -> None:
    """Record a response cache miss."""
    try:
        cache_misses_total.labels(cache_type=cache_type).inc()
    except Exception:
        pass


# ── Cache cost savings ────────────────────────────────────────────────────────

cache_saved_tokens_total = Counter(
    "coalai_cache_saved_tokens_total",
    "Tokens saved by cache hits.",
    ["cache_type", "token_type"],
)

cache_saved_cost_usd_total = Counter(
    "coalai_cache_saved_cost_usd_total",
    "Estimated cost saved by cache hits in USD.",
    ["cache_type"],
)

cache_saved_latency_seconds = Histogram(
    "coalai_cache_saved_latency_seconds",
    "Provider latency avoided by cache hits.",
    ["cache_type"],
    buckets=_LATENCY_BUCKETS,
)


def record_cache_savings(
    *,
    cache_type: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float | None,
    saved_latency_ms: float = 0.0,
) -> None:
    """Record tokens and cost saved by a cache hit."""
    try:
        cache_saved_tokens_total.labels(cache_type=cache_type, token_type="input").inc(input_tokens)
        cache_saved_tokens_total.labels(cache_type=cache_type, token_type="output").inc(output_tokens)
        if cost_usd is not None and cost_usd > 0:
            cache_saved_cost_usd_total.labels(cache_type=cache_type).inc(cost_usd)
        if saved_latency_ms > 0:
            cache_saved_latency_seconds.labels(cache_type=cache_type).observe(
                saved_latency_ms / 1000.0
            )
    except Exception:
        pass


def get_metrics_response() -> tuple[bytes, str]:
    """Return (content, content_type) for the /metrics endpoint."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
