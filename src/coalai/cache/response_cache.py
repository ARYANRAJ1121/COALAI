"""
Exact-match response cache backed by Redis.

Design:
  - Cache key = SHA-256(tenant_id, model, messages, tools, stop, seed)
  - Only caches deterministic requests: temperature == 0 or seed is set
  - Fail-open: Redis errors are swallowed and treated as cache misses
  - TTL is configurable via CACHE_TTL_SECONDS (default 3600)
  - Cached data is stored as JSON-serialized ExecutionResult fields

Non-goals (Phase 5):
  - Semantic caching (Phase 6+ stretch goal)
  - Cross-tenant cache sharing (security boundary)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from coalai.cache.redis_client import redis_get, redis_set
from coalai.config import settings
from coalai.models.contracts import ExecutionResult, FinishReason, PipelineContext
from coalai.observability.logging import get_logger
from coalai.observability.metrics import record_cache_hit, record_cache_miss

log = get_logger(__name__)


def compute_cache_key(
    tenant_id: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    stop: list[str] | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    route_targets: list[dict[str, str]] | None = None,
) -> str:
    """
    Compute a deterministic SHA-256 cache key.

    The key is scoped to a tenant so tenants cannot read each other's caches.
    """
    payload = {
        "tenant_id": tenant_id,
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "stop": stop,
        "seed": seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "route_targets": route_targets,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"coal:cache:exact:{digest}"


def is_cacheable(ctx: PipelineContext) -> bool:
    """Allow only deterministic, non-streaming requests into the response cache."""
    return not ctx.stream and (ctx.seed is not None or ctx.temperature == 0.0)


def cache_key_for_request(
    ctx: PipelineContext,
    *,
    model: str,
    route_targets: list[dict[str, str]],
) -> str:
    """Build a key from every request setting that can affect the completion."""
    if ctx.tenant_context is None:
        raise ValueError("Tenant authentication must complete before cache key creation")
    messages = [
        {
            "role": message.role,
            "content": message.content,
            "name": message.name,
            "tool_calls": message.tool_calls,
            "tool_call_id": message.tool_call_id,
        }
        for message in ctx.messages
    ]
    return compute_cache_key(
        str(ctx.tenant_context.tenant_id),
        model,
        messages,
        tools=ctx.tools,
        tool_choice=ctx.tool_choice,
        stop=ctx.stop,
        seed=ctx.seed,
        temperature=ctx.temperature,
        max_tokens=ctx.max_tokens,
        route_targets=route_targets,
    )


def _is_cacheable(temperature: float | None, seed: int | None) -> bool:
    """
    A request is cacheable only when the output is deterministic:
      - temperature == 0 (greedy decoding), OR
      - seed is explicitly provided (reproducible sampling)
    """
    if seed is not None:
        return True
    if temperature is not None and temperature == 0.0:
        return True
    return False


async def get_cached_response(key: str) -> dict[str, Any] | None:
    """
    Look up a cached response by key.

    Returns the deserialized response dict on hit, None on miss or error.
    """
    if not settings.cache_enabled:
        return None

    try:
        raw = await redis_get(key, use_case="response_cache")
    except Exception as exc:
        log.warning("response_cache_lookup_failed", key=key, error=str(exc))
        record_cache_miss(cache_type="exact")
        return None
    if raw is None:
        record_cache_miss(cache_type="exact")
        return None

    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Cached response must be a JSON object")
        deserialize_result(data)
        if float(data.get("provider_latency_ms", 0.0)) < 0:
            raise ValueError("Cached provider latency cannot be negative")
        record_cache_hit(cache_type="exact")
        log.debug("response_cache_hit", key=key)
        return data
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        log.warning("response_cache_deserialize_failed", key=key, error=str(exc))
        record_cache_miss(cache_type="exact")
        return None


async def set_cached_response(
    key: str,
    response_data: dict[str, Any],
    *,
    ttl_seconds: int | None = None,
) -> None:
    """
    Store a response in the cache.

    Serializes the response dict as JSON and stores with TTL.
    Failure is silently swallowed (fail-open).
    """
    if not settings.cache_enabled:
        return

    ttl = settings.cache_ttl_seconds if ttl_seconds is None else ttl_seconds
    if ttl <= 0:
        return
    try:
        raw = json.dumps(response_data, separators=(",", ":"))
        stored = await redis_set(key, raw, ttl_seconds=ttl, use_case="response_cache")
        if stored:
            log.debug("response_cache_stored", key=key, ttl=ttl)
    except Exception as exc:
        log.warning("response_cache_store_failed", key=key, error=str(exc))


def serialize_result(result: ExecutionResult, *, fallback_triggered: bool) -> dict[str, Any]:
    """Store only stable completion data; request and trace IDs are regenerated per hit."""
    return {
        "content": result.content,
        "finish_reason": result.finish_reason.value,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "provider_used": result.provider_used,
        "model_used": result.model_used,
        "attempt_number": result.attempt_number,
        "provider_latency_ms": result.provider_latency_ms,
        "tool_calls": result.tool_calls,
        "fallback_triggered": fallback_triggered,
    }


def deserialize_result(data: dict[str, Any]) -> ExecutionResult:
    """Rebuild a successful result with zero provider time for a cache hit."""
    now = datetime.now(timezone.utc)
    try:
        return ExecutionResult(
            success=True,
            content=data.get("content"),
            finish_reason=FinishReason(data["finish_reason"]),
            input_tokens=int(data["input_tokens"]),
            output_tokens=int(data["output_tokens"]),
            provider_used=str(data["provider_used"]),
            model_used=str(data["model_used"]),
            provider_request_id=None,
            execution_started_at=now,
            execution_completed_at=now,
            # No provider attempt is made for a cache hit.
            attempt_number=0,
            tool_calls=data.get("tool_calls"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Cached completion has an invalid shape") from exc
