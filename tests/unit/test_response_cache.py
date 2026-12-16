from __future__ import annotations

import json
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from coalai.cache import response_cache
from coalai.models.contracts import (
    ExecutionResult,
    FinishReason,
    Message,
    PipelineContext,
    TenantContext,
    TenantQuotas,
)


def _context(*, tenant_id: uuid.UUID | None = None, stream: bool = False) -> PipelineContext:
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="0123456789abcdef0123456789abcdef",
        received_at=datetime.now(timezone.utc),
        messages=[Message(role="user", content="same prompt")],
        model_hint="llama3.2:3b",
        stream=stream,
        temperature=0.0,
        tenant_context=TenantContext(
            tenant_id=tenant_id or uuid.uuid4(),
            api_key_id=uuid.uuid4(),
            quotas=TenantQuotas(requests_per_minute=60, requests_per_day=1000),
            enabled_models=[],
        ),
    )


def test_cache_key_is_tenant_scoped_and_covers_generation_options() -> None:
    first = _context(tenant_id=uuid.uuid4())
    same_tenant = _context(tenant_id=first.tenant_context.tenant_id)
    first_key = response_cache.cache_key_for_request(
        first,
        model="llama3.2:3b",
        route_targets=[{"provider": "ollama", "model": "llama3.2:3b"}],
    )
    same_key = response_cache.cache_key_for_request(
        same_tenant,
        model="llama3.2:3b",
        route_targets=[{"provider": "ollama", "model": "llama3.2:3b"}],
    )
    assert first_key == same_key
    assert first_key != response_cache.compute_cache_key(
        "another-tenant",
        "llama3.2:3b",
        [{"role": "user", "content": "same prompt"}],
        temperature=0.0,
    )
    assert first_key != response_cache.compute_cache_key(
        str(first.tenant_context.tenant_id),
        "llama3.2:3b",
        [{"role": "user", "content": "same prompt"}],
        temperature=0.0,
        max_tokens=64,
        route_targets=[{"provider": "ollama", "model": "llama3.2:3b"}],
    )


def test_only_seeded_or_zero_temperature_buffered_requests_are_cacheable() -> None:
    assert response_cache.is_cacheable(_context())
    random_sampling = _context()
    random_sampling.temperature = 0.7
    assert not response_cache.is_cacheable(random_sampling)
    seeded = _context()
    seeded.temperature = 0.7
    seeded.seed = 42
    assert response_cache.is_cacheable(seeded)
    assert not response_cache.is_cacheable(_context(stream=True))


@pytest.mark.asyncio
async def test_cache_lookup_records_hit_and_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(response_cache.settings, "cache_enabled", True)
    valid_payload = {
        "content": "cached",
        "finish_reason": "stop",
        "input_tokens": 3,
        "output_tokens": 2,
        "provider_used": "ollama",
        "model_used": "llama3.2:3b",
        "attempt_number": 1,
        "provider_latency_ms": 10,
        "fallback_triggered": False,
    }
    get = AsyncMock(side_effect=[json.dumps(valid_payload), None])
    monkeypatch.setattr(response_cache, "redis_get", get)

    assert await response_cache.get_cached_response("key") == valid_payload
    assert await response_cache.get_cached_response("missing") is None


@pytest.mark.asyncio
async def test_cache_store_uses_configured_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(response_cache.settings, "cache_enabled", True)
    monkeypatch.setattr(response_cache.settings, "cache_ttl_seconds", 321)
    store = AsyncMock(return_value=True)
    monkeypatch.setattr(response_cache, "redis_set", store)

    await response_cache.set_cached_response("key", {"content": "answer"})

    store.assert_awaited_once()
    assert store.call_args.kwargs["ttl_seconds"] == 321


def test_cached_result_reconstructs_without_a_provider_attempt() -> None:
    now = datetime.now(timezone.utc)
    result = ExecutionResult(
        success=True,
        content="answer",
        finish_reason=FinishReason.STOP,
        input_tokens=8,
        output_tokens=3,
        provider_used="groq",
        model_used="openai/gpt-oss-20b",
        provider_request_id="provider-id",
        execution_started_at=now,
        execution_completed_at=now,
        attempt_number=2,
    )
    stored = response_cache.serialize_result(result, fallback_triggered=True)
    cached = response_cache.deserialize_result(stored)
    assert cached.content == "answer"
    assert cached.provider_used == "groq"
    assert cached.attempt_number == 0
    assert cached.provider_latency_ms == 0


def test_estimated_cost_uses_pricing_and_cache_hits_cost_zero() -> None:
    ctx = _context()
    now = datetime.now(timezone.utc)
    ctx.result = ExecutionResult(
        success=True,
        content="answer",
        finish_reason=FinishReason.STOP,
        input_tokens=1000,
        output_tokens=1000,
        provider_used="groq",
        model_used="openai/gpt-oss-20b",
        provider_request_id=None,
        execution_started_at=now,
        execution_completed_at=now,
    )
    assert ctx.estimated_cost_usd == pytest.approx(0.000375)
    ctx.exact_cache_hit = True
    assert ctx.estimated_cost_usd == 0.0

    ctx.exact_cache_hit = False
    ctx.result = replace(ctx.result, model_used="unknown-cloud-model")
    assert ctx.estimated_cost_usd is None


def test_opt_in_header_allows_sampled_requests_but_never_streams() -> None:
    sampled = _context()
    sampled.temperature = 0.7
    assert not response_cache.is_cacheable(sampled)
    sampled.cache_opt_in = True
    assert response_cache.is_cacheable(sampled)
    streaming = _context(stream=True)
    streaming.cache_opt_in = True
    assert not response_cache.is_cacheable(streaming)


def test_opted_in_key_still_depends_on_temperature_and_tenant() -> None:
    a = _context()
    a.temperature = 0.7
    a.cache_opt_in = True
    b = _context()
    b.temperature = 1.0
    b.cache_opt_in = True
    targets = [{"provider": "ollama", "model": "llama3.2:3b"}]
    key_a = response_cache.cache_key_for_request(a, model="llama3.2:3b", route_targets=targets)
    key_b = response_cache.cache_key_for_request(b, model="llama3.2:3b", route_targets=targets)
    assert key_a != key_b
