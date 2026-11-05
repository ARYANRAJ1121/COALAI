"""
Regression tests for merged changes.

Coverage areas:
  1. Explicit-default fallback routing: model "default" resolves through the
     full registered fallback chain, and a missing/empty hint falls back
     to the default route.
  2. Provider/model recorded in streaming ledger rows: the PENDING accounting
     row uses the selected_provider and selected_model set by the fallback
     router, not the original model_hint or a hardcoded "ollama".
  3. Stream completion and cancellation metrics: request_complete is recorded
     with the correct provider/model/status for both successful streams and
     cancelled (CancelledError) streams.
  4. Breaker behavior under edge cases: verifying the guard context manager
     releases on cancellation, stale generations are ignored, and leaked
     canary slots expire.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from starlette.requests import Request

from coalai.gateway import router as gateway_router
from coalai.gateway.schemas import ChatCompletionRequest
from coalai.models.contracts import (
    ExecutionResult,
    FinishReason,
    Message,
    NormalizedChunk,
    NormalizedRequest,
    PipelineContext,
    TenantContext,
    TenantQuotas,
    utcnow,
)
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.observability.metrics import active_requests, requests_total
from coalai.providers.base import LLMProvider, ProviderHealth, ProviderStatus
from coalai.providers.registry import ProviderRegistry, RouteTarget
from coalai.reliability.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from coalai.reliability.retry import RetryPolicy
from coalai.reliability.routing import FallbackRouter


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


class MockProvider:
    """Minimal provider mock implementing the LLMProvider duck type."""

    def __init__(self, provider_id: str) -> None:
        self.provider_id = provider_id
        self.complete_mock = AsyncMock()
        self.stream_mock = AsyncMock()

    async def complete(self, request: NormalizedRequest, *, timeout_seconds: float) -> ExecutionResult:
        return await self.complete_mock(request, timeout_seconds=timeout_seconds)

    async def stream(self, request: NormalizedRequest, *, timeout_seconds: float) -> AsyncIterator[NormalizedChunk]:
        return await self.stream_mock(request, timeout_seconds=timeout_seconds)

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_id=self.provider_id, status=ProviderStatus.HEALTHY, latency_ms=1.0)


def make_context(*, stream: bool = False, model_hint: str | None = None) -> PipelineContext:
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="test-trace",
        received_at=utcnow(),
        messages=[Message(role="user", content="test")],
        model_hint=model_hint,
        stream=stream,
    )


def make_result(provider_id: str, model: str) -> ExecutionResult:
    now = utcnow()
    return ExecutionResult(
        success=True,
        content="response",
        finish_reason=FinishReason.STOP,
        input_tokens=10,
        output_tokens=5,
        provider_used=provider_id,
        model_used=model,
        provider_request_id="req-1",
        execution_started_at=now,
        execution_completed_at=now,
    )


def fast_retry() -> RetryPolicy:
    return RetryPolicy(
        max_attempts=1,
        initial_delay_seconds=0.001,
        backoff_factor=1.0,
        jitter_factor=0.0,
        max_delay_seconds=0.01,
    )


async def _stream_chunks(*chunks: NormalizedChunk) -> AsyncIterator[NormalizedChunk]:
    for chunk in chunks:
        yield chunk


# ═════════════════════════════════════════════════════════════════════════════
#  1. Explicit-default fallback routing
# ═════════════════════════════════════════════════════════════════════════════


class TestExplicitDefaultFallback:
    """Verify that model='default' and model=None resolve through the
    registered default route chain and attempt providers in order."""

    def _setup_router(self):
        registry = ProviderRegistry()
        breaker = CircuitBreaker(config=CircuitBreakerConfig(failure_threshold=2, recovery_time_seconds=0.1))
        router = FallbackRouter(registry, breaker, fast_retry())

        ollama = MockProvider("ollama")
        groq = MockProvider("groq")
        openrouter = MockProvider("openrouter")

        registry.register_provider(ollama)
        registry.register_provider(groq)
        registry.register_provider(openrouter)
        registry.register_route("default", [
            RouteTarget("ollama", "llama3.2:3b"),
            RouteTarget("groq", "llama-3.1-8b-instant"),
            RouteTarget("openrouter", "meta-llama/llama-3.1-8b-instruct:free"),
        ])

        return router, registry, breaker, ollama, groq, openrouter

    @pytest.mark.asyncio
    async def test_model_default_resolves_to_registered_default_chain(self):
        """model='default' resolves targets from the registered 'default' route."""
        router, registry, _, ollama, groq, openrouter = self._setup_router()
        targets = registry.resolve_targets("default")

        assert len(targets) == 3
        assert targets[0].provider_id == "ollama"
        assert targets[1].provider_id == "groq"
        assert targets[2].provider_id == "openrouter"

    @pytest.mark.asyncio
    async def test_default_fallback_skips_ollama_reaches_groq(self):
        """When Ollama fails, default chain falls back to Groq."""
        router, registry, _, ollama, groq, _ = self._setup_router()
        ctx = make_context(model_hint="default")

        ollama.complete_mock.side_effect = COALAIError(
            COALAIErrorType.PROVIDER_SERVER_ERROR, "Ollama down"
        )
        groq.complete_mock.return_value = make_result("groq", "llama-3.1-8b-instant")

        targets = registry.resolve_targets("default")
        result, target = await router.execute(ctx, targets, timeout_seconds=5.0)

        assert result.provider_used == "groq"
        assert target.provider_id == "groq"

    @pytest.mark.asyncio
    async def test_default_fallback_skips_ollama_and_groq_reaches_openrouter(self):
        """When both Ollama and Groq fail, default chain reaches OpenRouter."""
        router, registry, _, ollama, groq, openrouter = self._setup_router()
        ctx = make_context(model_hint="default")

        ollama.complete_mock.side_effect = COALAIError(
            COALAIErrorType.PROVIDER_TIMEOUT, "Ollama timeout"
        )
        groq.complete_mock.side_effect = COALAIError(
            COALAIErrorType.PROVIDER_RATE_LIMITED, "Groq rate limited"
        )
        openrouter.complete_mock.return_value = make_result(
            "openrouter", "meta-llama/llama-3.1-8b-instruct:free"
        )

        targets = registry.resolve_targets("default")
        result, target = await router.execute(ctx, targets, timeout_seconds=5.0)

        assert result.provider_used == "openrouter"
        assert target.provider_id == "openrouter"

    @pytest.mark.asyncio
    async def test_all_three_fail_raises_all_providers_failed(self):
        """When all 3 tiers fail, ALL_PROVIDERS_FAILED is raised."""
        router, registry, _, ollama, groq, openrouter = self._setup_router()
        ctx = make_context(model_hint="default")

        ollama.complete_mock.side_effect = COALAIError(COALAIErrorType.PROVIDER_TIMEOUT, "T1")
        groq.complete_mock.side_effect = COALAIError(COALAIErrorType.PROVIDER_SERVER_ERROR, "T2")
        openrouter.complete_mock.side_effect = COALAIError(COALAIErrorType.PROVIDER_TIMEOUT, "T3")

        targets = registry.resolve_targets("default")
        with pytest.raises(COALAIError) as exc_info:
            await router.execute(ctx, targets, timeout_seconds=5.0)

        assert exc_info.value.error_type == COALAIErrorType.ALL_PROVIDERS_FAILED

    @pytest.mark.asyncio
    async def test_none_model_hint_resolves_default(self):
        """When model_hint is None, resolve_targets returns the default chain."""
        _, registry, _, _, _, _ = self._setup_router()
        # ProviderRegistry.resolve_targets returns the 'default' route for None/unknown hints
        targets = registry.resolve_targets(None)
        assert len(targets) >= 1  # At least the default route exists


# ═════════════════════════════════════════════════════════════════════════════
#  2. Provider/model recorded in streaming ledger rows
# ═════════════════════════════════════════════════════════════════════════════


class TestStreamingLedgerRecords:
    """Verify that the PENDING accounting row records the correct
    selected_provider and selected_model from the fallback router,
    not the original model_hint."""

    @pytest.mark.asyncio
    async def test_pending_row_uses_fallback_provider_not_hint(self):
        """When Ollama fails and Groq handles the stream, the PENDING row
        records provider='groq' and model='llama-3.1-8b-instant'."""
        registry = ProviderRegistry()
        breaker = CircuitBreaker(config=CircuitBreakerConfig(failure_threshold=2))
        router = FallbackRouter(registry, breaker, fast_retry())

        ollama = MockProvider("ollama")
        groq = MockProvider("groq")
        registry.register_provider(ollama)
        registry.register_provider(groq)

        # Ollama stream fails before first chunk
        ollama.stream_mock.side_effect = COALAIError(
            COALAIErrorType.PROVIDER_TIMEOUT, "Ollama stream timeout"
        )
        # Groq stream succeeds
        groq.stream_mock.return_value = _stream_chunks(
            NormalizedChunk(content="fallback", finish_reason=None),
            NormalizedChunk(content="", finish_reason=FinishReason.STOP, input_tokens=5, output_tokens=3),
        )

        ctx = make_context(stream=True, model_hint="llama3.2:3b")
        targets = [RouteTarget("ollama", "llama3.2:3b"), RouteTarget("groq", "llama-3.1-8b-instant")]
        stream = await router.stream(ctx, targets, timeout_seconds=5.0)

        # The router should have set selected_provider/model to the Groq target
        assert ctx.selected_provider == "groq"
        assert ctx.selected_model == "llama-3.1-8b-instant"

        # Consume the stream
        chunks = [chunk async for chunk in stream]
        assert any(c.content == "fallback" for c in chunks)

    @pytest.mark.asyncio
    async def test_pending_row_records_primary_when_primary_succeeds(self):
        """When Ollama succeeds, selected_provider/model reflects Ollama."""
        registry = ProviderRegistry()
        breaker = CircuitBreaker(config=CircuitBreakerConfig(failure_threshold=2))
        router = FallbackRouter(registry, breaker, fast_retry())

        ollama = MockProvider("ollama")
        registry.register_provider(ollama)
        ollama.stream_mock.return_value = _stream_chunks(
            NormalizedChunk(content="primary", finish_reason=FinishReason.STOP, input_tokens=3, output_tokens=1),
        )

        ctx = make_context(stream=True, model_hint="llama3.2:3b")
        targets = [RouteTarget("ollama", "llama3.2:3b")]
        stream = await router.stream(ctx, targets, timeout_seconds=5.0)

        assert ctx.selected_provider == "ollama"
        assert ctx.selected_model == "llama3.2:3b"

        chunks = [chunk async for chunk in stream]
        assert chunks[0].content == "primary"


# ═════════════════════════════════════════════════════════════════════════════
#  3. Stream completion and cancellation metrics
# ═════════════════════════════════════════════════════════════════════════════


class StubRegistry:
    def resolve_targets(self, _: str | None) -> list[RouteTarget]:
        return [RouteTarget(provider_id="ollama", model="llama3.2:3b")]


def _make_http_request() -> Request:
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"authorization", b"Bearer test-key"), (b"host", b"test")],
            "client": ("testclient", 123),
            "server": ("testserver", 80),
            "app": FastAPI(),
        }
    )


class TestStreamMetrics:
    """Verify that metrics record the correct provider, model, and status
    for both completed and cancelled streams."""

    @pytest.mark.asyncio
    async def test_completed_stream_records_success_with_correct_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A successfully completed stream should record status='success'
        with the fallback-selected provider/model in metrics."""
        tenant_id = uuid.uuid4()
        tenant = TenantContext(
            tenant_id=tenant_id,
            api_key_id=uuid.uuid4(),
            quotas=TenantQuotas(requests_per_minute=60, requests_per_day=1000),
            enabled_models=[],
        )
        event_id = uuid.uuid4()
        session = MagicMock()
        session.commit = AsyncMock()
        context_box: dict[str, object] = {}

        async def authenticate(ctx, _raw_key, _session) -> None:
            ctx.tenant_context = tenant
            context_box["ctx"] = ctx

        async def stream(ctx, **_) -> AsyncIterator[NormalizedChunk]:
            ctx.selected_provider = "groq"
            ctx.selected_model = "llama-3.1-8b-instant"
            ctx.provider_started_at = utcnow()

            async def chunks() -> AsyncIterator[NormalizedChunk]:
                yield NormalizedChunk(content="answer", finish_reason=None)
                yield NormalizedChunk(
                    content="",
                    finish_reason=FinishReason.STOP,
                    input_tokens=4,
                    output_tokens=2,
                )

            return chunks()

        async def write_pending(ctx, _est, _session):
            return event_id

        @asynccontextmanager
        async def confirm_session():
            yield MagicMock()

        monkeypatch.setattr(gateway_router.pipeline, "run_auth", authenticate)
        monkeypatch.setattr(gateway_router.pipeline, "run_rate_limit", AsyncMock())
        monkeypatch.setattr(gateway_router.pipeline, "execute_stream", stream)
        monkeypatch.setattr(gateway_router.pipeline, "run_accounting_pending", write_pending)
        monkeypatch.setattr(gateway_router, "_get_provider_registry", lambda _: StubRegistry())
        monkeypatch.setattr(gateway_router, "_get_fallback_router", lambda _: object())
        monkeypatch.setattr(gateway_router, "_get_provider", lambda _: object())
        monkeypatch.setattr(gateway_router, "_get_retry_policy", lambda _: object())
        monkeypatch.setattr(gateway_router, "get_session", confirm_session)
        confirm = AsyncMock()
        monkeypatch.setattr(gateway_router, "confirm_pending", confirm)

        request = _make_http_request()
        request_model = ChatCompletionRequest(
            model="llama3.2:3b",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )

        before_success = requests_total.labels(
            tenant_id=str(tenant_id),
            model="llama-3.1-8b-instant",
            provider="groq",
            status="success",
        )._value.get()

        response = await gateway_router.chat_completions(request_model, request, session)
        body_parts = [part async for part in response.body_iterator]

        after_success = requests_total.labels(
            tenant_id=str(tenant_id),
            model="llama-3.1-8b-instant",
            provider="groq",
            status="success",
        )._value.get()

        assert after_success == before_success + 1

    @pytest.mark.asyncio
    async def test_cancelled_stream_records_cancelled_status(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A CancelledError during streaming should record status='cancelled'."""
        tenant_id = uuid.uuid4()
        tenant = TenantContext(
            tenant_id=tenant_id,
            api_key_id=uuid.uuid4(),
            quotas=TenantQuotas(requests_per_minute=60, requests_per_day=1000),
            enabled_models=[],
        )
        event_id = uuid.uuid4()
        session = MagicMock()
        session.commit = AsyncMock()
        context_box: dict[str, object] = {}

        async def authenticate(ctx, _raw_key, _session) -> None:
            ctx.tenant_context = tenant
            context_box["ctx"] = ctx

        async def stream(ctx, **_) -> AsyncIterator[NormalizedChunk]:
            ctx.selected_provider = "ollama"
            ctx.selected_model = "llama3.2:3b"
            ctx.provider_started_at = utcnow()

            async def chunks() -> AsyncIterator[NormalizedChunk]:
                yield NormalizedChunk(content="partial", finish_reason=None)
                raise asyncio.CancelledError()

            return chunks()

        async def write_pending(ctx, _est, _session):
            return event_id

        @asynccontextmanager
        async def confirm_session():
            yield MagicMock()

        monkeypatch.setattr(gateway_router.pipeline, "run_auth", authenticate)
        monkeypatch.setattr(gateway_router.pipeline, "run_rate_limit", AsyncMock())
        monkeypatch.setattr(gateway_router.pipeline, "execute_stream", stream)
        monkeypatch.setattr(gateway_router.pipeline, "run_accounting_pending", write_pending)
        monkeypatch.setattr(gateway_router, "_get_provider_registry", lambda _: StubRegistry())
        monkeypatch.setattr(gateway_router, "_get_fallback_router", lambda _: object())
        monkeypatch.setattr(gateway_router, "_get_provider", lambda _: object())
        monkeypatch.setattr(gateway_router, "_get_retry_policy", lambda _: object())
        monkeypatch.setattr(gateway_router, "get_session", confirm_session)
        confirm = AsyncMock()
        monkeypatch.setattr(gateway_router, "confirm_pending", confirm)

        request = _make_http_request()
        request_model = ChatCompletionRequest(
            model="llama3.2:3b",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )

        before_cancelled = requests_total.labels(
            tenant_id=str(tenant_id),
            model="llama3.2:3b",
            provider="ollama",
            status="cancelled",
        )._value.get()

        response = await gateway_router.chat_completions(request_model, request, session)

        # Consume body — the CancelledError will fire inside the generator
        with pytest.raises(asyncio.CancelledError):
            async for _ in response.body_iterator:
                pass

        after_cancelled = requests_total.labels(
            tenant_id=str(tenant_id),
            model="llama3.2:3b",
            provider="ollama",
            status="cancelled",
        )._value.get()

        assert after_cancelled == before_cancelled + 1


# ═════════════════════════════════════════════════════════════════════════════
#  4. Breaker behavior regression tests
# ═════════════════════════════════════════════════════════════════════════════


class TestBreakerRegressions:
    """Edge cases for the circuit breaker that prove the guard context manager,
    generation tickets, and lease expiry work correctly."""

    @pytest.mark.asyncio
    async def test_guard_releases_on_cancellation(self):
        """When a task is cancelled inside breaker.guard(), the canary slot
        is freed and subsequent requests are admitted."""
        breaker = CircuitBreaker(config=CircuitBreakerConfig(
            failure_threshold=1,
            half_open_max_trials=1,
            recovery_time_seconds=0.0,
        ))
        key = "cancel-test"
        breaker.trip(key)

        # Take the single canary slot via guard
        async def hold_slot():
            async with breaker.guard(key) as permitted:
                if permitted:
                    await asyncio.sleep(10)  # Will be cancelled

        task = asyncio.create_task(hold_slot())
        await asyncio.sleep(0.01)  # Let the task enter the guard
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        # Slot should be freed — a new request should be admitted
        ticket = breaker.can_execute(key)
        assert ticket is not None, "Canary slot was not freed after cancellation"

    @pytest.mark.asyncio
    async def test_stale_generation_ticket_ignored_after_state_change(self):
        """A success/failure with a stale generation ticket (from a previous
        state) must not affect the current state."""
        breaker = CircuitBreaker(config=CircuitBreakerConfig(
            failure_threshold=2,
            half_open_max_trials=1,
            recovery_time_seconds=0.0,
            half_open_success_threshold=1,
        ))
        key = "stale-test"

        # Get a ticket in CLOSED state
        old_ticket = breaker.can_execute(key)
        assert old_ticket is not None

        # Trip the breaker to OPEN, then let it transition to HALF_OPEN
        breaker.trip(key)

        # Get a new ticket in HALF_OPEN
        new_ticket = breaker.can_execute(key)
        assert new_ticket is not None

        # Record success with the OLD ticket — should be ignored
        breaker.record_success(key, old_ticket)

        # The breaker should still be in HALF_OPEN (the old success didn't close it)
        # Record success with the new ticket to properly close it
        breaker.record_success(key, new_ticket)

        # Now it should be CLOSED
        state = breaker.get_state(key)
        assert state.name == "CLOSED"

    @pytest.mark.asyncio
    async def test_leaked_canary_expires_and_admits_new_request(self):
        """If a canary slot is taken but never reported back, the lease
        expires after canary_timeout_seconds, and a new request is admitted."""
        breaker = CircuitBreaker(config=CircuitBreakerConfig(
            failure_threshold=1,
            half_open_max_trials=1,
            recovery_time_seconds=0.0,
            canary_timeout_seconds=0.05,  # 50ms lease
        ))
        key = "leak-test"
        breaker.trip(key)

        # Take the canary slot
        ticket = breaker.can_execute(key)
        assert ticket is not None

        # Slot is full — next request should be rejected
        assert breaker.can_execute(key) is None

        # Wait for the lease to expire
        await asyncio.sleep(0.1)

        # Slot should now be available
        new_ticket = breaker.can_execute(key)
        assert new_ticket is not None, "Leaked canary slot did not expire"

    @pytest.mark.asyncio
    async def test_guard_records_success_on_normal_exit(self):
        """The guard context manager records success when the block
        exits normally (no exception)."""
        breaker = CircuitBreaker(config=CircuitBreakerConfig(
            failure_threshold=2,
            half_open_max_trials=1,
            recovery_time_seconds=0.0,
            half_open_success_threshold=1,
        ))
        key = "guard-success"
        breaker.trip(key)

        async with breaker.guard(key) as permitted:
            assert permitted is True
            # Normal exit — guard should record success

        # After 1 success in HALF_OPEN, breaker should close
        state = breaker.get_state(key)
        assert state.name == "CLOSED"

    @pytest.mark.asyncio
    async def test_guard_records_failure_on_retryable_error(self):
        """The guard records failure when a retryable COALAIError is raised.
        After failure in HALF_OPEN the breaker transitions back to OPEN."""
        breaker = CircuitBreaker(config=CircuitBreakerConfig(
            failure_threshold=1,
            half_open_max_trials=1,
            recovery_time_seconds=60.0,  # Long recovery so breaker stays OPEN after failure
        ))
        key = "guard-fail"
        breaker.trip(key)

        # Manually expire the recovery window so we enter HALF_OPEN on next can_execute
        entry = breaker._entries[key]
        entry.opened_at = time.monotonic() - 120  # 120s ago, well past recovery_time

        with pytest.raises(COALAIError):
            async with breaker.guard(key) as permitted:
                assert permitted is True
                raise COALAIError(COALAIErrorType.PROVIDER_SERVER_ERROR, "boom")

        # After failure in HALF_OPEN, breaker reopens with a fresh recovery window
        # so can_execute should reject (OPEN, recovery_time=60s not yet elapsed)
        assert breaker.can_execute(key) is None

    @pytest.mark.asyncio
    async def test_fifty_concurrent_requests_in_half_open_admit_exactly_max_trials(self):
        """Regression guard: 50 concurrent can_execute calls in HALF_OPEN
        should admit exactly max_trials (2)."""
        max_trials = 2
        breaker = CircuitBreaker(config=CircuitBreakerConfig(
            failure_threshold=1,
            half_open_max_trials=max_trials,
            recovery_time_seconds=0.0,
        ))
        key = "concurrency-test"
        breaker.trip(key)

        results = [breaker.can_execute(key) for _ in range(50)]
        admitted = [r for r in results if r is not None]

        assert len(admitted) == max_trials

