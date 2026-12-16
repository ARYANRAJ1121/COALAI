"""Overlapping requests must not together overshoot a tenant's remaining budget."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from coalai.accounting import reservation
from coalai.models.contracts import (
    ExecutionResult,
    FinishReason,
    Message,
    PipelineContext,
)
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.providers.registry import RouteTarget
from coalai.reliability.routing import FallbackRouter

GROQ = RouteTarget(provider_id="groq", model="openai/gpt-oss-120b")
OLLAMA = RouteTarget(provider_id="ollama", model="llama3.2:3b")


@pytest.fixture(autouse=True)
def passthrough_retry(monkeypatch):
    from coalai.reliability import routing

    async def passthrough(fn, policy, request_id):
        return await fn()

    monkeypatch.setattr(routing, "retry_with_backoff", passthrough)


@pytest.fixture
def calls(monkeypatch):
    log = {"reserve": [], "release": [], "allow": True}

    async def fake_reserve(tenant_id, request_id, cost, headroom, *, ttl_seconds):
        log["reserve"].append((cost, headroom))
        return log["allow"]

    async def fake_release(tenant_id, request_id):
        log["release"].append(request_id)

    monkeypatch.setattr(reservation, "reserve", fake_reserve)
    monkeypatch.setattr(reservation, "release", fake_release)
    return log


def _ctx(headroom: float | None) -> PipelineContext:
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="0" * 32,
        received_at=datetime.now(UTC),
        messages=[Message(role="user", content="hello")],
        model_hint="default",
        stream=False,
        max_tokens=100,
        budget_headroom_usd=headroom,
        tenant_context=SimpleNamespace(tenant_id=uuid.uuid4()),
    )


class Registry:
    def __init__(self) -> None:
        self.used: list[str] = []

    def get_provider(self, pid: str):
        reg = self

        class P:
            async def complete(self, req, timeout_seconds):
                reg.used.append(pid)
                now = datetime.now(UTC)
                return ExecutionResult(
                    success=True, content="ok", finish_reason=FinishReason.STOP, input_tokens=1,
                    output_tokens=1, provider_used=pid, model_used=req.model, provider_request_id=None,
                    execution_started_at=now, execution_completed_at=now,
                )

        return P()


def _router(reg: Registry) -> FallbackRouter:
    breaker = MagicMock()

    class _Guard:
        async def __aenter__(self):
            return True

        async def __aexit__(self, *a):
            return False

    breaker.guard_async = lambda key: _Guard()
    return FallbackRouter(reg, breaker, MagicMock())


async def test_priced_call_reserves_then_releases(calls) -> None:
    ctx = _ctx(10.0)
    await _router(Registry()).execute(ctx, [GROQ], timeout_seconds=5)
    assert len(calls["reserve"]) == 1 and calls["reserve"][0][0] > 0
    assert calls["release"] == [ctx.request_id]


async def test_denied_reservation_falls_through_to_free_target(calls) -> None:
    calls["allow"] = False  # other in-flight requests already hold the headroom
    reg = Registry()
    _, target = await _router(reg).execute(_ctx(10.0), [GROQ, OLLAMA], timeout_seconds=5)
    assert target == OLLAMA and reg.used == ["ollama"]  # the priced target never ran


async def test_denied_reservation_with_no_free_target_is_402(calls) -> None:
    calls["allow"] = False
    with pytest.raises(COALAIError) as ei:
        await _router(Registry()).execute(_ctx(10.0), [GROQ], timeout_seconds=5)
    assert ei.value.error_type == COALAIErrorType.BUDGET_EXCEEDED
    assert calls["release"]  # released even though nothing ran


async def test_tenant_without_budget_never_touches_reservations(calls) -> None:
    await _router(Registry()).execute(_ctx(None), [GROQ], timeout_seconds=5)
    assert calls["reserve"] == [] and calls["release"] == []


async def test_free_target_reserves_nothing(calls) -> None:
    await _router(Registry()).execute(_ctx(0.0), [OLLAMA], timeout_seconds=5)
    assert calls["reserve"] == []
