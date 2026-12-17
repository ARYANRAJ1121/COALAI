"""A streaming request gives back its budget hold when the stream ends, after the ledger update."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from starlette.requests import Request

from coalai.gateway import router as gateway_router
from coalai.gateway.schemas import ChatCompletionRequest
from coalai.models.contracts import (
    FinishReason,
    NormalizedChunk,
    TenantContext,
    TenantQuotas,
    utcnow,
)
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.providers.registry import RouteTarget


class _Registry:
    def resolve_targets(self, _: str | None) -> list[RouteTarget]:
        return [RouteTarget(provider_id="ollama", model="llama3.2:3b")]


def _request() -> Request:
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


def _setup(monkeypatch: pytest.MonkeyPatch, *, mid_stream_error: bool, pending_fails: bool) -> list[str]:
    order: list[str] = []
    tenant = TenantContext(
        tenant_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        quotas=TenantQuotas(requests_per_minute=60, requests_per_day=1000),
        enabled_models=[],
    )

    async def authenticate(ctx, _key, _session) -> None:
        ctx.tenant_context = tenant

    async def stream(ctx, **_) -> AsyncIterator[NormalizedChunk]:
        ctx.selected_provider = "ollama"
        ctx.selected_model = "llama3.2:3b"
        ctx.provider_started_at = utcnow()

        async def chunks() -> AsyncIterator[NormalizedChunk]:
            yield NormalizedChunk(content="hi", finish_reason=None)
            if mid_stream_error:
                raise COALAIError(COALAIErrorType.PROVIDER_SERVER_ERROR, "boom")
            yield NormalizedChunk(content="", finish_reason=FinishReason.STOP, input_tokens=4, output_tokens=2)

        return chunks()

    async def write_pending(*_a):
        if pending_fails:
            raise RuntimeError("ledger down")
        return uuid.uuid4()

    @asynccontextmanager
    async def confirm_session():
        yield MagicMock()

    async def confirm(*_a, **_k) -> None:
        order.append("confirm")

    async def release(_ctx) -> None:
        order.append("release")

    monkeypatch.setattr(gateway_router.pipeline, "run_auth", authenticate)
    monkeypatch.setattr(gateway_router.pipeline, "run_rate_limit", AsyncMock())
    monkeypatch.setattr(gateway_router.pipeline, "execute_stream", stream)
    monkeypatch.setattr(gateway_router.pipeline, "run_accounting_pending", write_pending)
    monkeypatch.setattr(gateway_router, "_get_provider_registry", lambda _r: _Registry())
    monkeypatch.setattr(gateway_router, "_get_fallback_router", lambda _r: object())
    monkeypatch.setattr(gateway_router, "_get_provider", lambda _r: object())
    monkeypatch.setattr(gateway_router, "_get_retry_policy", lambda _r: object())
    monkeypatch.setattr(gateway_router, "get_session", confirm_session)
    monkeypatch.setattr(gateway_router, "confirm_pending", confirm)
    monkeypatch.setattr(gateway_router, "release_budget", release)
    return order


def _body() -> ChatCompletionRequest:
    return ChatCompletionRequest(model="llama3.2:3b", messages=[{"role": "user", "content": "hello"}], stream=True)


def _session() -> MagicMock:
    s = MagicMock()
    s.commit = AsyncMock()
    return s


@pytest.mark.asyncio
async def test_hold_released_after_ledger_confirm_when_stream_completes(monkeypatch) -> None:
    order = _setup(monkeypatch, mid_stream_error=False, pending_fails=False)
    response = await gateway_router.chat_completions(_body(), _request(), _session())
    assert order == []  # still held while the stream is open
    _ = [part async for part in response.body_iterator]
    assert order == ["confirm", "release"]


@pytest.mark.asyncio
async def test_hold_released_when_stream_fails_midway(monkeypatch) -> None:
    order = _setup(monkeypatch, mid_stream_error=True, pending_fails=False)
    response = await gateway_router.chat_completions(_body(), _request(), _session())
    with pytest.raises(COALAIError):
        _ = [part async for part in response.body_iterator]
    assert order == ["confirm", "release"]


@pytest.mark.asyncio
async def test_hold_released_when_pending_ledger_write_fails(monkeypatch) -> None:
    order = _setup(monkeypatch, mid_stream_error=False, pending_fails=True)
    response = await gateway_router.chat_completions(_body(), _request(), _session())
    assert response.status_code >= 500  # the gateway reports the failure to the client
    assert order == ["release"]
