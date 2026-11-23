from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from coalai.gateway import pipeline
from coalai.gateway.schemas import ChatCompletionRequest, ChatMessage
from coalai.main import DrainMiddleware


def test_w3c_trace_context_is_validated_and_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline.settings, "traceparent_propagation_enabled", True)
    trace_id = "0123456789abcdef0123456789abcdef"
    parent_id = "0123456789abcdef"
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hello")])

    context = pipeline.build_context(
        request,
        traceparent=f"00-{trace_id}-{parent_id}-01",
    )
    outgoing = context.outgoing_traceparent.split("-")
    assert context.trace_id == trace_id
    assert outgoing[1] == trace_id
    assert outgoing[2] != parent_id
    assert outgoing[3] == "01"


def test_invalid_w3c_trace_context_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline.settings, "traceparent_propagation_enabled", True)
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hello")])

    context = pipeline.build_context(request, traceparent="00-00000000000000000000000000000000-0000000000000000-01")

    assert len(context.trace_id) == 32
    assert context.trace_id != "0" * 32


@pytest.mark.asyncio
async def test_drain_middleware_tracks_body_and_rejects_after_shutdown() -> None:
    started = asyncio.Event()
    release_body = asyncio.Event()
    state = SimpleNamespace(
        request_condition=asyncio.Condition(),
        in_flight_http_requests=0,
        shutting_down=False,
    )
    application = SimpleNamespace(state=state)

    async def downstream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        started.set()
        await release_body.wait()
        await send({"type": "http.response.body", "body": b"done"})

    middleware = DrainMiddleware(downstream)
    scope = {"type": "http", "app": application}
    received: list[dict] = []

    async def send(message):
        received.append(message)

    first_request = asyncio.create_task(middleware(scope, None, send))
    await started.wait()
    assert state.in_flight_http_requests == 1

    state.shutting_down = True
    rejected: list[dict] = []

    async def send_rejected(message):
        rejected.append(message)

    await middleware(scope, None, send_rejected)
    assert rejected[0]["status"] == 503
    assert state.in_flight_http_requests == 1

    release_body.set()
    await first_request
    assert state.in_flight_http_requests == 0
