"""Anthropic-format endpoint: request and response translation, streaming events, errors, route."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from coalai.gateway import anthropic_compat as ac
from coalai.gateway import router as gateway


def _req(**kw):
    base = {"model": "claude-sonnet-5-5", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}
    return ac.AnthropicMessagesRequest.model_validate({**base, **kw})


# ── request translation ───────────────────────────────────────────────────────


def test_system_string_and_blocks_become_one_system_message() -> None:
    a = ac.translate_messages("be brief", [{"role": "user", "content": "hi"}])
    b = ac.translate_messages([{"type": "text", "text": "be"}, {"type": "text", "text": "brief"}], [{"role": "user", "content": "hi"}])
    assert a[0] == {"role": "system", "content": "be brief"}
    assert b[0] == {"role": "system", "content": "be\n\nbrief"}


def test_tool_round_trip_messages() -> None:
    msgs = ac.translate_messages(
        None,
        [
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "sunny"}]},
                    {"type": "text", "text": "thanks"},
                ],
            },
        ],
    )
    assert msgs[1]["tool_calls"][0]["id"] == "toolu_1"
    assert json.loads(msgs[1]["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    assert msgs[2] == {"role": "tool", "tool_call_id": "toolu_1", "content": "sunny"}
    assert msgs[3] == {"role": "user", "content": "thanks"}


def test_images_are_refused_clearly() -> None:
    with pytest.raises(ac.UnsupportedContent, match="image"):
        ac.translate_messages(None, [{"role": "user", "content": [{"type": "image", "source": {}}]}])


def test_tools_and_tool_choice() -> None:
    tools = ac.translate_tools([{"name": "f", "description": "d", "input_schema": {"type": "object", "properties": {}}}])
    assert tools[0]["function"] == {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}
    assert ac.translate_tool_choice({"type": "auto"}) == "auto"
    assert ac.translate_tool_choice({"type": "any"}) == "required"
    assert ac.translate_tool_choice({"type": "tool", "name": "f"}) == {"type": "function", "function": {"name": "f"}}
    assert ac.translate_tools(None) is None


def test_claude_models_route_as_default_others_pass_through() -> None:
    assert ac.to_chat_request(_req(model="claude-haiku-5-5")).model == "default"
    assert ac.to_chat_request(_req(model="llama3.2:3b")).model == "llama3.2:3b"


def test_chat_request_carries_settings_and_asks_for_usage() -> None:
    chat = ac.to_chat_request(_req(temperature=0.2, stop_sequences=["END"], stream=True))
    assert chat.max_tokens == 50 and chat.temperature == 0.2 and chat.stop == ["END"] and chat.stream
    assert chat.stream_options == {"include_usage": True}


# ── response translation ──────────────────────────────────────────────────────


def test_text_response() -> None:
    out = ac.translate_response(
        {
            "id": "chatcmpl-abc",
            "model": "llama3",
            "choices": [{"message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
        }
    )
    assert out["type"] == "message" and out["role"] == "assistant" and out["model"] == "llama3"
    assert out["content"] == [{"type": "text", "text": "pong"}]
    assert out["stop_reason"] == "end_turn" and out["usage"] == {"input_tokens": 7, "output_tokens": 2}
    assert out["id"].startswith("msg_")


def test_tool_call_response_and_length_stop() -> None:
    out = ac.translate_response(
        {
            "id": "chatcmpl-x",
            "model": "m",
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )
    assert out["content"] == [{"type": "tool_use", "id": "c1", "name": "f", "input": {"a": 1}}]
    assert out["stop_reason"] == "tool_use"
    cut = ac.translate_response({"choices": [{"message": {"content": "x"}, "finish_reason": "length"}], "usage": {}})
    assert cut["stop_reason"] == "max_tokens"


# ── streaming ─────────────────────────────────────────────────────────────────


async def _source(frames: list[str]) -> AsyncIterator[str]:
    for f in frames:
        yield f


def _chunk(delta: dict, finish: str | None = None) -> str:
    return "data: " + json.dumps({"id": "chatcmpl-1", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"


USAGE = 'data: {"id":"chatcmpl-1","model":"m","choices":[],"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}\n\n'


async def _events(frames: list[str]) -> list[tuple[str, dict]]:
    out = []
    async for raw in ac.translate_stream(_source(frames), input_estimate=5):
        for block in raw.strip().split("\n\n"):
            ev, data = block.split("\n", 1)
            out.append((ev.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


@pytest.mark.asyncio
async def test_text_stream_event_order_and_usage() -> None:
    ev = await _events([_chunk({"content": "Hel"}), _chunk({"content": "lo"}), USAGE, "data: [DONE]\n\n"])
    assert [e for e, _ in ev] == [
        "message_start", "ping", "content_block_start", "content_block_delta", "content_block_delta",
        "content_block_stop", "message_delta", "message_stop",
    ]
    assert "".join(d["delta"]["text"] for e, d in ev if e == "content_block_delta") == "Hello"
    delta = dict(ev)["message_delta"]
    assert delta["delta"]["stop_reason"] == "end_turn" and delta["usage"] == {"input_tokens": 11, "output_tokens": 4}


@pytest.mark.asyncio
async def test_tool_call_stream() -> None:
    call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}
    ev = await _events([_chunk({"content": "ok"}), _chunk({"tool_calls": [call]}), USAGE, "data: [DONE]\n\n"])
    starts = [d["content_block"] for e, d in ev if e == "content_block_start"]
    assert [s["type"] for s in starts] == ["text", "tool_use"] and starts[1]["name"] == "f"
    assert [d["delta"]["partial_json"] for e, d in ev if e == "content_block_delta" and d["delta"]["type"] == "input_json_delta"] == ['{"x": 1}']
    assert dict(ev)["message_delta"]["delta"]["stop_reason"] == "tool_use"
    assert [d["index"] for e, d in ev if e == "content_block_stop"] == [0, 1]


@pytest.mark.asyncio
async def test_frames_split_across_reads_still_parse() -> None:
    whole = _chunk({"content": "ab"}) + USAGE + "data: [DONE]\n\n"
    ev = await _events([whole[:20], whole[20:60], whole[60:]])
    assert "".join(d["delta"]["text"] for e, d in ev if e == "content_block_delta") == "ab"


@pytest.mark.asyncio
async def test_mid_stream_failure_emits_error_event() -> None:
    async def boom() -> AsyncIterator[str]:
        yield _chunk({"content": "a"})
        raise RuntimeError("provider died")

    out = []
    async for raw in ac.translate_stream(boom(), input_estimate=1):
        out.append(raw)
    assert out[-1].startswith("event: error") and "api_error" in out[-1]


# ── errors ────────────────────────────────────────────────────────────────────


def test_error_types() -> None:
    assert [ac.anthropic_error_type(s) for s in (400, 401, 402, 403, 404, 413, 429, 500, 529)] == [
        "invalid_request_error", "authentication_error", "billing_error", "permission_error",
        "not_found_error", "request_too_large", "rate_limit_error", "api_error", "overloaded_error",
    ]
    assert ac.error_body(429, "slow down")["error"] == {"type": "rate_limit_error", "message": "slow down"}


# ── route ─────────────────────────────────────────────────────────────────────


def _client(monkeypatch, inner) -> TestClient:
    from coalai.db.session import get_db_session

    app = FastAPI()
    app.include_router(ac.router)
    app.dependency_overrides[get_db_session] = lambda: None
    monkeypatch.setattr(gateway, "chat_completions", inner)
    return TestClient(app)


def test_route_translates_buffered_answer(monkeypatch) -> None:
    seen = {}

    async def inner(req, request, session):
        seen["req"] = req
        return JSONResponse(
            {"id": "chatcmpl-9", "model": "llama3", "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}},
            headers={"X-COALAI-Cache": "hit"},
        )

    r = _client(monkeypatch, inner).post(
        "/v1/messages", headers={"x-api-key": "k"},
        json={"model": "claude-haiku-5-5", "max_tokens": 10, "messages": [{"role": "user", "content": "ping"}]},
    )
    assert r.status_code == 200 and r.json()["content"][0]["text"] == "pong"
    assert r.headers["x-coalai-cache"] == "hit"
    assert seen["req"].model == "default" and seen["req"].messages[0].content == "ping"


def test_route_maps_gateway_errors_to_anthropic_shape(monkeypatch) -> None:
    async def inner(req, request, session):
        return JSONResponse(
            status_code=402,
            content={"error": {"error_type": "budget_exceeded", "message": "Monthly budget exceeded", "request_id": "r1"}},
        )

    r = _client(monkeypatch, inner).post(
        "/v1/messages", json={"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}
    )
    assert r.status_code == 402
    assert r.json() == {"type": "error", "error": {"type": "billing_error", "message": "Monthly budget exceeded"}, "request_id": "r1"}


def test_route_rejects_bad_requests_in_anthropic_shape(monkeypatch) -> None:
    async def inner(*a):  # must not be reached
        raise AssertionError("should not run")

    c = _client(monkeypatch, inner)
    assert c.post("/v1/messages", json={"model": "m", "messages": []}).json()["error"]["type"] == "invalid_request_error"
    assert c.post("/v1/messages", content=b"not json").json()["error"]["type"] == "invalid_request_error"
    img = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "image"}]}]}
    assert "image" in c.post("/v1/messages", json=img).json()["error"]["message"]


def test_route_streams_anthropic_events(monkeypatch) -> None:
    async def inner(req, request, session):
        assert req.stream and req.stream_options == {"include_usage": True}
        return StreamingResponse(_source([_chunk({"content": "hi"}), USAGE, "data: [DONE]\n\n"]), media_type="text/event-stream")

    r = _client(monkeypatch, inner).post(
        "/v1/messages", json={"model": "claude-x", "max_tokens": 5, "stream": True, "messages": [{"role": "user", "content": "x"}]}
    )
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert "event: message_start" in r.text and "event: message_stop" in r.text and '"text": "hi"' in r.text


def test_x_api_key_is_accepted_for_auth() -> None:
    from starlette.requests import Request

    req = Request({"type": "http", "headers": [(b"x-api-key", b" coal_sk_abc ")]})
    assert gateway._extract_bearer_token(req) == "coal_sk_abc"
