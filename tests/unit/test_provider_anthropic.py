"""
Unit tests for the Anthropic (Claude) provider adapter.

All HTTP is mocked with respx. No real Anthropic calls are made.

Covers:
  - Request translation: system prompt, tool results, tool calls, tools, tool_choice, max_tokens
  - Non-streaming: text, tool_use, stop reasons, token usage
  - Error normalization: 429, 401, 400, 500
  - Streaming: text deltas, tool call assembly, usage, truncated stream
"""

from __future__ import annotations

import json
import uuid

import httpx
import pytest
import respx

from coalai.models.contracts import FinishReason, Message, NormalizedRequest
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.providers.anthropic import DEFAULT_MAX_TOKENS, AnthropicProvider

BASE_URL = "https://test-anthropic.example.com"
MESSAGES_URL = f"{BASE_URL}/v1/messages"


def make_provider() -> AnthropicProvider:
    return AnthropicProvider(api_key="test-key", base_url=BASE_URL, default_model="claude-sonnet-5-5")


def make_request(messages: list[Message], *, stream: bool = False, **kw) -> NormalizedRequest:
    return NormalizedRequest(
        messages=messages,
        model="claude-sonnet-5-5",
        stream=stream,
        request_id=uuid.uuid4(),
        **kw,
    )


# ── Request translation ──────────────────────────────────────────────────────


def test_system_messages_move_to_top_level_field() -> None:
    p = make_provider()
    payload = p._build_payload(
        make_request(
            [
                Message(role="system", content="Be brief."),
                Message(role="user", content="Hi"),
            ]
        )
    )
    assert payload["system"] == "Be brief."
    assert payload["messages"] == [{"role": "user", "content": "Hi"}]


def test_default_max_tokens_when_client_omits_it() -> None:
    payload = make_provider()._build_payload(make_request([Message(role="user", content="Hi")]))
    assert payload["max_tokens"] == DEFAULT_MAX_TOKENS


def test_tool_call_and_result_translate_to_anthropic_blocks() -> None:
    p = make_provider()
    payload = p._build_payload(
        make_request(
            [
                Message(role="user", content="Weather in Paris?"),
                Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "toolu_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                ),
                Message(role="tool", content="18C", tool_call_id="toolu_1"),
            ]
        )
    )
    assistant = payload["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == [
        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
    ]
    result = payload["messages"][2]
    assert result == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"}],
    }


def test_openai_tools_convert_and_tool_choice_maps() -> None:
    p = make_provider()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    payload = p._build_payload(
        make_request([Message(role="user", content="Hi")], tools=tools, tool_choice="required")
    )
    assert payload["tools"] == [
        {
            "name": "get_weather",
            "description": "Weather lookup",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]
    assert payload["tool_choice"] == {"type": "any"}


def test_seed_is_dropped_because_anthropic_does_not_support_it() -> None:
    payload = make_provider()._build_payload(
        make_request([Message(role="user", content="Hi")], seed=42)
    )
    assert "seed" not in payload


# ── Non-streaming ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@respx.mock
async def test_complete_returns_text_and_usage() -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello there."}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 4},
            },
        )
    )
    result = await make_provider().complete(
        make_request([Message(role="user", content="Hi")]), timeout_seconds=5
    )
    assert result.success is True
    assert result.content == "Hello there."
    assert result.finish_reason == FinishReason.STOP
    assert (result.input_tokens, result.output_tokens) == (12, 4)
    assert result.provider_used == "anthropic"
    assert result.tool_calls is None


@pytest.mark.asyncio
@respx.mock
async def test_complete_returns_tool_calls_as_openai_shape() -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_2",
                "content": [
                    {"type": "tool_use", "id": "toolu_9", "name": "get_weather", "input": {"city": "Oslo"}}
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 9, "output_tokens": 7},
            },
        )
    )
    result = await make_provider().complete(
        make_request([Message(role="user", content="Weather?")]), timeout_seconds=5
    )
    assert result.finish_reason == FinishReason.TOOL_CALL
    assert result.tool_calls == [
        {
            "id": "toolu_9",
            "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": "Oslo"})},
        }
    ]


@pytest.mark.asyncio
@respx.mock
async def test_max_tokens_stop_reason_maps_to_length() -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_3",
                "content": [{"type": "text", "text": "cut off"}],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    result = await make_provider().complete(
        make_request([Message(role="user", content="Hi")]), timeout_seconds=5
    )
    assert result.finish_reason == FinishReason.LENGTH


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error_type", "retryable"),
    [
        (429, COALAIErrorType.PROVIDER_RATE_LIMITED, True),
        (401, COALAIErrorType.PROVIDER_AUTH_FAILURE, False),
        (400, COALAIErrorType.PROVIDER_BAD_REQUEST, False),
        (500, COALAIErrorType.PROVIDER_SERVER_ERROR, True),
        (529, COALAIErrorType.PROVIDER_SERVER_ERROR, True),
    ],
)
@respx.mock
async def test_http_errors_are_normalized(status: int, error_type: COALAIErrorType, retryable: bool) -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(
            status,
            json={"type": "error", "error": {"type": "x", "message": "boom"}},
        )
    )
    with pytest.raises(COALAIError) as info:
        await make_provider().complete(make_request([Message(role="user", content="Hi")]), timeout_seconds=5)
    assert info.value.error_type == error_type
    assert info.value.retryable is retryable


# ── Streaming ────────────────────────────────────────────────────────────────


def _sse(events: list[dict]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


@pytest.mark.asyncio
@respx.mock
async def test_stream_yields_text_then_final_usage() -> None:
    body = _sse(
        [
            {"type": "message_start", "message": {"usage": {"input_tokens": 5}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        ]
    )
    respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, content=body))

    chunks = [
        c
        async for c in make_provider().stream(
            make_request([Message(role="user", content="Hi")], stream=True), timeout_seconds=5
        )
    ]
    assert "".join(c.content for c in chunks) == "Hello"
    final = chunks[-1]
    assert final.finish_reason == FinishReason.STOP
    assert (final.input_tokens, final.output_tokens) == (5, 2)


@pytest.mark.asyncio
@respx.mock
async def test_stream_assembles_tool_call_from_partial_json() -> None:
    body = _sse(
        [
            {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_7", "name": "get_weather", "input": {}},
            },
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ' "Rome"}'}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 6}},
            {"type": "message_stop"},
        ]
    )
    respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, content=body))

    chunks = [
        c
        async for c in make_provider().stream(
            make_request([Message(role="user", content="Weather?")], stream=True), timeout_seconds=5
        )
    ]
    final = chunks[-1]
    assert final.finish_reason == FinishReason.TOOL_CALL
    assert final.tool_calls == [
        {
            "index": 0,
            "id": "toolu_7",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'},
        }
    ]


@pytest.mark.asyncio
@respx.mock
async def test_truncated_stream_is_an_error_not_a_completed_answer() -> None:
    # The connection drops before message_stop. The ledger must record this as failed.
    body = _sse(
        [
            {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
        ]
    )
    respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, content=body))

    with pytest.raises(COALAIError) as info:
        async for _ in make_provider().stream(
            make_request([Message(role="user", content="Hi")], stream=True), timeout_seconds=5
        ):
            pass
    assert info.value.error_type == COALAIErrorType.PROVIDER_SERVER_ERROR
