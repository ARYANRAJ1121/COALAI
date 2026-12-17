"""
Anthropic-format endpoint: POST /v1/messages and POST /v1/messages/count_tokens.

Clients that speak Anthropic's Messages API (the Anthropic SDKs, Claude Code with
ANTHROPIC_BASE_URL) can point at COALAI. The request is translated to the OpenAI-shaped
request the gateway already handles, runs through the same pipeline (auth, limits, cache,
budget, routing, ledger), and the answer is translated back. Nothing here talks to a
provider directly.

Behaviour worth knowing:
  - Authentication accepts `x-api-key` (Anthropic style) or `Authorization: Bearer`.
  - A model name starting with "claude" is not a model COALAI can run by itself, so it is
    routed as "default": the tenant's route order, or the gateway's global chain. Any other
    model name is passed through unchanged. The response reports the model that really
    answered, not the one that was asked for.
  - Images and documents are not supported and are refused with a clear 400.
  - Thinking blocks in earlier turns are dropped. The `thinking` request option is ignored.
  - Errors use Anthropic's error shape and error type names.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from coalai.db.session import get_db_session
from coalai.gateway import router as gateway
from coalai.gateway.schemas import (
    MAX_MESSAGES,
    MAX_STOP_SEQUENCES,
    MAX_TOOLS,
    ChatCompletionRequest,
)
from coalai.models.contracts import Message
from coalai.observability.logging import get_logger
from coalai.reliability.context import estimate_tokens

log = get_logger(__name__)

router = APIRouter()

CLAUDE_MODEL_ALIAS = "default"

_STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_call": "tool_use",
    "tool_calls": "tool_use",
}


class UnsupportedContent(ValueError):
    """A request feature COALAI cannot translate (for example an image)."""


# ── request types ─────────────────────────────────────────────────────────────


class AnthropicMessagesRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = Field(max_length=256)
    max_tokens: int
    messages: list[dict[str, Any]] = Field(max_length=MAX_MESSAGES)
    system: str | list[dict[str, Any]] | None = None
    temperature: float | None = None
    stop_sequences: list[str] | None = Field(default=None, max_length=MAX_STOP_SEQUENCES)
    stream: bool = False
    tools: list[dict[str, Any]] | None = Field(default=None, max_length=MAX_TOOLS)
    tool_choice: dict[str, Any] | None = None


# ── request translation ───────────────────────────────────────────────────────


def _blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    raise UnsupportedContent("message content must be a string or a list of content blocks")


def _text_of(blocks: list[dict[str, Any]]) -> str:
    return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


def _system_text(system: str | list[dict[str, Any]] | None) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    return "\n\n".join(b.get("text", "") for b in system if b.get("type") == "text" and b.get("text"))


def _tool_result_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    for block in _blocks(content):
        if block.get("type") not in ("text",):
            raise UnsupportedContent(f"tool_result content of type '{block.get('type')}' is not supported")
    return _text_of(_blocks(content))


def translate_messages(system: Any, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic messages -> OpenAI-style messages (as plain dicts)."""
    out: list[dict[str, Any]] = []
    system_text = _system_text(system)
    if system_text:
        out.append({"role": "system", "content": system_text})

    for message in messages:
        role = message.get("role")
        if role not in ("user", "assistant"):
            raise UnsupportedContent(f"unsupported message role '{role}'")
        blocks = _blocks(message.get("content"))

        for block in blocks:
            kind = block.get("type")
            if kind in ("image", "document"):
                raise UnsupportedContent(f"'{kind}' content blocks are not supported by this gateway")

        if role == "assistant":
            tool_calls = [
                {
                    "id": b.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": b.get("name", ""), "arguments": json.dumps(b.get("input") or {})},
                }
                for b in blocks
                if b.get("type") == "tool_use"
            ]
            entry: dict[str, Any] = {"role": "assistant", "content": _text_of(blocks) or None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            if entry["content"] or tool_calls:
                out.append(entry)
            continue

        # user turn: tool results first (each becomes a tool message), then any text
        for block in blocks:
            if block.get("type") == "tool_result":
                text = _tool_result_text(block.get("content"))
                if block.get("is_error"):
                    text = f"[tool error] {text}"
                out.append({"role": "tool", "tool_call_id": block.get("tool_use_id", ""), "content": text or "(empty)"})
        text = _text_of(blocks)
        if text:
            out.append({"role": "user", "content": text})
    return out


def translate_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        }
        for t in tools
        if t.get("name") and t.get("type", "custom") in ("custom", None)
    ] or None


def translate_tool_choice(choice: dict[str, Any] | None) -> Any:
    if not choice:
        return None
    kind = choice.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool" and choice.get("name"):
        return {"type": "function", "function": {"name": choice["name"]}}
    return None


def effective_model(model: str) -> str:
    return CLAUDE_MODEL_ALIAS if model.lower().startswith("claude") else model


def to_chat_request(body: AnthropicMessagesRequest) -> ChatCompletionRequest:
    data: dict[str, Any] = {
        "model": effective_model(body.model),
        "messages": translate_messages(body.system, body.messages),
        "stream": body.stream,
        "max_tokens": body.max_tokens,
        "temperature": body.temperature,
        "stop": body.stop_sequences,
        "tools": translate_tools(body.tools),
        "tool_choice": translate_tool_choice(body.tool_choice) if body.tools else None,
        # The streaming path then also reports token usage, which the Anthropic format needs.
        "stream_options": {"include_usage": True},
    }
    return ChatCompletionRequest.model_validate(data)


# ── errors ────────────────────────────────────────────────────────────────────


def anthropic_error_type(status: int) -> str:
    if status == 401:
        return "authentication_error"
    if status == 402:
        return "billing_error"
    if status == 403:
        return "permission_error"
    if status == 404:
        return "not_found_error"
    if status == 413:
        return "request_too_large"
    if status == 429:
        return "rate_limit_error"
    if status == 529:
        return "overloaded_error"
    if status >= 500:
        return "api_error"
    return "invalid_request_error"


def error_body(status: int, message: str, request_id: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"type": "error", "error": {"type": anthropic_error_type(status), "message": message}}
    if request_id:
        body["request_id"] = request_id
    return body


def error_response(status: int, message: str, request_id: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content=error_body(status, message, request_id))


# ── response translation ──────────────────────────────────────────────────────


def _message_id(openai_id: str | None) -> str:
    suffix = (openai_id or "").removeprefix("chatcmpl-").replace("-", "")
    return "msg_" + (suffix or uuid.uuid4().hex)[:24]


def _tool_input(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def translate_response(data: dict[str, Any]) -> dict[str, Any]:
    """OpenAI-shaped chat completion -> Anthropic message."""
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content: list[dict[str, Any]] = []
    if message.get("content"):
        content.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        content.append(
            {
                "type": "tool_use",
                "id": call.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                "name": fn.get("name", ""),
                "input": _tool_input(fn.get("arguments")),
            }
        )
    if not content:
        content.append({"type": "text", "text": ""})
    usage = data.get("usage") or {}
    return {
        "id": _message_id(data.get("id")),
        "type": "message",
        "role": "assistant",
        "model": data.get("model", ""),
        "content": content,
        "stop_reason": _STOP_REASONS.get(choice.get("finish_reason") or "stop", "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def translate_stream(source: AsyncIterator[Any], *, input_estimate: int) -> AsyncIterator[str]:
    """OpenAI SSE chunks -> Anthropic streaming events."""
    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    model = ""
    started = False
    block_index = -1
    block_kind: str | None = None  # "text" | "tool"
    open_tools: dict[Any, int] = {}  # openai tool index -> anthropic block index
    saw_tool = False
    finish: str | None = None
    usage_in = 0
    usage_out = 0
    buffer = ""

    def start_message() -> str:
        return _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_estimate, "output_tokens": 1},
                },
            },
        ) + _sse("ping", {"type": "ping"})

    def close_block() -> str:
        nonlocal block_kind
        if block_kind is None:
            return ""
        block_kind = None
        return _sse("content_block_stop", {"type": "content_block_stop", "index": block_index})

    try:
        async for raw in source:
            buffer += raw.decode() if isinstance(raw, bytes) else raw
            while "\n\n" in buffer:
                frame, buffer = buffer.split("\n\n", 1)
                line = frame.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    continue
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                model = chunk.get("model") or model
                if chunk.get("id"):
                    message_id = _message_id(chunk["id"])
                if chunk.get("usage"):
                    usage_in = chunk["usage"].get("prompt_tokens", usage_in)
                    usage_out = chunk["usage"].get("completion_tokens", usage_out)
                if not started:
                    started = True
                    yield start_message()
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        if block_kind != "text":
                            if (closing := close_block()):
                                yield closing
                            block_index += 1
                            block_kind = "text"
                            yield _sse(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": {"type": "text", "text": ""},
                                },
                            )
                        yield _sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {"type": "text_delta", "text": delta["content"]},
                            },
                        )
                    for position, call in enumerate(delta.get("tool_calls") or []):
                        key = call.get("index", position)
                        fn = call.get("function") or {}
                        if key not in open_tools:
                            if (closing := close_block()):
                                yield closing
                            block_index += 1
                            block_kind = "tool"
                            open_tools[key] = block_index
                            saw_tool = True
                            yield _sse(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": call.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                                        "name": fn.get("name", ""),
                                        "input": {},
                                    },
                                },
                            )
                        arguments = fn.get("arguments")
                        if isinstance(arguments, dict):
                            arguments = json.dumps(arguments)
                        if arguments:
                            yield _sse(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": open_tools[key],
                                    "delta": {"type": "input_json_delta", "partial_json": arguments},
                                },
                            )
    except Exception as exc:  # noqa: BLE001 - the stream is already open, so report in-band
        log.warning("anthropic_stream_failed", error=str(exc))
        if not started:
            yield start_message()
        if (closing := close_block()):
            yield closing
        yield _sse("error", {"type": "error", "error": {"type": "api_error", "message": "The upstream stream failed."}})
        return

    if not started:
        yield start_message()
    if (closing := close_block()):
        yield closing
    stop_reason = _STOP_REASONS.get(finish or "", None) or ("tool_use" if saw_tool else "end_turn")
    if saw_tool and finish in (None, "stop"):
        stop_reason = "tool_use"
    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"input_tokens": usage_in or input_estimate, "output_tokens": usage_out},
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})


# ── routes ────────────────────────────────────────────────────────────────────


async def _parse(request: Request) -> AnthropicMessagesRequest:
    try:
        raw = await request.json()
    except ValueError as exc:
        raise UnsupportedContent("request body is not valid JSON") from exc
    try:
        return AnthropicMessagesRequest.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()))
        raise UnsupportedContent(f"{where}: {first.get('msg', 'invalid value')}") from exc


@router.post("/v1/messages", tags=["anthropic-compat"], response_model=None)
async def messages(request: Request, session: AsyncSession = Depends(get_db_session)):  # noqa: B008
    """Anthropic Messages API, served through the COALAI pipeline."""
    try:
        body = await _parse(request)
        chat_request = to_chat_request(body)
    except (UnsupportedContent, ValidationError, KeyError) as exc:
        message = str(exc) if isinstance(exc, UnsupportedContent) else "The request could not be translated."
        return error_response(400, message)

    inner = await gateway.chat_completions(chat_request, request, session)
    passthrough = {k: v for k, v in inner.headers.items() if k.lower().startswith("x-coalai-")}

    if inner.status_code >= 400:
        try:
            data = json.loads(inner.body)
            detail = data.get("error", {})
            message = detail.get("message", "Request failed.")
            request_id = detail.get("request_id")
        except (ValueError, AttributeError):
            message, request_id = "Request failed.", None
        response = error_response(inner.status_code, message, request_id)
        if "retry-after" in inner.headers:
            response.headers["retry-after"] = inner.headers["retry-after"]
        return response

    if isinstance(inner, StreamingResponse):
        estimate = estimate_tokens([Message(role=m.role, content=m.content) for m in chat_request.messages])
        headers = dict(passthrough)
        headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return StreamingResponse(
            translate_stream(inner.body_iterator, input_estimate=estimate),
            media_type="text/event-stream",
            headers=headers,
        )

    return JSONResponse(content=translate_response(json.loads(inner.body)), headers=passthrough)


@router.post("/v1/messages/count_tokens", tags=["anthropic-compat"], response_model=None)
async def count_tokens(request: Request, session: AsyncSession = Depends(get_db_session)):  # noqa: B008
    """Estimated input tokens for a Messages request (an estimate, not the provider's exact count)."""
    from coalai.auth.service import verify_api_key
    from coalai.models.errors import COALAIError

    try:
        raw_key = gateway._extract_bearer_token(request)
        await verify_api_key(raw_key, session)
    except COALAIError as exc:
        return error_response(exc.http_status, exc.message)
    try:
        raw = await request.json()
        messages_in = translate_messages(raw.get("system"), raw.get("messages") or [])
        tools = translate_tools(raw.get("tools"))
    except (ValueError, UnsupportedContent, AttributeError) as exc:
        return error_response(400, str(exc) or "invalid request")
    total = estimate_tokens([Message(role=m["role"], content=m.get("content")) for m in messages_in])
    if tools:
        total += len(json.dumps(tools)) // 3
    return JSONResponse({"input_tokens": total})
