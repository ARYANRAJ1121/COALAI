"""
Anthropic (Claude) provider adapter.

Talks to the Messages API (POST /v1/messages) and translates between COALAI's
OpenAI-shaped NormalizedRequest/ExecutionResult and Anthropic's wire format.

Translation rules:
  - System messages are joined into Anthropic's top-level "system" field.
  - OpenAI "tool" messages become user messages with a tool_result block.
  - Assistant tool_calls become tool_use blocks (arguments parsed from JSON).
  - OpenAI tool definitions become Anthropic tools (input_schema).
  - max_tokens is required by Anthropic, so a default is sent when the client omits it.
  - seed is not supported by Anthropic and is dropped.

Error normalization table:
  HTTP 408 / timeout               → PROVIDER_TIMEOUT          (retryable)
  HTTP 429                         → PROVIDER_RATE_LIMITED     (retryable)
  HTTP 5xx (incl. 529 overloaded)  → PROVIDER_SERVER_ERROR     (retryable)
  HTTP 401 / 403                   → PROVIDER_AUTH_FAILURE     (not retryable)
  HTTP 400 / 422                   → PROVIDER_BAD_REQUEST      (not retryable)
  Malformed response               → PROVIDER_MALFORMED_RESPONSE (not retryable)
  Connection error                 → PROVIDER_SERVER_ERROR     (retryable)
  Stream ends before message_stop  → PROVIDER_SERVER_ERROR     (retryable)

No httpx exception type leaves this module.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from coalai.config import settings
from coalai.models.contracts import (
    ExecutionResult,
    FinishReason,
    NormalizedChunk,
    NormalizedRequest,
    utcnow,
)
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.observability.logging import get_logger
from coalai.providers.base import ProviderHealth, ProviderStatus

log = get_logger(__name__)

ANTHROPIC_VERSION = "2023-06-01"
# Anthropic requires max_tokens on every request. Used only when the client omits it.
DEFAULT_MAX_TOKENS = 4096

_STOP_REASON_MAP: dict[str, FinishReason] = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "tool_use": FinishReason.TOOL_CALL,
}


def _map_stop_reason(raw: str | None) -> FinishReason:
    if raw is None:
        return FinishReason.STOP
    return _STOP_REASON_MAP.get(raw, FinishReason.STOP)


def _normalize_http_error(response: httpx.Response, provider_name: str) -> COALAIError:
    status = response.status_code
    try:
        body = response.json()
        detail = body.get("error", {}).get("message", response.text[:200])
    except Exception:
        detail = response.text[:200]

    if status == 429:
        retry_after: float | None = None
        if "retry-after" in response.headers:
            try:
                retry_after = float(response.headers["retry-after"])
            except ValueError:
                pass
        return COALAIError(
            COALAIErrorType.PROVIDER_RATE_LIMITED,
            f"{provider_name} rate limited: {detail}",
            retry_after_seconds=retry_after,
        )
    if status in (401, 403):
        return COALAIError(
            COALAIErrorType.PROVIDER_AUTH_FAILURE,
            f"{provider_name} auth failure (HTTP {status}): {detail}",
        )
    if status in (400, 422):
        return COALAIError(
            COALAIErrorType.PROVIDER_BAD_REQUEST,
            f"{provider_name} rejected request (HTTP {status}): {detail}",
        )
    if status >= 500:
        return COALAIError(
            COALAIErrorType.PROVIDER_SERVER_ERROR,
            f"{provider_name} server error (HTTP {status}): {detail}",
        )
    return COALAIError(
        COALAIErrorType.PROVIDER_SERVER_ERROR,
        f"Unexpected {provider_name} response (HTTP {status}): {detail}",
    )


def _tool_choice_to_anthropic(choice: Any) -> dict[str, Any] | None:
    """Map OpenAI tool_choice to Anthropic's shape. Unknown shapes are omitted."""
    if choice is None:
        return None
    if choice == "auto":
        return {"type": "auto"}
    if choice == "required":
        return {"type": "any"}
    if choice == "none":
        return {"type": "none"}
    if isinstance(choice, dict) and choice.get("type") == "function":
        name = (choice.get("function") or {}).get("name")
        if name:
            return {"type": "tool", "name": name}
    return None


def _tools_to_anthropic(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function", tool)
        converted.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return converted


def _tool_call_input(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


class AnthropicProvider:
    """Adapter for Anthropic's Messages API (Claude models)."""

    provider_id: str = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
    ) -> None:
        self._api_key = api_key or settings.anthropic_api_key
        self._base_url = (base_url or settings.anthropic_base_url).rstrip("/")
        self._default_model = default_model or settings.anthropic_default_model

        if not self._api_key:
            log.warning(
                "anthropic_no_api_key",
                msg="ANTHROPIC_API_KEY not set — Anthropic provider will fail on all requests",
            )

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=None,  # Timeouts are managed by our timeout wrapper
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
        )

    async def close(self) -> None:
        await self._client.aclose()

    # ── Request translation ───────────────────────────────────────────────────

    def _build_payload(self, request: NormalizedRequest) -> dict[str, Any]:
        system_parts: list[str] = []
        messages: list[dict[str, Any]] = []

        for m in request.messages:
            if m.role == "system":
                if m.content:
                    system_parts.append(m.content)
                continue

            if m.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id or "",
                    "content": m.content or "",
                }
                # Consecutive tool results share one user turn, as Anthropic expects.
                if messages and messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
                    messages[-1]["content"].append(block)
                else:
                    messages.append({"role": "user", "content": [block]})
                continue

            if m.role == "assistant" and m.tool_calls:
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for call in m.tool_calls:
                    fn = call.get("function", {})
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.get("id", ""),
                            "name": fn.get("name", ""),
                            "input": _tool_call_input(fn.get("arguments")),
                        }
                    )
                messages.append({"role": "assistant", "content": blocks})
                continue

            messages.append({"role": m.role, "content": m.content or ""})

        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
            "messages": messages,
            "stream": request.stream,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.stop:
            payload["stop_sequences"] = request.stop
        tools = _tools_to_anthropic(request.tools)
        if tools:
            payload["tools"] = tools
            tool_choice = _tool_choice_to_anthropic(request.tool_choice)
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        return payload

    def _headers(self, request: NormalizedRequest) -> dict[str, str] | None:
        return {"traceparent": request.traceparent} if request.traceparent else None

    # ── Non-streaming ─────────────────────────────────────────────────────────

    async def complete(
        self,
        request: NormalizedRequest,
        *,
        timeout_seconds: float,
    ) -> ExecutionResult:
        started_at = utcnow()
        payload = self._build_payload(request)

        try:
            response = await asyncio.wait_for(
                self._client.post("/v1/messages", json=payload, headers=self._headers(request)),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError:
            log.warning("anthropic_timeout", model=request.model, timeout_seconds=timeout_seconds)
            raise COALAIError(
                COALAIErrorType.PROVIDER_TIMEOUT,
                f"Anthropic did not respond within {timeout_seconds}s",
            )
        except httpx.RequestError as exc:
            raise COALAIError(
                COALAIErrorType.PROVIDER_SERVER_ERROR,
                f"Anthropic request error: {exc}",
            )

        completed_at = utcnow()

        if response.status_code != 200:
            raise _normalize_http_error(response, "Anthropic")

        try:
            data = response.json()
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in data["content"]:
                if block["type"] == "text":
                    text_parts.append(block.get("text", ""))
                elif block["type"] == "tool_use":
                    tool_calls.append(
                        {
                            "id": block["id"],
                            "type": "function",
                            "function": {
                                "name": block["name"],
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        }
                    )
            content = "".join(text_parts) or None
            finish_reason = _map_stop_reason(data.get("stop_reason"))
            usage = data.get("usage", {})
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            provider_request_id = data.get("id")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise COALAIError(
                COALAIErrorType.PROVIDER_MALFORMED_RESPONSE,
                f"Anthropic returned malformed response: {exc}",
            )

        log.info(
            "anthropic_complete_success",
            model=request.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round((completed_at - started_at).total_seconds() * 1000, 1),
        )

        return ExecutionResult(
            success=True,
            content=content,
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider_used=self.provider_id,
            model_used=request.model,
            provider_request_id=provider_request_id,
            execution_started_at=started_at,
            execution_completed_at=completed_at,
            first_token_at=None,
            raw_provider_response=data,
            tool_calls=tool_calls or None,
        )

    # ── Streaming ─────────────────────────────────────────────────────────────

    async def stream(
        self,
        request: NormalizedRequest,
        *,
        timeout_seconds: float,
    ) -> AsyncIterator[NormalizedChunk]:
        """
        Stream Claude's SSE events as NormalizedChunks.

        Text deltas are yielded as they arrive. Tool calls are assembled from their
        partial JSON and emitted once, in the final chunk, with their index set.
        A stream that ends before message_stop is an error, so the ledger records it
        as failed rather than as a completed answer.
        """
        payload = self._build_payload(request)
        input_tokens = 0
        output_tokens = 0
        finish: FinishReason | None = None
        completed = False
        tool_calls: list[dict[str, Any]] = []
        current_tool: dict[str, Any] | None = None

        try:
            async with asyncio.timeout(timeout_seconds):
                async with self._client.stream(
                    "POST", "/v1/messages", json=payload, headers=self._headers(request)
                ) as response:
                    if response.status_code != 200:
                        await response.aread()
                        raise _normalize_http_error(response, "Anthropic")

                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        try:
                            event = json.loads(line[5:].strip())
                        except ValueError:
                            continue

                        kind = event.get("type")
                        if kind == "message_start":
                            input_tokens = event.get("message", {}).get("usage", {}).get("input_tokens", input_tokens)
                        elif kind == "content_block_start":
                            block = event.get("content_block", {})
                            if block.get("type") == "tool_use":
                                current_tool = {"id": block.get("id", ""), "name": block.get("name", ""), "json": ""}
                        elif kind == "content_block_delta":
                            delta = event.get("delta", {})
                            if delta.get("type") == "text_delta":
                                text = delta.get("text", "")
                                if text:
                                    yield NormalizedChunk(content=text, finish_reason=None)
                            elif delta.get("type") == "input_json_delta" and current_tool is not None:
                                current_tool["json"] += delta.get("partial_json", "")
                        elif kind == "content_block_stop":
                            if current_tool is not None:
                                tool_calls.append(
                                    {
                                        "index": len(tool_calls),
                                        "id": current_tool["id"],
                                        "type": "function",
                                        "function": {
                                            "name": current_tool["name"],
                                            "arguments": current_tool["json"] or "{}",
                                        },
                                    }
                                )
                                current_tool = None
                        elif kind == "message_delta":
                            delta = event.get("delta", {})
                            finish = _map_stop_reason(delta.get("stop_reason"))
                            output_tokens = event.get("usage", {}).get("output_tokens", output_tokens)
                        elif kind == "message_stop":
                            completed = True
                        elif kind == "error":
                            message = event.get("error", {}).get("message", "stream error")
                            raise COALAIError(
                                COALAIErrorType.PROVIDER_SERVER_ERROR,
                                f"Anthropic stream error: {message}",
                            )

                        if completed:
                            break

        except asyncio.TimeoutError:
            log.warning("anthropic_stream_timeout", model=request.model, timeout_seconds=timeout_seconds)
            raise COALAIError(
                COALAIErrorType.PROVIDER_TIMEOUT,
                f"Anthropic stream timed out after {timeout_seconds}s",
            )
        except httpx.RequestError as exc:
            raise COALAIError(
                COALAIErrorType.PROVIDER_SERVER_ERROR,
                f"Anthropic stream request error: {exc}",
            )
        except COALAIError:
            raise

        if not completed:
            raise COALAIError(
                COALAIErrorType.PROVIDER_SERVER_ERROR,
                "Anthropic stream ended before the message completed",
            )

        yield NormalizedChunk(
            content="",
            finish_reason=finish or FinishReason.STOP,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tool_calls=tool_calls or None,
        )

    # ── Health ────────────────────────────────────────────────────────────────

    async def health_check(self) -> ProviderHealth:
        started_at = utcnow()
        try:
            response = await asyncio.wait_for(self._client.get("/v1/models"), timeout=5.0)
            latency_ms = (utcnow() - started_at).total_seconds() * 1000
            if response.status_code == 200:
                return ProviderHealth(
                    provider_id=self.provider_id,
                    status=ProviderStatus.HEALTHY,
                    latency_ms=round(latency_ms, 1),
                )
            return ProviderHealth(
                provider_id=self.provider_id,
                status=ProviderStatus.DEGRADED,
                latency_ms=round(latency_ms, 1),
                error=f"HTTP {response.status_code}",
            )
        except Exception as exc:
            return ProviderHealth(
                provider_id=self.provider_id,
                status=ProviderStatus.UNREACHABLE,
                latency_ms=None,
                error=str(exc),
            )
