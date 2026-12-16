"""
Live check of the Anthropic adapter against the real API.

Runs four tiny requests (normal, streaming, tool call, bad key) and prints
PASS or FAIL for each plus the token counts. It costs a few cents at most.

The key is read from the ANTHROPIC_API_KEY environment variable and is never
printed or written anywhere.

Usage (PowerShell, from the repo root):
    $env:ANTHROPIC_API_KEY = "<your key>"      # set in your own terminal only
    $env:PYTHONPATH = "src"
    python scripts/check_anthropic.py --model <cheapest-claude-model-id>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid

from coalai.models.contracts import Message, NormalizedRequest
from coalai.models.errors import COALAIError
from coalai.providers.anthropic import AnthropicProvider

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _req(model: str, text: str, *, stream: bool = False, tools: list | None = None) -> NormalizedRequest:
    return NormalizedRequest(
        messages=[Message(role="user", content=text)],
        model=model,
        stream=stream,
        request_id=uuid.uuid4(),
        max_tokens=64,
        temperature=0,
        tools=tools,
        tool_choice="required" if tools else None,
    )


async def check_normal(p: AnthropicProvider, model: str) -> str:
    r = await p.complete(_req(model, "Reply with the single word: pong"), timeout_seconds=30)
    assert r.content and r.input_tokens > 0 and r.output_tokens > 0, "empty reply or missing token counts"
    return f"reply={r.content.strip()[:20]!r} in={r.input_tokens} out={r.output_tokens}"


async def check_stream(p: AnthropicProvider, model: str) -> str:
    text, last = "", None
    async for chunk in p.stream(_req(model, "Count from 1 to 5.", stream=True), timeout_seconds=30):
        text += chunk.content
        last = chunk
    assert text and last and last.finish_reason is not None, "no text or no final chunk"
    assert last.input_tokens and last.output_tokens, "final chunk missing token counts"
    return f"chars={len(text)} in={last.input_tokens} out={last.output_tokens}"


async def check_tool(p: AnthropicProvider, model: str) -> str:
    r = await p.complete(_req(model, "What is the weather in Paris? Use the tool.", tools=[TOOL]), timeout_seconds=30)
    assert r.tool_calls, "model did not return a tool call"
    args = json.loads(r.tool_calls[0]["function"]["arguments"])
    assert r.tool_calls[0]["function"]["name"] == "get_weather" and "city" in args, f"bad tool call {args}"
    return f"tool=get_weather args={args}"


async def check_bad_key(model: str) -> str:
    bad = AnthropicProvider(api_key="sk-ant-invalid-key-for-test")
    try:
        await bad.complete(_req(model, "hi"), timeout_seconds=30)
    except COALAIError as exc:
        assert "AUTH" in str(exc.error_type).upper(), f"wrong error type: {exc.error_type}"
        return f"error_type={exc.error_type}"
    finally:
        await bad.close()
    raise AssertionError("bad key was accepted")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Claude model id to test (use the cheapest)")
    model = ap.parse_args().model

    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        print("Set ANTHROPIC_API_KEY in your own terminal first. Nothing was sent.")
        return 2

    p = AnthropicProvider(api_key=key)
    failures = 0
    try:
        for name, fn in (("normal", check_normal), ("stream", check_stream), ("tool call", check_tool)):
            try:
                print(f"PASS {name}: {await fn(p, model)}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {str(exc)[:200]}")
    finally:
        await p.close()
    try:
        print(f"PASS bad key: {await check_bad_key(model)}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"FAIL bad key: {type(exc).__name__}: {str(exc)[:200]}")

    print("ALL PASSED" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
