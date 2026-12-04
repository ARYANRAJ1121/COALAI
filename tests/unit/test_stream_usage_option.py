"""
Streaming requests must ask providers for the final usage chunk.

Without stream_options.include_usage, streamed output_tokens stay 0 and the
ledger under-counts paid providers.
"""

from __future__ import annotations

import uuid

import pytest

from coalai.models.contracts import NormalizedRequest
from coalai.providers.groq import GroqProvider
from coalai.providers.ollama import OllamaProvider
from coalai.providers.openrouter import OpenRouterProvider


def _request(*, stream: bool) -> NormalizedRequest:
    return NormalizedRequest(messages=[], model="test-model", stream=stream, request_id=uuid.uuid4())


@pytest.mark.parametrize("provider_cls", [OllamaProvider, GroqProvider, OpenRouterProvider])
def test_streaming_payload_requests_usage(provider_cls: type) -> None:
    provider = provider_cls.__new__(provider_cls)
    payload = provider._build_payload(_request(stream=True))
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("provider_cls", [OllamaProvider, GroqProvider, OpenRouterProvider])
def test_buffered_payload_has_no_stream_options(provider_cls: type) -> None:
    provider = provider_cls.__new__(provider_cls)
    payload = provider._build_payload(_request(stream=False))
    assert "stream_options" not in payload


_SSE_WITH_USAGE_CHUNK = "\n".join(
    [
        'data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}',
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        # Usage-only final chunk: providers send "choices": [] here.
        'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}',
        "data: [DONE]",
    ]
)


def _make_provider(provider_cls: type):
    if provider_cls is OllamaProvider:
        return OllamaProvider(base_url="http://test-ollama:11434", default_model="m")
    if provider_cls is GroqProvider:
        return GroqProvider(api_key="k", base_url="https://test-groq.example.com", default_model="m")
    return OpenRouterProvider(api_key="k", base_url="https://test-openrouter.example.com", default_model="m")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_cls", [OllamaProvider, GroqProvider, OpenRouterProvider])
async def test_usage_only_chunk_reaches_ledger_counts(provider_cls: type) -> None:
    import httpx
    import respx

    provider = _make_provider(provider_cls)
    with respx.mock:
        respx.route(method="POST").mock(
            return_value=httpx.Response(
                200,
                text=_SSE_WITH_USAGE_CHUNK,
                headers={"content-type": "text/event-stream"},
            )
        )
        chunks = [
            c async for c in provider.stream(_request(stream=True), timeout_seconds=10.0)
        ]
    await provider.close()

    assert "".join(c.content for c in chunks if c.content) == "Hi"
    # The last chunk carries the usage counts the router records in the ledger.
    assert chunks[-1].input_tokens == 5
    assert chunks[-1].output_tokens == 2
