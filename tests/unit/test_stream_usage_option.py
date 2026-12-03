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
