"""Guard the streaming contract: provider.stream() must be an async generator.

Callers (reliability/routing.py and gateway/pipeline.py) call stream() without
awaiting it and iterate the result. If an adapter is ever changed to a plain
coroutine, streaming breaks at runtime with "async_generator can't be used in
'await' expression". Mocked tests cannot catch that, so check the signature.
"""

from __future__ import annotations

import inspect

import pytest

from coalai.providers.groq import GroqProvider
from coalai.providers.ollama import OllamaProvider
from coalai.providers.openrouter import OpenRouterProvider


@pytest.mark.parametrize("provider_cls", [OllamaProvider, GroqProvider, OpenRouterProvider])
def test_provider_stream_is_async_generator(provider_cls: type) -> None:
    assert inspect.isasyncgenfunction(provider_cls.stream), (
        f"{provider_cls.__name__}.stream must be an async generator, not a coroutine"
    )
