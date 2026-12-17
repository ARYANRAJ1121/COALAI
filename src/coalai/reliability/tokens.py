"""
Learned token estimates.

COALAI cannot run every provider's real tokenizer, so it guesses tokens from text
length. A fixed guess is wrong in both directions: code and non-English text use
more tokens than English prose (the guess is too low and a prompt can overflow a
window), and plain English uses fewer (the guess is too high and the gateway trims
or refuses requests that would have fit).

Every successful non-streaming reply reports the provider's real input token count.
This module turns that into a per-model characters-per-token ratio (a moving average)
and the estimators use it. Until a model has a few samples, and for any model never
seen, the old fixed ratio is used.

The learned ratio is shaded down by a safety margin, so the estimate stays a little
high: an estimate that is too high costs a slightly early trim, one that is too low
causes a provider error. The ratio lives in memory per process and is relearned
quickly after a restart.
"""

from __future__ import annotations

import json
from typing import Any

from coalai.models.contracts import Message

DEFAULT_CHARS_PER_TOKEN = 3.0
MIN_SAMPLES = 3  # samples before a learned ratio is trusted
MIN_PROMPT_CHARS = 200  # shorter prompts are dominated by fixed overhead
EMA_ALPHA = 0.2
SAFETY = 0.9  # shade the learned ratio down: more tokens estimated, never fewer
RATIO_FLOOR = 1.5
RATIO_CEIL = 5.0


def message_chars(message: Message) -> int:
    chars = len(str(message.content or ""))
    if message.tool_calls:
        chars += len(json.dumps(message.tool_calls, default=str))
    return chars


def request_chars(messages: list[Message], tools: list[dict[str, Any]] | None = None) -> int:
    chars = sum(message_chars(m) for m in messages)
    if tools:
        chars += len(json.dumps(tools, default=str))
    return chars


class TokenCalibrator:
    def __init__(self) -> None:
        self._ratio: dict[str, float] = {}
        self._count: dict[str, int] = {}

    def observe(self, key: str, chars: int, input_tokens: int | None, *, overhead_tokens: int = 0) -> None:
        """Record one real (prompt size, billed input tokens) pair for a model."""
        if not isinstance(input_tokens, int) or input_tokens <= 0 or chars < MIN_PROMPT_CHARS:
            return
        text_tokens = input_tokens - overhead_tokens
        if text_tokens <= 0:
            return
        sample = min(max(chars / text_tokens, RATIO_FLOOR), RATIO_CEIL)
        previous = self._ratio.get(key)
        self._ratio[key] = sample if previous is None else previous + EMA_ALPHA * (sample - previous)
        self._count[key] = self._count.get(key, 0) + 1

    def chars_per_token(self, key: str | None) -> float:
        if key is None or self._count.get(key, 0) < MIN_SAMPLES:
            return DEFAULT_CHARS_PER_TOKEN
        return min(max(self._ratio[key] * SAFETY, RATIO_FLOOR), RATIO_CEIL)

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        return {k: {"ratio": round(v, 3), "samples": self._count[k]} for k, v in self._ratio.items()}


calibrator = TokenCalibrator()
