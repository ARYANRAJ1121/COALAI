"""
Cost estimation engine and pricing registry.

Rules:
  - Local Ollama is strictly $0.00 (free local execution).
  - OpenRouter free tier models (:free) are strictly $0.00.
  - Only provider/model pairs with an explicitly maintained rate are estimated.
  - Calculates cost in USD based on input_tokens and output_tokens.
"""

from __future__ import annotations

from typing import NamedTuple


class ModelPricing(NamedTuple):
    input_cost_per_1k: float
    output_cost_per_1k: float


# Rates are provider-specific USD per 1,000 tokens. Source: Groq's supported
# models page (https://console.groq.com/docs/models); verify before adding rates.
_PROVIDER_PRICING: dict[tuple[str, str], ModelPricing] = {
    ("groq", "openai/gpt-oss-120b"): ModelPricing(
        input_cost_per_1k=0.00015,
        output_cost_per_1k=0.00060,
    ),
    ("groq", "openai/gpt-oss-20b"): ModelPricing(
        input_cost_per_1k=0.000075,
        output_cost_per_1k=0.00030,
    ),
}


def calculate_cost(
    provider: str,
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
) -> float | None:
    """
    Calculate the estimated cost in USD for a completion.

    Invariants:
      1. If provider == "ollama", cost is ALWAYS 0.0.
      2. If model ends with ":free" (OpenRouter free tier), cost is ALWAYS 0.0.
      3. Unknown cloud model pricing is None, never an assumed free 0.0.
    """
    if provider.lower() == "ollama":
        return 0.0

    if provider.lower() == "openrouter" and model.endswith(":free"):
        return 0.0

    pricing = _PROVIDER_PRICING.get((provider.lower(), model))
    if pricing is None:
        return None

    cost = (input_tokens / 1000.0 * pricing.input_cost_per_1k) + (
        output_tokens / 1000.0 * pricing.output_cost_per_1k
    )
    return round(cost, 8)
