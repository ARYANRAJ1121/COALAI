"""
Cost estimation engine and pricing registry.

Rules:
  - Local Ollama is strictly $0.00 (free local execution).
  - OpenRouter free tier models (:free) are strictly $0.00.
  - Standard pricing tables apply for cloud providers (per 1,000 tokens).
  - Calculates cost in USD based on input_tokens and output_tokens.
"""

from __future__ import annotations

from typing import NamedTuple


class ModelPricing(NamedTuple):
    input_cost_per_1k: float
    output_cost_per_1k: float


# Default rates per 1,000 tokens in USD
_DEFAULT_PRICING: dict[str, ModelPricing] = {
    # Groq models
    "llama-3.1-8b-instant": ModelPricing(input_cost_per_1k=0.00005, output_cost_per_1k=0.00008),
    "llama-3.3-70b-versatile": ModelPricing(input_cost_per_1k=0.00059, output_cost_per_1k=0.00079),
    "mixtral-8x7b-32768": ModelPricing(input_cost_per_1k=0.00024, output_cost_per_1k=0.00024),
    
    # Generic commercial rates
    "gpt-4o": ModelPricing(input_cost_per_1k=0.0025, output_cost_per_1k=0.010),
    "gpt-4o-mini": ModelPricing(input_cost_per_1k=0.00015, output_cost_per_1k=0.0006),
    "claude-3-5-sonnet": ModelPricing(input_cost_per_1k=0.003, output_cost_per_1k=0.015),
}


def calculate_cost(
    provider: str,
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """
    Calculate the estimated cost in USD for a completion.

    Invariants:
      1. If provider == "ollama", cost is ALWAYS 0.0.
      2. If model ends with ":free" (OpenRouter free tier), cost is ALWAYS 0.0.
    """
    if provider.lower() == "ollama":
        return 0.0

    if model.endswith(":free"):
        return 0.0

    pricing = _DEFAULT_PRICING.get(model)
    if pricing is None:
        # Check by prefix / standard models
        for k, p in _DEFAULT_PRICING.items():
            if k in model:
                pricing = p
                break

    if pricing is None:
        return 0.0

    cost = (input_tokens / 1000.0 * pricing.input_cost_per_1k) + (
        output_tokens / 1000.0 * pricing.output_cost_per_1k
    )
    return round(cost, 8)
