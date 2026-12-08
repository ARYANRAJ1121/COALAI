"""
Per-request budget guard for fallback routing.

A budgeted tenant must never be charged more than its remaining monthly headroom
because a fallback target was more expensive than the primary.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from coalai.models.contracts import Message, PipelineContext
from coalai.providers.registry import RouteTarget
from coalai.reliability.routing import DEFAULT_OUTPUT_TOKEN_ESTIMATE, _fits_budget


def _ctx(headroom: float | None, *, max_tokens: int | None = None, text: str = "hi") -> PipelineContext:
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="0" * 32,
        received_at=datetime.now(UTC),
        messages=[Message(role="user", content=text)],
        model_hint="default",
        stream=False,
        max_tokens=max_tokens,
        budget_headroom_usd=headroom,
    )


GROQ_BIG = RouteTarget(provider_id="groq", model="openai/gpt-oss-120b")
OLLAMA = RouteTarget(provider_id="ollama", model="llama3.2:3b")
OPENROUTER_PAID = RouteTarget(provider_id="openrouter", model="some/paid-model")


def test_tenant_without_budget_always_fits() -> None:
    # headroom None means no budget is configured, so pricing is not enforced.
    assert _fits_budget(_ctx(None), OPENROUTER_PAID) is True


def test_free_local_route_fits_even_with_zero_headroom() -> None:
    # Ollama is $0, so it is always the safe last resort.
    assert _fits_budget(_ctx(0.0), OLLAMA) is True


def test_priced_route_fits_when_headroom_covers_worst_case() -> None:
    assert _fits_budget(_ctx(10.0, max_tokens=100), GROQ_BIG) is True


def test_priced_route_skipped_when_worst_case_exceeds_headroom() -> None:
    # Default output estimate is 4096 tokens; at $0.0006/1k output that is ~$0.0025,
    # so a headroom of $0.0001 cannot cover it.
    assert _fits_budget(_ctx(0.0001), GROQ_BIG) is False


def test_missing_max_tokens_uses_pessimistic_default() -> None:
    headroom = 0.0005
    with_default = _fits_budget(_ctx(headroom, max_tokens=None), GROQ_BIG)
    with_small_cap = _fits_budget(_ctx(headroom, max_tokens=10), GROQ_BIG)
    assert DEFAULT_OUTPUT_TOKEN_ESTIMATE > 10
    assert with_default is False
    assert with_small_cap is True


def test_unpriced_cloud_route_refused_for_budgeted_tenant() -> None:
    # Unknown price on a budgeted tenant must not be treated as free.
    assert _fits_budget(_ctx(100.0), OPENROUTER_PAID) is False
