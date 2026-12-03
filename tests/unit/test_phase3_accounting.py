"""
Unit tests for Phase 3: Cost calculation, Budget enforcement, Stream outcome tracking, and Stale PENDING recovery.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from coalai.accounting.cost import calculate_cost
from coalai.accounting.recovery import reconcile_stale_pending
from coalai.accounting.service import check_budget_limit, confirm_pending
from coalai.models.contracts import utcnow
from coalai.models.errors import COALAIError, COALAIErrorType


# ── Cost Estimation Invariants ────────────────────────────────────────────────


def test_ollama_is_strictly_zero_cost() -> None:
    cost = calculate_cost("ollama", "llama3.2:3b", input_tokens=10000, output_tokens=50000)
    assert cost == 0.0


def test_openrouter_free_model_is_zero_cost() -> None:
    cost = calculate_cost(
        "openrouter",
        "meta-llama/llama-3.1-8b-instruct:free",
        input_tokens=5000,
        output_tokens=10000,
    )
    assert cost == 0.0


def test_commercial_model_calculates_positive_cost() -> None:
    # Groq GPT-OSS 120B: $0.15/M input and $0.60/M output.
    cost = calculate_cost("groq", "openai/gpt-oss-120b", input_tokens=1000, output_tokens=1000)
    assert cost == pytest.approx(0.00075, rel=1e-5)


def test_unpriced_cloud_model_is_unknown_not_free() -> None:
    assert calculate_cost("groq", "brand-new-model", input_tokens=1000, output_tokens=1000) is None


# ── Tenant Budget Enforcement ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_budget_exceeded_raises_402() -> None:
    from coalai.db.models import Budget

    tenant_id = uuid.uuid4()
    mock_budget = Budget(
        tenant_id=tenant_id,
        limit_usd=50.0,
        period="MONTHLY",
    )

    session = MagicMock()
    # Budget, unknown-cost row count, and spend total.
    budget_result = MagicMock(scalar_one_or_none=MagicMock(return_value=mock_budget))
    unknown_result = MagicMock(scalar=MagicMock(return_value=0))
    spend_result = MagicMock(scalar=MagicMock(return_value=55.0))
    session.execute = AsyncMock(side_effect=[budget_result, unknown_result, spend_result])

    with pytest.raises(COALAIError) as exc_info:
        await check_budget_limit(tenant_id, session)

    assert exc_info.value.error_type == COALAIErrorType.BUDGET_EXCEEDED
    assert exc_info.value.http_status == 402


@pytest.mark.asyncio
async def test_budget_within_limit_passes() -> None:
    from coalai.db.models import Budget

    tenant_id = uuid.uuid4()
    mock_budget = Budget(
        tenant_id=tenant_id,
        limit_usd=50.0,
        period="MONTHLY",
    )

    session = MagicMock()
    budget_result = MagicMock(scalar_one_or_none=MagicMock(return_value=mock_budget))
    unknown_result = MagicMock(scalar=MagicMock(return_value=0))
    spend_result = MagicMock(scalar=MagicMock(return_value=20.0))  # $20 spend
    session.execute = AsyncMock(side_effect=[budget_result, unknown_result, spend_result])

    await check_budget_limit(tenant_id, session)


@pytest.mark.asyncio
async def test_budget_rejects_candidate_route_without_known_pricing() -> None:
    from coalai.db.models import Budget

    tenant_id = uuid.uuid4()
    budget = Budget(tenant_id=tenant_id, limit_usd=10.0, period="MONTHLY")
    session = MagicMock()
    session.execute = AsyncMock(
        return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=budget))
    )
    with pytest.raises(COALAIError) as exc_info:
        await check_budget_limit(
            tenant_id,
            session,
            candidate_routes=[("groq", "unknown-paid-model")],
        )
    assert exc_info.value.http_status == 503


@pytest.mark.asyncio
async def test_budget_fails_closed_when_prior_usage_has_unknown_cost() -> None:
    from coalai.db.models import Budget

    tenant_id = uuid.uuid4()
    budget = Budget(tenant_id=tenant_id, limit_usd=10.0, period="MONTHLY")
    session = MagicMock()
    session.execute = AsyncMock(
        side_effect=[
            MagicMock(scalar_one_or_none=MagicMock(return_value=budget)),
            MagicMock(scalar=MagicMock(return_value=1)),
        ]
    )
    with pytest.raises(COALAIError) as exc_info:
        await check_budget_limit(tenant_id, session)
    assert exc_info.value.error_type == COALAIErrorType.SERVICE_UNAVAILABLE


def test_prices_are_scoped_to_provider_and_exact_model_id() -> None:
    assert calculate_cost("openrouter", "openai/gpt-oss-120b", input_tokens=1, output_tokens=1) is None
    assert calculate_cost("groq", "prefix/openai/gpt-oss-120b", input_tokens=1, output_tokens=1) is None


@pytest.mark.asyncio
async def test_no_budget_limit_passes() -> None:
    tenant_id = uuid.uuid4()
    session = MagicMock()
    budget_result = MagicMock(scalar_one_or_none=MagicMock(return_value=None))
    session.execute = AsyncMock(return_value=budget_result)

    await check_budget_limit(tenant_id, session)


# ── Stream Outcome Tracking ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_confirm_pending_records_outcome_and_cost() -> None:
    event_id = uuid.uuid4()
    session = MagicMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()

    await confirm_pending(
        event_id,
        actual_input_tokens=1000,
        actual_output_tokens=500,
        status="cancelled",
        provider="groq",
        model="llama-3.1-8b-instant",
        session=session,
    )

    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ("success", "CONFIRMED"),
        ("cancelled", "CANCELLED"),
        ("stream_error", "FAILED"),
        ("something_new", "FAILED"),
    ],
)
async def test_confirm_pending_maps_stream_outcome_to_ledger_status(
    outcome: str, expected: str
) -> None:
    session = MagicMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()

    await confirm_pending(
        uuid.uuid4(),
        actual_input_tokens=10,
        actual_output_tokens=5,
        status=outcome,
        provider="ollama",
        model="llama3.2:3b",
        session=session,
    )

    stmt = session.execute.await_args.args[0]
    assert stmt.compile().params["status"] == expected


# ── Stale PENDING Recovery Worker ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_reconcile_stale_pending_prices_and_marks_rows() -> None:
    select_result = MagicMock()
    select_result.all.return_value = [
        (uuid.uuid4(), "groq", "llama-3.1-8b-instant", 1000),
        (uuid.uuid4(), "ollama", "llama3.2:3b", 500),
    ]
    update_result = MagicMock(rowcount=1)
    session = MagicMock()
    session.execute = AsyncMock(side_effect=[select_result, update_result, update_result])
    session.commit = AsyncMock()

    count = await reconcile_stale_pending(session, ttl_minutes=15)

    assert count == 2
    assert session.execute.await_count == 3  # one select, one update per row
    session.commit.assert_awaited_once()
    # Local Ollama is always free, so the swept local row must price at 0.0.
    ollama_update = session.execute.await_args_list[2].args[0]
    assert ollama_update.compile().params["estimated_cost_usd"] == 0.0
