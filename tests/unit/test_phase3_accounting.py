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
    # Groq rate: 0.00005 per 1k in, 0.00008 per 1k out
    cost = calculate_cost("groq", "llama-3.1-8b-instant", input_tokens=1000, output_tokens=1000)
    assert cost == pytest.approx(0.00013, rel=1e-5)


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
    # First query returns budget, second query returns $55 spend
    budget_result = MagicMock(scalar_one_or_none=MagicMock(return_value=mock_budget))
    spend_result = MagicMock(scalar=MagicMock(return_value=55.0))
    session.execute = AsyncMock(side_effect=[budget_result, spend_result])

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
    spend_result = MagicMock(scalar=MagicMock(return_value=20.0))  # $20 spend
    session.execute = AsyncMock(side_effect=[budget_result, spend_result])

    await check_budget_limit(tenant_id, session)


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


# ── Stale PENDING Recovery Worker ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_reconcile_stale_pending_promotes_rows() -> None:
    session = MagicMock()
    mock_result = MagicMock(rowcount=3)
    session.execute = AsyncMock(return_value=mock_result)
    session.commit = AsyncMock()

    count = await reconcile_stale_pending(session, ttl_minutes=15)
    assert count == 3
    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()
