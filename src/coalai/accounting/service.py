"""
Durable usage accounting service.

Implements v0.3 Option A: strong consistency accounting.

Invariant enforced here:
  "If COALAI returns a successful HTTP response, a durable accounting
   record for that request EXISTS in PostgreSQL."

This is implemented as a two-phase write for streaming:

  Non-streaming:
    1. Provider responds with complete result
    2. INSERT accounting_ledger (status=CONFIRMED) ← awaited
    3. If INSERT fails → raise AccountingError → gateway returns 503
    4. Return HTTP 200 to client

  Streaming:
    Phase 1 (before first chunk):
      1. INSERT accounting_ledger (status=PENDING, output_tokens=0)
      2. If INSERT fails → raise AccountingError → gateway returns 503 (no chunk sent yet)
      3. Begin streaming to client
    Phase 2 (after stream completes/cancels):
      1. UPDATE accounting_ledger SET status=CONFIRMED, actual token counts
      2. If UPDATE fails → log error + emit metric (row EXISTS; reconciliation handles it)

The reconciliation job promotes PENDING → CONFIRMED rows. It NEVER creates
new rows — a missing row means the request returned 503, not a data loss.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from coalai.accounting.cost import calculate_cost
from coalai.db.models import AccountingLedger, Budget
from coalai.models.contracts import PipelineContext, utcnow
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.observability.logging import get_logger
from coalai.observability.metrics import record_accounting_failure

log = get_logger(__name__)


# Maps stream outcomes reported by the gateway to terminal ledger statuses.
# Unknown outcomes are recorded as FAILED rather than silently as CONFIRMED.
_STREAM_OUTCOME_TO_STATUS = {
    "success": "CONFIRMED",
    "confirmed": "CONFIRMED",
    "cancelled": "CANCELLED",
    "failed": "FAILED",
    "stream_error": "FAILED",
}


class AccountingError(Exception):
    """Raised when a critical accounting write fails. Triggers a 503 response."""


async def check_budget_limit(
    tenant_id: uuid.UUID,
    session: AsyncSession,
    *,
    candidate_routes: Sequence[tuple[str, str]] = (),
) -> float | None:
    """
    Check if tenant has a budget limit and whether cumulative monthly spending exceeds it.
    Raises 402 when the monthly cap is exhausted and 503 when cost enforcement
    cannot be trusted because pricing or ledger data is incomplete.

    Returns the remaining monthly headroom in USD, or None when the tenant has no budget.
    """
    execute_fn = getattr(session, "execute", None)
    if execute_fn is None:
        return None

    stmt = select(Budget).where(Budget.tenant_id == tenant_id)
    try:
        res = execute_fn(stmt)
        if hasattr(res, "__await__"):
            res = await res
        budget = res.scalar_one_or_none()
    except SQLAlchemyError as exc:
        raise COALAIError(
            COALAIErrorType.SERVICE_UNAVAILABLE,
            "Tenant budget status is temporarily unavailable.",
            http_status=503,
        ) from exc

    if not isinstance(budget, Budget):
        return None

    limit_float = float(budget.limit_usd)
    if limit_float <= 0.0:
        return None

    # A configured cap must not silently treat an unpriced route as free.
    for provider, model in candidate_routes:
        if calculate_cost(provider, model, input_tokens=0, output_tokens=0) is None:
            raise COALAIError(
                COALAIErrorType.SERVICE_UNAVAILABLE,
                f"Cannot enforce this tenant's budget because pricing is unknown for model '{model}'.",
                http_status=503,
            )

    # Calculate total current month spend
    now = utcnow()
    start_of_month = datetime(now.year, now.month, 1, tzinfo=UTC)

    base_filter = [
        AccountingLedger.tenant_id == tenant_id,
        AccountingLedger.created_at >= start_of_month,
        # Every status that can carry a cost counts toward spend. A cancelled,
        # failed or timed-out stream may still have been billed upstream.
        AccountingLedger.status.in_(["CONFIRMED", "PENDING", "CANCELLED", "FAILED", "TIMED_OUT"]),
    ]
    unknown_stmt = select(func.count()).where(
        *base_filter,
        AccountingLedger.estimated_cost_usd.is_(None),
    )
    try:
        unknown_res = execute_fn(unknown_stmt)
        if hasattr(unknown_res, "__await__"):
            unknown_res = await unknown_res
        if int(unknown_res.scalar() or 0) > 0:
            raise COALAIError(
                COALAIErrorType.SERVICE_UNAVAILABLE,
                "Cannot enforce this tenant's budget while prior usage has unknown pricing.",
                http_status=503,
            )
    except COALAIError:
        raise
    except SQLAlchemyError as exc:
        raise COALAIError(
            COALAIErrorType.SERVICE_UNAVAILABLE,
            "Tenant budget usage could not be verified.",
            http_status=503,
        ) from exc

    spend_stmt = select(func.coalesce(func.sum(AccountingLedger.estimated_cost_usd), 0.0)).where(
        *base_filter
    )
    try:
        spend_res = execute_fn(spend_stmt)
        if hasattr(spend_res, "__await__"):
            spend_res = await spend_res
        current_spend = float(spend_res.scalar() or 0.0)
    except SQLAlchemyError as exc:
        raise COALAIError(
            COALAIErrorType.SERVICE_UNAVAILABLE,
            "Tenant budget usage could not be verified.",
            http_status=503,
        ) from exc

    if current_spend >= float(budget.limit_usd):
        log.warning(
            "tenant_budget_exceeded",
            tenant_id=str(tenant_id),
            spend_usd=current_spend,
            limit_usd=float(budget.limit_usd),
        )
        raise COALAIError(
            COALAIErrorType.BUDGET_EXCEEDED,
            f"Monthly budget of ${float(budget.limit_usd):.2f} exceeded (current spend: ${current_spend:.2f})",
            http_status=402,
        )

    return max(0.0, float(budget.limit_usd) - current_spend)



async def write_confirmed(
    ctx: PipelineContext,
    *,
    session: AsyncSession,
) -> uuid.UUID:
    """
    Write a CONFIRMED accounting record for a completed non-streaming request.

    Called AFTER the provider has responded but BEFORE the HTTP response
    is sent to the client. If this raises, the gateway MUST return 503.

    Returns the new event_id.
    Raises AccountingError on any database failure.
    """
    if ctx.result is None:
        raise ValueError("Cannot write accounting: PipelineContext has no result")

    event_id = uuid.uuid4()
    now = utcnow()

    cost_usd = 0.0 if ctx.exact_cache_hit else calculate_cost(
        ctx.result.provider_used,
        ctx.result.model_used,
        input_tokens=ctx.result.input_tokens,
        output_tokens=ctx.result.output_tokens,
    )

    record = AccountingLedger(
        event_id=event_id,
        request_id=ctx.request_id,
        tenant_id=ctx.tenant_context.tenant_id,  # type: ignore[union-attr]
        model_id=ctx.result.model_used,
        provider=ctx.result.provider_used,
        input_tokens=ctx.result.input_tokens,
        output_tokens=ctx.result.output_tokens,
        estimated_cost_usd=cost_usd,
        cache_hit=ctx.exact_cache_hit if hasattr(ctx, "exact_cache_hit") else False,
        trace_id=ctx.trace_id,
        status="CONFIRMED",
        created_at=now,
        completed_at=now,
    )

    try:
        session.add(record)
        await session.flush()  # Write to DB within the current transaction
        log.info(
            "accounting_confirmed_written",
            request_id=str(ctx.request_id),
            event_id=str(event_id),
            input_tokens=ctx.result.input_tokens,
            output_tokens=ctx.result.output_tokens,
            tenant_id=str(ctx.tenant_context.tenant_id),  # type: ignore[union-attr]
        )
        return event_id
    except SQLAlchemyError as exc:
        record_accounting_failure(phase="confirmed")
        log.error(
            "accounting_write_failed",
            request_id=str(ctx.request_id),
            error=str(exc),
            tenant_id=str(ctx.tenant_context.tenant_id) if ctx.tenant_context else None,  # type: ignore[union-attr]
        )
        raise AccountingError(f"Accounting write failed: {exc}") from exc


async def write_pending(
    ctx: PipelineContext,
    *,
    estimated_input_tokens: int,
    session: AsyncSession,
) -> uuid.UUID:
    """
    Write a PENDING accounting record before streaming begins.

    Called BEFORE the first SSE chunk is sent to the client.
    If this raises, the gateway MUST return 503 (no chunk has been sent).

    Returns the new event_id (used by confirm_pending to update the record).
    Raises AccountingError on any database failure.
    """
    event_id = uuid.uuid4()
    now = utcnow()

    record = AccountingLedger(
        event_id=event_id,
        request_id=ctx.request_id,
        tenant_id=ctx.tenant_context.tenant_id,  # type: ignore[union-attr]
        model_id=ctx.selected_model or ctx.model_hint or "unknown",
        provider=ctx.selected_provider or "unknown",
        input_tokens=estimated_input_tokens,
        output_tokens=0,  # Not yet known; updated in Phase 2
        estimated_cost_usd=None,  # Set when final tokens and pricing are known.
        cache_hit=False,
        trace_id=ctx.trace_id,
        status="PENDING",
        created_at=now,
        completed_at=None,
    )

    try:
        session.add(record)
        await session.flush()
        log.info(
            "accounting_pending_written",
            request_id=str(ctx.request_id),
            event_id=str(event_id),
            estimated_input_tokens=estimated_input_tokens,
            tenant_id=str(ctx.tenant_context.tenant_id),  # type: ignore[union-attr]
        )
        return event_id
    except SQLAlchemyError as exc:
        record_accounting_failure(phase="pending")
        log.error(
            "accounting_pending_write_failed",
            request_id=str(ctx.request_id),
            error=str(exc),
        )
        raise AccountingError(f"Accounting pending write failed: {exc}") from exc


async def confirm_pending(
    event_id: uuid.UUID,
    *,
    actual_input_tokens: int,
    actual_output_tokens: int,
    status: str = "CONFIRMED",
    estimated_cost_usd: float | None = None,
    provider: str = "ollama",
    model: str = "default",
    session: AsyncSession,
    request_id: str = "",
) -> None:
    """
    Promote a PENDING accounting record to terminal status (CONFIRMED, CANCELLED, or FAILED)
    with actual token counts and calculated cost.

    Called AFTER a stream completes. Failure here is NOT fatal — the PENDING
    row already exists. Log the error and emit a metric; the reconciliation
    job will pick it up.
    """
    try:
        if estimated_cost_usd is None:
            estimated_cost_usd = calculate_cost(
                provider,
                model,
                input_tokens=actual_input_tokens,
                output_tokens=actual_output_tokens,
            )

        terminal_status = _STREAM_OUTCOME_TO_STATUS.get(
            (status or "confirmed").lower(), "FAILED"
        )
        if terminal_status == "FAILED" and (status or "").lower() not in _STREAM_OUTCOME_TO_STATUS:
            log.warning("accounting_unknown_stream_outcome", event_id=str(event_id), status=status)

        stmt = (
            update(AccountingLedger)
            .where(AccountingLedger.event_id == event_id)
            .values(
                status=terminal_status,
                output_tokens=actual_output_tokens,
                input_tokens=actual_input_tokens,
                estimated_cost_usd=estimated_cost_usd,
                completed_at=utcnow(),
            )
        )
        await session.execute(stmt)
        await session.commit()
        log.info(
            "accounting_pending_confirmed",
            event_id=str(event_id),
            status=terminal_status,
            input_tokens=actual_input_tokens,
            output_tokens=actual_output_tokens,
            cost_usd=estimated_cost_usd,
        )
    except SQLAlchemyError as exc:
        record_accounting_failure(phase="confirm")
        # The PENDING row exists. Reconciliation will promote it.
        # This is NOT a 503 — the client has already received the stream.
        log.error(
            "accounting_confirm_failed",
            event_id=str(event_id),
            request_id=request_id,
            error=str(exc),
        )
        # TODO Phase 4: metrics.increment("coalai_accounting_confirm_failures_total")
