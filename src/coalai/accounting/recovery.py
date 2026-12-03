"""
Background worker to reconcile orphaned PENDING accounting records.

If a server crashes, process is killed, or network breaks during streaming,
a record can remain in 'PENDING' status indefinitely.

The recovery worker:
  - Finds all records where status='PENDING' and created_at < now - ttl_minutes.
  - Promotes them to 'TIMED_OUT' or 'RECONCILED' so accounting is accurate.
  - Can be invoked as an async task, cron job, or background loop.
"""

from __future__ import annotations

import asyncio

from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from coalai.accounting.cost import calculate_cost
from coalai.config import settings
from coalai.db.models import AccountingLedger
from coalai.db.session import get_session
from coalai.models.contracts import utcnow
from coalai.observability.logging import get_logger

log = get_logger(__name__)

# Upper bound on rows priced per sweep. Leftovers are picked up by the next sweep.
_SWEEP_BATCH_SIZE = 500


async def reconcile_stale_pending(
    session: AsyncSession,
    *,
    ttl_minutes: int | None = None,
) -> int:
    """
    Find and reconcile stale PENDING accounting rows.
    Returns the number of rows reconciled.
    """
    if ttl_minutes is None:
        ttl_minutes = settings.accounting_pending_ttl_minutes

    threshold = utcnow() - timedelta(minutes=ttl_minutes)

    stale = (
        await session.execute(
            select(
                AccountingLedger.event_id,
                AccountingLedger.provider,
                AccountingLedger.model_id,
                AccountingLedger.input_tokens,
            )
            .where(
                AccountingLedger.status == "PENDING",
                AccountingLedger.created_at < threshold,
            )
            .limit(_SWEEP_BATCH_SIZE)
        )
    ).all()

    # Usage for an abandoned stream is unknown. Price it conservatively by
    # assuming the output is as long as the prompt, so it cannot slip past the
    # budget at zero cost. Unknown pricing stays NULL, and budget checks refuse
    # until the route is priced.
    count = 0
    now = utcnow()
    for event_id, provider, model_id, input_tokens in stale:
        cost = calculate_cost(
            provider or "unknown",
            model_id or "unknown",
            input_tokens=input_tokens,
            output_tokens=input_tokens,
        )
        result = await session.execute(
            update(AccountingLedger)
            .where(
                AccountingLedger.event_id == event_id,
                AccountingLedger.status == "PENDING",  # guard against a live confirm
            )
            .values(status="TIMED_OUT", estimated_cost_usd=cost, completed_at=now)
            .execution_options(synchronize_session=False)
        )
        count += result.rowcount or 0
    await session.commit()

    if count > 0:
        log.warning("stale_pending_accounting_rows_reconciled", count=count, threshold=str(threshold))
    return count


async def run_reconciliation_loop(
    interval_seconds: float,
    stop: asyncio.Event,
) -> None:
    """
    Periodically reconcile stale PENDING rows until `stop` is set.

    Safe to run in every worker process: the UPDATE only touches rows that are
    still PENDING, so concurrent sweeps cannot double-process a row. Errors are
    logged and the loop keeps running, so one bad sweep never stops the sweeper.
    """
    while not stop.is_set():
        try:
            async with get_session() as session:
                await reconcile_stale_pending(session)
        except Exception:
            log.exception("accounting_reconciliation_sweep_failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
        except TimeoutError:
            pass
