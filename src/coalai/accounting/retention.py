"""
Ledger retention: fold old per-request rows into monthly totals, then delete them.

The ledger gets one row per request and was never trimmed, so it only grows. The budget check
reads the current month only, so older detail is not needed for enforcement. This job moves
every finished row older than the retention window into `accounting_monthly_rollup` (one row
per tenant, month, provider and model) and deletes the original, in a single statement so a
crash cannot lose or double-count rows. Totals for billing and reports are preserved; the
per-request detail is not.

Never touched: PENDING rows (a stream may still be running) and anything in the current
month, whatever the retention setting says.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from coalai.config import settings
from coalai.db.session import get_session
from coalai.observability.logging import get_logger

log = get_logger(__name__)

_COMPACT_SQL = text(
    """
WITH moved AS (
    DELETE FROM accounting_ledger
    WHERE event_id IN (
        SELECT event_id FROM accounting_ledger
        WHERE created_at < :cutoff AND status <> 'PENDING'
        ORDER BY created_at
        LIMIT :batch
        FOR UPDATE SKIP LOCKED
    )
    RETURNING tenant_id, created_at, provider, model_id, input_tokens, output_tokens,
              estimated_cost_usd, cache_hit
), grouped AS (
    SELECT tenant_id,
           date_trunc('month', created_at AT TIME ZONE 'UTC')::date AS month,
           COALESCE(provider, '') AS provider,
           COALESCE(model_id, '') AS model_id,
           count(*) AS requests,
           COALESCE(sum(input_tokens), 0) AS input_tokens,
           COALESCE(sum(output_tokens), 0) AS output_tokens,
           COALESCE(sum(estimated_cost_usd), 0) AS cost_usd,
           count(*) FILTER (WHERE estimated_cost_usd IS NULL) AS unknown_cost_requests,
           count(*) FILTER (WHERE cache_hit) AS cache_hits
    FROM moved
    GROUP BY 1, 2, 3, 4
), ins AS (
    INSERT INTO accounting_monthly_rollup AS r
        (tenant_id, month, provider, model_id, requests, input_tokens, output_tokens,
         cost_usd, unknown_cost_requests, cache_hits)
    SELECT tenant_id, month, provider, model_id, requests, input_tokens, output_tokens,
           cost_usd, unknown_cost_requests, cache_hits
    FROM grouped
    ON CONFLICT (tenant_id, month, provider, model_id) DO UPDATE SET
        requests = r.requests + EXCLUDED.requests,
        input_tokens = r.input_tokens + EXCLUDED.input_tokens,
        output_tokens = r.output_tokens + EXCLUDED.output_tokens,
        cost_usd = r.cost_usd + EXCLUDED.cost_usd,
        unknown_cost_requests = r.unknown_cost_requests + EXCLUDED.unknown_cost_requests,
        cache_hits = r.cache_hits + EXCLUDED.cache_hits
    RETURNING 1
)
SELECT count(*) FROM moved
"""
)


def retention_cutoff(retention_days: int, now: datetime | None = None) -> datetime:
    """Rows older than this may be folded. Never later than the start of the current month."""
    current = now or datetime.now(UTC)
    start_of_month = datetime(current.year, current.month, 1, tzinfo=UTC)
    return min(current - timedelta(days=retention_days), start_of_month)


async def compact_ledger(
    session: AsyncSession,
    *,
    retention_days: int | None = None,
    batch_size: int | None = None,
    now: datetime | None = None,
) -> int:
    """Fold one batch of old rows into the monthly rollup. Returns how many rows moved."""
    days = settings.ledger_retention_days if retention_days is None else retention_days
    if days <= 0:
        return 0
    result = await session.execute(
        _COMPACT_SQL,
        {
            "cutoff": retention_cutoff(days, now),
            "batch": batch_size or settings.ledger_retention_batch_size,
        },
    )
    return int(result.scalar() or 0)


async def run_retention_loop(interval_seconds: float, stop: asyncio.Event) -> None:
    """
    Fold old ledger rows until `stop` is set. Safe in every worker: rows are locked with
    SKIP LOCKED, so two sweeps never move the same row. A failed sweep is logged and retried.
    """
    while not stop.is_set():
        try:
            while not stop.is_set():
                async with get_session() as session:
                    moved = await compact_ledger(session)
                if moved:
                    log.info("ledger_retention_folded", rows=moved)
                if moved < settings.ledger_retention_batch_size:
                    break
        except Exception:
            log.exception("ledger_retention_sweep_failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
        except TimeoutError:
            pass
