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

from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from coalai.config import settings
from coalai.db.models import AccountingLedger
from coalai.models.contracts import utcnow
from coalai.observability.logging import get_logger

log = get_logger(__name__)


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

    # Find matching rows
    stmt = (
        update(AccountingLedger)
        .where(
            AccountingLedger.status == "PENDING",
            AccountingLedger.created_at < threshold,
        )
        .values(
            status="TIMED_OUT",
            completed_at=utcnow(),
        )
        .execution_options(synchronize_session=False)
    )

    result = await session.execute(stmt)
    await session.commit()
    count = result.rowcount or 0

    if count > 0:
        log.warning("stale_pending_accounting_rows_reconciled", count=count, threshold=str(threshold))
    return count
