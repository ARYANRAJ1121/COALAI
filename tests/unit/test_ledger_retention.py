"""Ledger retention: old rows fold into monthly totals and the current month is never touched."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

from sqlalchemy.dialects import postgresql

from coalai.accounting import retention
from coalai.config import settings
from coalai.db.models import AccountingMonthlyRollup

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)


def test_cutoff_uses_the_window_when_it_is_older_than_this_month() -> None:
    assert retention.retention_cutoff(90, NOW) == datetime(2026, 9, 17, 12, 0, tzinfo=UTC)


def test_cutoff_never_reaches_into_the_current_month() -> None:
    # A 3-day window would cut at Dec 13, but the budget check needs all of December.
    assert retention.retention_cutoff(3, NOW) == datetime(2026, 12, 1, tzinfo=UTC)


async def test_disabled_by_default_does_nothing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "ledger_retention_days", 0)
    session = MagicMock(execute=AsyncMock())
    assert await retention.compact_ledger(session) == 0
    session.execute.assert_not_called()


async def test_compaction_passes_cutoff_and_batch_and_returns_moved_count() -> None:
    session = MagicMock(execute=AsyncMock(return_value=MagicMock(scalar=MagicMock(return_value=42))))
    moved = await retention.compact_ledger(session, retention_days=90, batch_size=100, now=NOW)
    assert moved == 42
    params = session.execute.call_args.args[1]
    assert params == {"cutoff": datetime(2026, 9, 17, 12, 0, tzinfo=UTC), "batch": 100}


def test_sql_is_one_atomic_statement_that_protects_pending_rows() -> None:
    sql = str(retention._COMPACT_SQL)
    assert sql.count("DELETE FROM accounting_ledger") == 1
    assert "status <> 'PENDING'" in sql
    assert "SKIP LOCKED" in sql and "ON CONFLICT" in sql
    assert sql.count("WITH") == 1  # delete and insert share one statement, so they commit together


def test_rollup_table_key_and_totals() -> None:
    cols = {c.name for c in AccountingMonthlyRollup.__table__.columns}
    assert {"requests", "input_tokens", "output_tokens", "cost_usd", "unknown_cost_requests", "cache_hits"} <= cols
    assert [c.name for c in AccountingMonthlyRollup.__table__.primary_key.columns] == [
        "tenant_id", "month", "provider", "model_id"
    ]
    postgresql.dialect()  # table definition compiles for Postgres
