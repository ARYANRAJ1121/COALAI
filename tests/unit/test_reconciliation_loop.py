"""Tests for the background reconciliation loop that sweeps stale PENDING rows."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from coalai.accounting import recovery


@asynccontextmanager
async def _fake_session():
    yield MagicMock()


@pytest.fixture
def fake_db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recovery, "get_session", _fake_session)


async def test_loop_sweeps_repeatedly_until_stopped(
    fake_db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    calls = 0

    async def sweep(session, **_kwargs) -> int:
        nonlocal calls
        calls += 1
        if calls == 3:
            stop.set()
        return 0

    monkeypatch.setattr(recovery, "reconcile_stale_pending", sweep)

    await asyncio.wait_for(recovery.run_reconciliation_loop(0.001, stop), timeout=5)

    assert calls == 3


async def test_failed_sweep_is_logged_and_loop_keeps_running(
    fake_db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    calls = 0

    async def flaky_sweep(session, **_kwargs) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("database temporarily unavailable")
        stop.set()
        return 0

    monkeypatch.setattr(recovery, "reconcile_stale_pending", flaky_sweep)

    await asyncio.wait_for(recovery.run_reconciliation_loop(0.001, stop), timeout=5)

    assert calls == 2


async def test_stop_before_first_sweep_exits_immediately(
    fake_db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    stop.set()
    sweep = AsyncMock(return_value=0)
    monkeypatch.setattr(recovery, "reconcile_stale_pending", sweep)

    await asyncio.wait_for(recovery.run_reconciliation_loop(60, stop), timeout=5)

    sweep.assert_not_awaited()
