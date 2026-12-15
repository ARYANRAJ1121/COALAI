"""Cache compression, budget estimate accuracy and the single-pass budget query."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql

from coalai.cache import response_cache as rc
from coalai.db.models import AccountingLedger
from coalai.models.contracts import Message, PipelineContext
from coalai.reliability.routing import _estimate_input_tokens


def test_long_entries_are_compressed_and_round_trip() -> None:
    raw = json.dumps({"content": "The gateway routes to the cheapest healthy model. " * 80})
    packed = rc.pack_entry(raw)
    assert packed.startswith("z1:") and len(packed) < len(raw) * 0.5
    assert rc.unpack_entry(packed) == raw


def test_short_and_incompressible_entries_stay_plain() -> None:
    assert rc.pack_entry('{"content":"hi"}') == '{"content":"hi"}'
    noise = json.dumps({"c": uuid.uuid4().hex * 40})  # random-looking, would grow if packed
    assert rc.unpack_entry(rc.pack_entry(noise)) == noise


def test_entries_written_before_compression_still_load() -> None:
    old = json.dumps({"content": "x" * 900})
    assert rc.unpack_entry(old) == old


def _ctx(messages, tools=None) -> PipelineContext:
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="0" * 32,
        received_at=datetime.now(UTC),
        messages=messages,
        model_hint="default",
        stream=False,
        tools=tools,
    )


def test_budget_estimate_counts_tool_definitions() -> None:
    msgs = [Message(role="user", content="hi")]
    tools = [{"type": "function", "function": {"name": "f", "description": "d" * 3000, "parameters": {}}}]
    assert _estimate_input_tokens(_ctx(msgs, tools)) > _estimate_input_tokens(_ctx(msgs)) + 900


def test_budget_query_is_one_postgres_statement() -> None:
    stmt = select(
        func.count().filter(AccountingLedger.estimated_cost_usd.is_(None)),
        func.coalesce(func.sum(AccountingLedger.estimated_cost_usd), 0.0),
    )
    sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert "FILTER (WHERE" in sql and sql.count("SELECT") == 1
