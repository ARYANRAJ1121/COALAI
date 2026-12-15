"""
Context-window guard: fallback targets too small for the conversation are skipped, and
(opt-in) the history is compacted with a rolling summary instead.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from coalai.config import settings
from coalai.models.contracts import (
    ExecutionResult,
    FinishReason,
    Message,
    PipelineContext,
)
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.providers.registry import RouteTarget
from coalai.reliability import context as context_mod
from coalai.reliability.context import (
    ContextCompactor,
    compact_messages,
    context_window_for,
    estimate_tokens,
    input_limit,
    plan_compaction,
    prefix_keys,
)
from coalai.reliability.routing import FallbackRouter

BIG = RouteTarget(provider_id="groq", model="openai/gpt-oss-20b")
SMALL = RouteTarget(provider_id="ollama", model="tiny:1b")
UNKNOWN = RouteTarget(provider_id="openrouter", model="never-heard-of-it")


@pytest.fixture(autouse=True)
def cfg(monkeypatch):
    monkeypatch.setattr(settings, "context_windows", {"ollama:tiny:1b": 2000, "groq:openai/gpt-oss-20b": 128000})
    monkeypatch.setattr(settings, "context_compaction_enabled", False)
    monkeypatch.setattr(settings, "context_summary_enabled", False)
    monkeypatch.setattr(settings, "context_keep_recent_messages", 4)
    monkeypatch.setattr(settings, "context_summary_block", 4)
    monkeypatch.setattr(settings, "context_summarizer_target", "ollama:llama3.2:3b")


@pytest.fixture
def redis_store(monkeypatch):
    store: dict[str, str] = {}

    async def fake_get(key, *, use_case):
        return store.get(key)

    async def fake_set(key, value, *, ttl_seconds, use_case):
        store[key] = value
        return True

    monkeypatch.setattr(context_mod, "redis_get", fake_get)
    monkeypatch.setattr(context_mod, "redis_set", fake_set)
    return store


@pytest.fixture(autouse=True)
def passthrough_retry(monkeypatch):
    from coalai.reliability import routing

    async def passthrough(fn, policy, request_id):
        return await fn()

    monkeypatch.setattr(routing, "retry_with_backoff", passthrough)


def _msgs(n: int, size: int = 300) -> list[Message]:
    out = [Message(role="system", content="You are helpful.")]
    for i in range(n):
        out.append(Message(role="user" if i % 2 == 0 else "assistant", content=f"turn {i} " + "x" * size))
    return out


def _ctx(messages: list[Message], max_tokens: int | None = 200) -> PipelineContext:
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="0" * 32,
        received_at=datetime.now(UTC),
        messages=messages,
        model_hint="default",
        stream=False,
        max_tokens=max_tokens,
    )


def _result(pid: str, model: str, content: str = "ok") -> ExecutionResult:
    now = datetime.now(UTC)
    return ExecutionResult(
        success=True,
        content=content,
        finish_reason=FinishReason.STOP,
        input_tokens=1,
        output_tokens=1,
        provider_used=pid,
        model_used=model,
        provider_request_id=None,
        execution_started_at=now,
        execution_completed_at=now,
    )


class FakeRegistry:
    """Registry whose providers answer every call with a fixed text and record the requests."""

    def __init__(self, text: str = "SUMMARY TEXT", fail: bool = False) -> None:
        self.text, self.fail, self.requests = text, fail, []

    def get_provider(self, pid: str):
        reg = self

        class P:
            async def complete(self, req, timeout_seconds):
                reg.requests.append((pid, req))
                if reg.fail:
                    raise RuntimeError("down")
                return _result(pid, req.model, reg.text)

        return P()


# ── window lookup ─────────────────────────────────────────────────────────────


def test_window_lookup_order(monkeypatch) -> None:
    assert context_window_for(SMALL) == 2000  # explicit override wins
    monkeypatch.setattr(settings, "context_windows", {})
    monkeypatch.setattr(settings, "ollama_context_length", 4096)
    assert context_window_for(RouteTarget("ollama", "llama3.2:3b")) == 4096  # Ollama is never assumed 128k
    assert context_window_for(UNKNOWN) is None


# ── planning ──────────────────────────────────────────────────────────────────


def test_short_chat_fits_without_dropping() -> None:
    assert estimate_tokens(_msgs(2)) < input_limit(2000, 200)


def test_dropped_count_is_block_aligned_for_a_stable_prefix() -> None:
    plan = plan_compaction(_msgs(40, 40), limit_tokens=1500, keep_recent=4, block=4)
    assert plan is not None and len(plan.dropped) % 4 == 0


def test_tool_result_keeps_its_assistant_call() -> None:
    msgs = [
        Message(role="user", content="a" * 600),
        Message(
            role="assistant",
            content=None,
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        ),
        Message(role="tool", content="result", tool_call_id="c1"),
        Message(role="user", content="thanks"),
    ]
    out, _ = compact_messages(msgs, limit_tokens=400, keep_recent=2)
    roles = [m.role for m in out]
    assert "tool" not in roles or "assistant" in roles[: roles.index("tool")]


def test_prefix_keys_extend_the_same_chain() -> None:
    a = _msgs(8)[1:]
    b = _msgs(12)[1:]
    ka = dict(prefix_keys(a, 4))
    kb = dict(prefix_keys(b, 4))
    assert ka[4] == kb[4]  # same prefix, same key
    assert prefix_keys(a, 4)[-1][0] == 8


# ── prepare(): skip, marker, summary ──────────────────────────────────────────


async def test_short_chat_passes_through() -> None:
    comp = ContextCompactor(FakeRegistry())
    ctx = _ctx(_msgs(2))
    prepared = await comp.prepare(ctx, SMALL)
    assert prepared.messages is ctx.messages and prepared.dropped == 0


async def test_long_chat_skips_small_target_but_not_big_one() -> None:
    comp = ContextCompactor(FakeRegistry())
    ctx = _ctx(_msgs(40))
    assert (await comp.prepare(ctx, SMALL)).messages is None
    assert (await comp.prepare(ctx, BIG)).messages is ctx.messages


async def test_unknown_window_is_never_refused() -> None:
    comp = ContextCompactor(FakeRegistry())
    ctx = _ctx(_msgs(200))
    assert (await comp.prepare(ctx, UNKNOWN)).messages is ctx.messages


async def test_marker_compaction_keeps_system_and_latest_turn(monkeypatch) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    msgs = _msgs(40)
    prepared = await ContextCompactor(FakeRegistry()).prepare(_ctx(msgs), SMALL)
    assert prepared.messages is not None and prepared.dropped > 0 and not prepared.summary_used
    assert prepared.messages[0] is msgs[0] and prepared.messages[-1] is msgs[-1]
    assert "omitted" in prepared.messages[1].content
    assert prepared.tokens_saved > 0
    assert estimate_tokens(prepared.messages) <= input_limit(2000, 200)


async def test_latest_message_alone_too_big_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    big = _ctx([Message(role="user", content="y" * 50_000)])
    assert (await ContextCompactor(FakeRegistry()).prepare(big, SMALL)).messages is None


async def test_summary_replaces_dropped_turns_and_is_cached(monkeypatch, redis_store) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    monkeypatch.setattr(settings, "context_summary_enabled", True)
    reg = FakeRegistry("The user is building a gateway.")
    comp = ContextCompactor(reg)

    first = await comp.prepare(_ctx(_msgs(40)), SMALL)
    assert first.summary_used and "building a gateway" in first.messages[1].content
    assert len(reg.requests) == 1 and reg.requests[0][0] == "ollama"
    assert estimate_tokens(first.messages) <= input_limit(2000, 200)

    second = await comp.prepare(_ctx(_msgs(40)), SMALL)  # same conversation again
    assert second.summary_used and len(reg.requests) == 1  # served from Redis, no new model call


async def test_summary_is_rolling_and_reuses_the_stored_prefix(monkeypatch, redis_store) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    monkeypatch.setattr(settings, "context_summary_enabled", True)
    reg = FakeRegistry("S1")
    comp = ContextCompactor(reg)
    await comp.prepare(_ctx(_msgs(40)), SMALL)
    assert len(reg.requests) == 1
    reg.text = "S2"
    await comp.prepare(_ctx(_msgs(48)), SMALL)  # longer chat: only the new blocks are summarized
    assert len(reg.requests) == 2
    assert "Existing summary:\nS1" in reg.requests[1][1].messages[1].content


async def test_priced_summarizer_is_refused_and_falls_back_to_marker(monkeypatch, redis_store) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    monkeypatch.setattr(settings, "context_summary_enabled", True)
    monkeypatch.setattr(settings, "context_summarizer_target", "groq:openai/gpt-oss-20b")
    reg = FakeRegistry()
    prepared = await ContextCompactor(reg).prepare(_ctx(_msgs(40)), SMALL)
    assert reg.requests == []  # never spent money on a summary
    assert prepared.messages is not None and not prepared.summary_used


async def test_summarizer_failure_falls_back_to_marker(monkeypatch, redis_store) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    monkeypatch.setattr(settings, "context_summary_enabled", True)
    prepared = await ContextCompactor(FakeRegistry(fail=True)).prepare(_ctx(_msgs(40)), SMALL)
    assert prepared.messages is not None and not prepared.summary_used
    assert "omitted" in prepared.messages[1].content


async def test_precompute_builds_summary_before_it_is_needed(monkeypatch, redis_store) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    monkeypatch.setattr(settings, "context_summary_enabled", True)
    monkeypatch.setattr(settings, "context_precompute_ratio", 0.5)
    reg = FakeRegistry("EARLY")
    comp = ContextCompactor(reg)
    comp.schedule_precompute(_ctx(_msgs(14)), [BIG, SMALL])  # well into the small window
    await asyncio.gather(*list(comp._tasks))
    assert len(reg.requests) == 1 and redis_store


async def test_precompute_does_nothing_for_short_chats(monkeypatch, redis_store) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    monkeypatch.setattr(settings, "context_summary_enabled", True)
    comp = ContextCompactor(FakeRegistry())
    comp.schedule_precompute(_ctx(_msgs(2)), [BIG, SMALL])
    assert not comp._tasks


# ── router integration ────────────────────────────────────────────────────────


def _router(reg: FakeRegistry) -> FallbackRouter:
    breaker = MagicMock()

    class _Guard:
        async def __aenter__(self):
            return True

        async def __aexit__(self, *a):
            return False

    breaker.guard_async = lambda key: _Guard()
    return FallbackRouter(reg, breaker, MagicMock())


async def test_router_skips_small_target_and_records_it() -> None:
    reg = FakeRegistry()
    ctx = _ctx(_msgs(40))
    _, target = await _router(reg).execute(ctx, [SMALL, BIG], timeout_seconds=5)
    assert target == BIG
    assert [(p, len(r.messages)) for p, r in reg.requests] == [("groq", len(ctx.messages))]
    assert ctx.context_skipped_targets == ["ollama:tiny:1b"]
    assert ctx.context_compacted_messages == 0


async def test_router_compacts_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr(settings, "context_compaction_enabled", True)
    reg = FakeRegistry()
    ctx = _ctx(_msgs(40))
    _, target = await _router(reg).execute(ctx, [SMALL, BIG], timeout_seconds=5)
    assert target == SMALL
    assert ctx.context_compacted_messages > 0 and ctx.context_tokens_saved > 0
    assert len(reg.requests[0][1].messages) < len(ctx.messages)


async def test_all_targets_too_small_raises_413() -> None:
    ctx = _ctx(_msgs(40))
    with pytest.raises(COALAIError) as ei:
        await _router(FakeRegistry()).execute(ctx, [SMALL], timeout_seconds=5)
    assert ei.value.error_type == COALAIErrorType.CONTEXT_TOO_LONG
    assert ei.value.http_status == 413
