"""
Context-window guard and rolling-summary compaction for fallback routing.

Chat APIs are stateless: every request carries the whole conversation, and a failover
sends it again to the next model. Two problems follow:

  * the next model may have a smaller context window, so the call is wasted;
  * long histories are re-billed in full on every turn.

This module lets the router:

  1. estimate how many tokens a conversation needs,
  2. skip targets whose window cannot hold it,
  3. (opt-in) compact the history: keep system messages and the latest turns word for
     word, and replace the older turns with a rolling summary (or, when no summary is
     available, a short "omitted" marker), and
  4. (opt-in) build that summary in the background before it is needed.

Design rules
  * Estimates are pessimistic (about 3 characters per token), like the budget guard.
  * A window of None means "unknown": the target is never skipped for size.
  * Compaction drops turns in blocks so the summarized prefix stays identical between
    turns. That keeps provider-side prompt caching useful and keeps summary keys stable.
  * Summaries are keyed by a hash of the exact messages they cover, so no conversation ID
    is needed: the same prefix always maps to the same summary.
  * The summarizer must be a zero-cost target (for example Ollama). A priced or unpriced
    cloud model is refused, so memory can never spend a tenant's budget unseen.
  * Summaries contain user content. They are stored in Redis with a TTL and only when
    summaries are explicitly enabled.
  * Every failure (Redis down, summarizer down or slow) degrades to the omitted marker.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from coalai.accounting.cost import calculate_cost
from coalai.cache.redis_client import redis_get, redis_set
from coalai.config import settings
from coalai.models.contracts import Message, NormalizedRequest
from coalai.observability.logging import get_logger
from coalai.providers.registry import RouteTarget
from coalai.reliability.tokens import DEFAULT_CHARS_PER_TOKEN, calibrator, message_chars

if TYPE_CHECKING:
    from coalai.models.contracts import PipelineContext
    from coalai.providers.registry import ProviderRegistry

log = get_logger(__name__)

# Reserve for the answer when the client sent no max_tokens.
DEFAULT_OUTPUT_RESERVE = 1024

# Per-message framing overhead (role, separators) in tokens.
_MESSAGE_OVERHEAD = 4

# Tokens kept free for the summary message when summaries are enabled.
SUMMARY_RESERVE_TOKENS = 700
_SUMMARY_MAX_CHARS = 2000

# Window sizes from the gateway's default model catalog for hosted models. Ollama is not
# listed here: its real window is whatever the Ollama server runs with (see
# settings.ollama_context_length), which is usually far smaller than the model's maximum.
# Override or extend with the CONTEXT_WINDOWS setting (keys like "groq:openai/gpt-oss-20b").
DEFAULT_CONTEXT_WINDOWS: dict[str, int] = {
    "groq:openai/gpt-oss-20b": 128000,
    "openrouter:meta-llama/llama-3.1-8b-instruct:free": 128000,
}

_SUMMARY_SYSTEM_PROMPT = (
    "You compress an earlier part of a conversation so another assistant can continue it. "
    "Write a compact summary in plain text, at most 200 words. Keep names, numbers, dates, "
    "file and function names, decisions, user preferences and unresolved questions. "
    "Do not add anything that was not said. Do not answer the conversation."
)


def context_window_for(target: RouteTarget) -> int | None:
    """Known window for this target, or None when it is not configured."""
    configured = settings.context_windows.get(target.key)
    if configured:
        return int(configured)
    if target.provider_id == "ollama":
        return settings.ollama_context_length
    return DEFAULT_CONTEXT_WINDOWS.get(target.key)


def estimate_message_tokens(message: Message, cpt: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Token estimate from text length. cpt is characters per token (learned per model)."""
    return int(message_chars(message) / cpt) + 1 + _MESSAGE_OVERHEAD


def estimate_tokens(messages: list[Message], cpt: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    return sum(estimate_message_tokens(m, cpt) for m in messages)


def input_limit(window: int, max_tokens: int | None) -> int:
    """Tokens available for the prompt once room for the answer is reserved."""
    return max(1, window - (max_tokens or DEFAULT_OUTPUT_RESERVE))


# ── planning ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CompactionPlan:
    system: list[Message]
    dropped: list[Message]  # the older turns that leave the prompt (oldest first)
    tail: list[Message]  # the recent turns kept word for word


def plan_compaction(
    messages: list[Message],
    limit_tokens: int,
    keep_recent: int,
    *,
    block: int = 1,
    reserve_tokens: int = 0,
    cpt: float = DEFAULT_CHARS_PER_TOKEN,
) -> CompactionPlan | None:
    """
    Decide which turns to drop so the conversation fits limit_tokens.

    Keeps every system message and the last `keep_recent` other messages (fewer if
    needed, down to one). The number of dropped messages is rounded up to a multiple of
    `block` so the dropped prefix stays stable between turns. `reserve_tokens` leaves
    room for a summary message. A tool-result message is never separated from the
    assistant message that called it. Returns None when nothing can fit.
    """
    system = [m for m in messages if m.role == "system"]
    rest = [m for m in messages if m.role != "system"]
    if not rest:
        return None
    budget = limit_tokens - reserve_tokens - estimate_tokens(system, cpt)
    if budget <= 0:
        return None

    for keep in range(min(max(keep_recent, 1), len(rest)), 0, -1):
        start = len(rest) - keep
        if estimate_tokens(rest[start:], cpt) > budget:
            continue
        if block > 1 and start > 0:
            start = min(-(-start // block) * block, len(rest) - 1)
        while start > 0 and rest[start].role == "tool":
            start -= 1  # pull in the assistant turn that issued the tool call
        return CompactionPlan(system=system, dropped=rest[:start], tail=rest[start:])
    return None


def omitted_marker(count: int) -> Message:
    return Message(
        role="system",
        content=f"[COALAI: {count} earlier message(s) were omitted to fit this model's context window.]",
    )


def summary_message(text: str) -> Message:
    return Message(
        role="system",
        content=f"Summary of the earlier part of this conversation (written by COALAI):\n{text}",
    )


def build_messages(plan: CompactionPlan, summary: str | None) -> list[Message]:
    note: list[Message] = []
    if plan.dropped:
        note = [summary_message(summary)] if summary else [omitted_marker(len(plan.dropped))]
    return [*plan.system, *note, *plan.tail]


def compact_messages(
    messages: list[Message],
    limit_tokens: int,
    keep_recent: int,
) -> tuple[list[Message], int] | None:
    """Marker-only compaction (no summary). Returns (messages, dropped_count) or None."""
    plan = plan_compaction(messages, limit_tokens, keep_recent, reserve_tokens=_MESSAGE_OVERHEAD + 40)
    if plan is None:
        return None
    out = build_messages(plan, None)
    if estimate_tokens(out) > limit_tokens:
        return None
    return out, len(plan.dropped)


# ── result type ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PreparedMessages:
    messages: list[Message] | None  # None = does not fit this target
    dropped: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    summary_used: bool = False

    @property
    def tokens_saved(self) -> int:
        return max(0, self.tokens_before - self.tokens_after) if self.dropped else 0


# ── hashing helpers ───────────────────────────────────────────────────────────


def _canon(m: Message) -> str:
    return json.dumps([m.role, m.content, m.name, m.tool_calls, m.tool_call_id], sort_keys=True, default=str)


def prefix_keys(dropped: list[Message], block: int) -> list[tuple[int, str]]:
    """(count, key) for every block boundary of the dropped prefix, shortest first."""
    n = len(dropped)
    bounds = list(range(max(block, 1), n, max(block, 1))) + [n]
    keys: list[tuple[int, str]] = []
    h = hashlib.sha256()
    done = 0
    for b in bounds:
        for m in dropped[done:b]:
            h.update(_canon(m).encode("utf-8"))
            h.update(b"\n")
        done = b
        keys.append((b, "coalai:ctxsum:" + h.copy().hexdigest()))
    return keys


def _transcript(messages: list[Message]) -> str:
    cap = settings.context_summary_max_input_chars
    lines = [f"{m.role.upper()}: {(m.content or '')[:1500]}" for m in messages if (m.content or m.tool_calls)]
    text = "\n".join(lines)
    return text[-cap:] if len(text) > cap else text


# ── compactor ─────────────────────────────────────────────────────────────────


class ContextCompactor:
    """Prepares the messages for one target, building rolling summaries when enabled."""

    def __init__(self, registry: ProviderRegistry) -> None:
        self.registry = registry
        self._tasks: set[asyncio.Task] = set()
        self._inflight: dict[str, asyncio.Task] = {}
        self._warned_summarizer = False

    # -- summarizer ---------------------------------------------------------

    def _summarizer(self):
        """The (provider, target) used to write summaries, or None when not allowed."""
        if not settings.context_summary_enabled:
            return None
        try:
            target = RouteTarget.from_key(settings.context_summarizer_target)
        except ValueError:
            return None
        cost = calculate_cost(target.provider_id, target.model, input_tokens=1000, output_tokens=1000)
        if cost != 0.0:
            if not self._warned_summarizer:
                self._warned_summarizer = True
                log.warning("context_summarizer_refused_not_free", target=target.key)
            return None
        provider = self.registry.get_provider(target.provider_id)
        return (provider, target) if provider is not None else None

    async def _write_summary(self, previous: str | None, new_messages: list[Message]) -> str | None:
        found = self._summarizer()
        if found is None:
            return None
        provider, target = found
        body = _transcript(new_messages)
        if not body:
            return previous
        prompt = (f"Existing summary:\n{previous}\n\n" if previous else "") + f"Conversation part to add:\n{body}"
        req = NormalizedRequest(
            messages=[Message(role="system", content=_SUMMARY_SYSTEM_PROMPT), Message(role="user", content=prompt)],
            model=target.model,
            stream=False,
            request_id=uuid.uuid4(),
            max_tokens=350,
            temperature=0.1,
        )
        try:
            result = await asyncio.wait_for(
                provider.complete(req, timeout_seconds=settings.context_summary_timeout_seconds),
                timeout=settings.context_summary_timeout_seconds + 2,
            )
        except Exception as exc:  # noqa: BLE001 - any failure falls back to the omitted marker
            log.warning("context_summary_failed", error=str(exc))
            return None
        text = (result.content or "").strip()
        return text[:_SUMMARY_MAX_CHARS] if text else None

    async def summary_for(self, dropped: list[Message], *, generate: bool) -> tuple[str | None, str]:
        """
        Summary covering `dropped`, built rolling: reuse the longest stored prefix summary
        and summarize only the turns added since. Returns (summary, how) where how is one of
        "hit", "built", "failed", "none".
        """
        if not dropped or not settings.context_summary_enabled:
            return None, "none"
        keys = prefix_keys(dropped, settings.context_summary_block)
        _, full_key = keys[-1]
        cached = await redis_get(full_key, use_case="context_summary")
        if cached:
            return cached, "hit"
        if not generate:
            return None, "none"

        task = self._inflight.get(full_key)
        if task is None:
            task = asyncio.ensure_future(self._build(dropped, keys))
            self._inflight[full_key] = task
            task.add_done_callback(lambda _t, k=full_key: self._inflight.pop(k, None))
        text = await asyncio.shield(task)
        return (text, "built") if text else (None, "failed")

    async def _build(self, dropped: list[Message], keys: list[tuple[int, str]]) -> str | None:
        base_count, base_summary = 0, None
        for count, key in reversed(keys[:-1][-6:]):  # look back over the last few boundaries
            hit = await redis_get(key, use_case="context_summary")
            if hit:
                base_count, base_summary = count, hit
                break
        text = await self._write_summary(base_summary, dropped[base_count:])
        if text:
            await redis_set(keys[-1][1], text, ttl_seconds=settings.context_summary_ttl_seconds, use_case="context_summary")
        return text

    # -- main entry ---------------------------------------------------------

    async def prepare(self, ctx: PipelineContext, target: RouteTarget) -> PreparedMessages:
        from coalai.observability.metrics import (
            record_context_event,
            record_context_tokens_saved,
        )

        cpt = calibrator.chars_per_token(target.key)
        before = estimate_tokens(ctx.messages, cpt)
        window = context_window_for(target)
        if window is None:
            return PreparedMessages(ctx.messages, 0, before, before)
        limit = input_limit(window, ctx.max_tokens)
        if before <= limit:
            return PreparedMessages(ctx.messages, 0, before, before)
        if not settings.context_compaction_enabled:
            record_context_event("skipped")
            return PreparedMessages(None, 0, before, before)

        use_summary = self._summarizer() is not None
        plan = plan_compaction(
            ctx.messages,
            limit,
            settings.context_keep_recent_messages,
            block=settings.context_summary_block if use_summary else 1,
            reserve_tokens=SUMMARY_RESERVE_TOKENS if use_summary else _MESSAGE_OVERHEAD + 40,
            cpt=cpt,
        )
        if plan is None:
            record_context_event("skipped")
            return PreparedMessages(None, 0, before, before)

        summary, how = (None, "none")
        if use_summary and plan.dropped:
            summary, how = await self.summary_for(plan.dropped, generate=True)
            record_context_event({"hit": "summary_cache_hit", "built": "summary_built", "failed": "summary_failed"}.get(how, "compacted"))
        out = build_messages(plan, summary)
        if estimate_tokens(out, cpt) > limit:
            summary = None
            out = build_messages(plan, None)
        if estimate_tokens(out, cpt) > limit:
            record_context_event("skipped")
            return PreparedMessages(None, 0, before, before)

        after = estimate_tokens(out, cpt)
        record_context_event("compacted")
        record_context_tokens_saved(max(0, before - after))
        return PreparedMessages(out, len(plan.dropped), before, after, summary_used=summary is not None)

    # -- background pre-compute --------------------------------------------

    def schedule_precompute(self, ctx: PipelineContext, targets: list[RouteTarget]) -> None:
        """
        After a successful reply, start building the summary the conversation will need
        soon, so a later failover to a smaller model does not wait for the summarizer.
        """
        if not (settings.context_compaction_enabled and settings.context_summary_enabled):
            return
        if self._summarizer() is None:
            return
        windows = [w for w in (context_window_for(t) for t in targets) if w]
        if not windows:
            return
        limit = input_limit(min(windows), ctx.max_tokens)
        soft = int(limit * settings.context_precompute_ratio)
        if estimate_tokens(ctx.messages) < soft:
            return
        plan = plan_compaction(
            ctx.messages,
            soft,
            settings.context_keep_recent_messages,
            block=settings.context_summary_block,
            reserve_tokens=SUMMARY_RESERVE_TOKENS,
        )
        if plan is None or not plan.dropped:
            return
        task = asyncio.ensure_future(self.summary_for(plan.dropped, generate=True))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
