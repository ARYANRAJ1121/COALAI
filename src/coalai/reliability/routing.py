"""
Fallback Routing Engine.

Orchestrates multi-provider/model fallback execution with circuit breaker protection.
Dispatches requests down an ordered chain of RouteTargets:
  - If a target's circuit breaker is OPEN, it is skipped fast.
  - If a target fails with retryable errors (after retry exhaustion), its breaker records the failure
    and the router transparently falls back to the next target.
  - If a target fails with a non-retryable error (e.g., 400 Bad Request), it fails immediately
    without trying fallbacks.
  - For streaming, fallback is permitted ONLY before the first chunk is emitted.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator

from coalai.accounting import reservation as budget_reservation
from coalai.accounting.cost import calculate_cost
from coalai.config import settings
from coalai.models.contracts import (
    ExecutionResult,
    NormalizedChunk,
    NormalizedRequest,
    PipelineContext,
    utcnow,
)
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.observability.logging import get_logger
from coalai.providers.registry import ProviderRegistry, RouteTarget
from coalai.reliability.circuit_breaker import CircuitBreaker, DistributedTicket
from coalai.reliability.context import (
    _MESSAGE_OVERHEAD,
    ContextCompactor,
    estimate_tokens,
)
from coalai.reliability.retry import RetryPolicy, retry_with_backoff
from coalai.reliability.tokens import calibrator, request_chars

_SECRET_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[^\s'\"\\]+"),
    re.compile(r"(?i)((?:x-api-key|api[-_]?key|authorization)['\"]?\s*[:=]\s*['\"]?)[^\s'\",\\]+"),
    re.compile(r"\b(?:(?:gsk|sk|coal_sk|coal)_|sk-)[A-Za-z0-9_\-]{16,}"),
)


def redact_secrets(text: str) -> str:
    """Remove credentials from text that is returned to API callers."""
    out = text
    for pat in _SECRET_PATTERNS[:2]:
        out = pat.sub(lambda m: m.group(1) + "***", out)
    return _SECRET_PATTERNS[2].sub("***", out)


log = get_logger(__name__)

# Used when the client sends no max_tokens. Pessimistic on purpose: the budget
# guard must assume a long answer, not a short one.
DEFAULT_OUTPUT_TOKEN_ESTIMATE = 4096


def _estimate_input_tokens(ctx: PipelineContext, target: RouteTarget | None = None) -> int:
    """Upper-bound token estimate: message text, tool calls and tool definitions."""
    cpt = calibrator.chars_per_token(target.key if target else None)
    tokens = estimate_tokens(ctx.messages, cpt)
    if ctx.tools:
        tokens += int(len(json.dumps(ctx.tools, default=str)) / cpt) + 1
    return tokens


def _fits_budget(ctx: PipelineContext, target: RouteTarget) -> bool:
    """
    True when this target's worst-case cost fits in the tenant's remaining monthly headroom.
    Tenants without a budget (headroom is None) always fit.
    Unpriced cloud routes do not fit: a budgeted tenant cannot be charged an unknown amount.
    """
    headroom = ctx.budget_headroom_usd
    if headroom is None:
        return True
    worst_case = calculate_cost(
        target.provider_id,
        target.model,
        input_tokens=_estimate_input_tokens(ctx, target),
        output_tokens=ctx.max_tokens or DEFAULT_OUTPUT_TOKEN_ESTIMATE,
    )
    return worst_case is not None and worst_case <= headroom


def _worst_case_cost(ctx: PipelineContext, target: RouteTarget) -> float | None:
    return calculate_cost(
        target.provider_id,
        target.model,
        input_tokens=_estimate_input_tokens(ctx, target),
        output_tokens=ctx.max_tokens or DEFAULT_OUTPUT_TOKEN_ESTIMATE,
    )


async def _reserve_budget(ctx: PipelineContext, target: RouteTarget, ttl_seconds: float) -> bool:
    """Hold this call's worst-case cost against the tenant's headroom. True if no cap applies."""
    if ctx.budget_headroom_usd is None or ctx.tenant_context is None:
        return True
    cost = _worst_case_cost(ctx, target)
    if cost is None or cost <= 0:
        return True
    return await budget_reservation.reserve(
        ctx.tenant_context.tenant_id, ctx.request_id, cost, ctx.budget_headroom_usd, ttl_seconds=ttl_seconds
    )


async def release_budget(ctx: PipelineContext) -> None:
    """Give back this request's budget hold. Safe to call twice, and when Redis is down."""
    if ctx.budget_headroom_usd is not None and ctx.tenant_context is not None:
        await budget_reservation.release(ctx.tenant_context.tenant_id, ctx.request_id)


def _context_too_long(target: RouteTarget) -> COALAIError:
    return COALAIError(
        COALAIErrorType.CONTEXT_TOO_LONG,
        f"The conversation does not fit the context window of {target.key}",
        http_status=413,
    )


class _TrackedStream:
    """Track a selected provider stream until it completes or is abandoned."""

    def __init__(
        self,
        first_chunk: NormalizedChunk | None,
        source: AsyncIterator[NormalizedChunk],
        breaker: CircuitBreaker,
        key: str,
        ticket: int | DistributedTicket,
        *,
        complete: bool = False,
    ) -> None:
        self._first_chunk = first_chunk
        self._source = source
        self._breaker = breaker
        self._key = key
        self._ticket = ticket
        self._closed = complete

    def __aiter__(self) -> _TrackedStream:
        return self

    async def __anext__(self) -> NormalizedChunk:
        if self._closed:
            raise StopAsyncIteration
        if self._first_chunk is not None:
            chunk = self._first_chunk
            self._first_chunk = None
            return chunk

        try:
            return await self._source.__anext__()
        except StopAsyncIteration:
            self._closed = True
            await self._breaker.report_success(self._key, self._ticket)
            raise
        except asyncio.CancelledError:
            await self.aclose()
            raise
        except COALAIError as exc:
            self._closed = True
            if exc.retryable:
                await self._breaker.report_failure(self._key, self._ticket, exc)
            else:
                await self._breaker.report_release(self._key, self._ticket)
            await self._close_source()
            raise
        except Exception:
            await self.aclose()
            raise

    async def _close_source(self) -> None:
        close = getattr(self._source, "aclose", None)
        if close is not None:
            try:
                await close()
            except Exception:
                log.debug("provider_stream_close_failed", target=self._key, exc_info=True)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._breaker.report_release(self._key, self._ticket)
        await self._close_source()


class FallbackRouter:
    """Dispatches calls across an ordered target chain with circuit breaker guards."""

    def __init__(
        self,
        registry: ProviderRegistry,
        circuit_breaker: CircuitBreaker,
        retry_policy: RetryPolicy,
        compactor: ContextCompactor | None = None,
    ) -> None:
        self.compactor = compactor or ContextCompactor(registry)
        self.registry = registry
        self.circuit_breaker = circuit_breaker
        self.retry_policy = retry_policy

    async def execute(
        self,
        ctx: PipelineContext,
        targets: list[RouteTarget],
        *,
        timeout_seconds: float,
    ) -> tuple[ExecutionResult, RouteTarget]:
        """Run the fallback loop, then release this request's budget reservation."""
        try:
            return await self._execute(ctx, targets, timeout_seconds=timeout_seconds)
        finally:
            await release_budget(ctx)

    async def _execute(
        self,
        ctx: PipelineContext,
        targets: list[RouteTarget],
        *,
        timeout_seconds: float,
    ) -> tuple[ExecutionResult, RouteTarget]:
        """
        Execute a non-streaming completion against the first available target.
        Returns the ExecutionResult and the target that succeeded.
        """
        if not targets:
            raise COALAIError(
                COALAIErrorType.ALL_PROVIDERS_FAILED,
                "No route targets configured for this request",
                http_status=503,
            )

        last_error: COALAIError | None = None
        attempted = False
        skipped_for_budget = False
        skipped_for_context = False

        for idx, target in enumerate(targets):
            key = target.key

            prepared = await self.compactor.prepare(ctx, target)
            messages = prepared.messages
            if messages is None:
                skipped_for_context = True
                ctx.context_skipped_targets.append(key)
                log.warning("fallback_skipped_context", target=key, request_id=str(ctx.request_id))
                last_error = _context_too_long(target)
                continue
            ctx.context_compacted_messages = prepared.dropped
            ctx.context_tokens_saved = prepared.tokens_saved
            ctx.context_summary_used = prepared.summary_used

            if not _fits_budget(ctx, target):
                skipped_for_budget = True
                log.warning(
                    "fallback_skipped_budget",
                    target=key,
                    headroom_usd=ctx.budget_headroom_usd,
                    request_id=str(ctx.request_id),
                )
                last_error = COALAIError(
                    COALAIErrorType.BUDGET_EXCEEDED,
                    f"Target {key} would exceed the remaining monthly budget",
                    http_status=402,
                )
                continue
            if not await _reserve_budget(ctx, target, timeout_seconds + 30):
                skipped_for_budget = True
                log.warning("fallback_skipped_budget_reserved", target=key, request_id=str(ctx.request_id))
                last_error = COALAIError(
                    COALAIErrorType.BUDGET_EXCEEDED,
                    f"Target {key} would exceed the remaining monthly budget",
                    http_status=402,
                )
                continue
            attempted = True

            try:
                async with self.circuit_breaker.guard_async(key) as permitted:
                    if not permitted:
                        log.warning(
                            "circuit_breaker_open_skipping_target",
                            target=key,
                            request_id=str(ctx.request_id),
                        )
                        last_error = COALAIError(
                            COALAIErrorType.CIRCUIT_BREAKER_OPEN,
                            f"Circuit breaker is OPEN for target {key}",
                        )
                        continue

                    provider = self.registry.get_provider(target.provider_id)
                    if provider is None:
                        log.error("provider_not_found_in_registry", provider_id=target.provider_id)
                        continue

                    normalized_req = NormalizedRequest(
                        messages=messages,
                        model=target.model,
                        stream=False,
                        request_id=ctx.request_id,
                        max_tokens=ctx.max_tokens,
                        temperature=ctx.temperature,
                        stop=ctx.stop,
                        seed=ctx.seed,
                        tools=ctx.tools,
                        tool_choice=ctx.tool_choice,
                        traceparent=ctx.outgoing_traceparent if settings.traceparent_propagation_enabled else None,
                    )

                    log.debug("attempting_target_execution", target=key, request_id=str(ctx.request_id))

                    async def _call():
                        return await provider.complete(normalized_req, timeout_seconds=timeout_seconds)

                    result = await retry_with_backoff(
                        _call,
                        policy=self.retry_policy,
                        request_id=str(ctx.request_id),
                    )

                    ctx.routing_reason = "primary_target" if idx == 0 else f"fallback_{target.provider_id}:{target.model}"
                    calibrator.observe(
                        key,
                        request_chars(messages, ctx.tools),
                        result.input_tokens,
                        overhead_tokens=_MESSAGE_OVERHEAD * len(messages),
                    )
                    self.compactor.schedule_precompute(ctx, targets)
                    return result, target

            except COALAIError as exc:
                last_error = exc
                if not exc.retryable:
                    log.debug("fallback_aborted_non_retryable", target=key, error_type=exc.error_type)
                    raise

                log.warning(
                    "target_failed_falling_back",
                    failed_target=key,
                    error_type=exc.error_type,
                    remaining_targets=len(targets) - (idx + 1),
                    request_id=str(ctx.request_id),
                )

        if not attempted and (skipped_for_budget or skipped_for_context) and last_error is not None:
            # Nothing ran because every route would overspend the monthly cap.
            raise last_error

        raise COALAIError(
            COALAIErrorType.ALL_PROVIDERS_FAILED,
            f"All provider targets failed or circuit breakers are OPEN. Last error: {redact_secrets(last_error.message) if last_error else 'none'}",
            http_status=503,
        )

    async def stream(
        self,
        ctx: PipelineContext,
        targets: list[RouteTarget],
        *,
        timeout_seconds: float,
    ) -> AsyncIterator[NormalizedChunk]:
        """Open a stream. The gateway releases the reservation when the stream ends (TTL is the backstop)."""
        try:
            return await self._stream(ctx, targets, timeout_seconds=timeout_seconds)
        except BaseException:
            await release_budget(ctx)
            raise

    async def _stream(
        self,
        ctx: PipelineContext,
        targets: list[RouteTarget],
        *,
        timeout_seconds: float,
    ) -> AsyncIterator[NormalizedChunk]:
        """
        Execute streaming with fallback allowed strictly before the first chunk is emitted.
        Once the first chunk is emitted, streaming is committed to that target.
        """
        if not targets:
            raise COALAIError(
                COALAIErrorType.ALL_PROVIDERS_FAILED,
                "No route targets configured for streaming",
                http_status=503,
            )

        last_error: COALAIError | None = None
        attempted = False
        skipped_for_budget = False
        skipped_for_context = False

        for idx, target in enumerate(targets):
            key = target.key

            prepared = await self.compactor.prepare(ctx, target)
            messages = prepared.messages
            if messages is None:
                skipped_for_context = True
                ctx.context_skipped_targets.append(key)
                log.warning("fallback_skipped_context", target=key, request_id=str(ctx.request_id))
                last_error = _context_too_long(target)
                continue
            ctx.context_compacted_messages = prepared.dropped
            ctx.context_tokens_saved = prepared.tokens_saved
            ctx.context_summary_used = prepared.summary_used

            if not _fits_budget(ctx, target):
                skipped_for_budget = True
                log.warning(
                    "stream_fallback_skipped_budget",
                    target=key,
                    headroom_usd=ctx.budget_headroom_usd,
                    request_id=str(ctx.request_id),
                )
                last_error = COALAIError(
                    COALAIErrorType.BUDGET_EXCEEDED,
                    f"Target {key} would exceed the remaining monthly budget",
                    http_status=402,
                )
                continue
            if not await _reserve_budget(ctx, target, timeout_seconds + 30):
                skipped_for_budget = True
                last_error = COALAIError(
                    COALAIErrorType.BUDGET_EXCEEDED,
                    f"Target {key} would exceed the remaining monthly budget",
                    http_status=402,
                )
                continue
            attempted = True

            ticket = await self.circuit_breaker.acquire(key)
            if ticket is None:
                log.warning("circuit_breaker_open_skipping_stream_target", target=key)
                last_error = COALAIError(
                    COALAIErrorType.CIRCUIT_BREAKER_OPEN,
                    f"Circuit breaker is OPEN for target {key}",
                )
                continue

            provider = self.registry.get_provider(target.provider_id)
            if provider is None:
                await self.circuit_breaker.report_release(key, ticket)
                continue

            normalized_req = NormalizedRequest(
                messages=messages,
                model=target.model,
                stream=True,
                request_id=ctx.request_id,
                max_tokens=ctx.max_tokens,
                temperature=ctx.temperature,
                stop=ctx.stop,
                seed=ctx.seed,
                tools=ctx.tools,
                tool_choice=ctx.tool_choice,
                traceparent=ctx.outgoing_traceparent if settings.traceparent_propagation_enabled else None,
            )

            try:
                try:
                    # Adapters are async generators: calling stream() returns the iterator, not a coroutine.
                    chunk_iter = provider.stream(normalized_req, timeout_seconds=timeout_seconds)
                    first_chunk = await chunk_iter.__anext__()
                    ctx.selected_provider = target.provider_id
                    ctx.selected_model = target.model
                    ctx.routing_reason = "primary_target" if idx == 0 else f"fallback_{target.provider_id}:{target.model}"
                    if (first_chunk.content or first_chunk.tool_calls) and ctx.first_token_at is None:
                        ctx.first_token_at = utcnow()
                    self.compactor.schedule_precompute(ctx, targets)
                    return _TrackedStream(first_chunk, chunk_iter, self.circuit_breaker, key, ticket)

                except StopAsyncIteration:
                    await self.circuit_breaker.report_success(key, ticket)
                    ctx.selected_provider = target.provider_id
                    ctx.selected_model = target.model
                    ctx.routing_reason = "primary_target" if idx == 0 else f"fallback_{target.provider_id}:{target.model}"
                    return _TrackedStream(
                        None,
                        _empty_stream(),
                        self.circuit_breaker,
                        key,
                        ticket,
                        complete=True,
                    )

                except asyncio.CancelledError:
                    await self.circuit_breaker.report_release(key, ticket)
                    raise

                except COALAIError as exc:
                    if not exc.retryable:
                        await self.circuit_breaker.report_release(key, ticket)
                    else:
                        await self.circuit_breaker.report_failure(key, ticket, exc)
                    raise

                except Exception:
                    await self.circuit_breaker.report_release(key, ticket)
                    raise

            except COALAIError as exc:
                last_error = exc
                if not exc.retryable:
                    raise

                log.warning(
                    "stream_target_init_failed_falling_back",
                    failed_target=key,
                    error_type=exc.error_type,
                    remaining_targets=len(targets) - (idx + 1),
                )

        if not attempted and (skipped_for_budget or skipped_for_context) and last_error is not None:
            raise last_error

        raise COALAIError(
            COALAIErrorType.ALL_PROVIDERS_FAILED,
            f"All streaming provider targets failed. Last error: {redact_secrets(last_error.message) if last_error else 'none'}",
            http_status=503,
        )


async def _empty_stream() -> AsyncIterator[NormalizedChunk]:
    if False:
        yield NormalizedChunk(content="", finish_reason=None)
