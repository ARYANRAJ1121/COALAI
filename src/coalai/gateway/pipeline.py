"""
Request execution pipeline.

This module orchestrates the Milestone 1 "Iron Path":
  Receive → Build context → Auth → Rate-limit → Validate →
  Execute → Account → Respond

Each stage is a discrete function that reads from / writes to the
PipelineContext. No stage contains HTTP concerns (that lives in router.py).
No stage contains provider-specific logic (that lives in providers/).

Pipeline design principles:
  - Each stage produces a clearly defined side effect on PipelineContext.
  - Failure in any critical stage raises COALAIError (never raw exceptions).
  - Auth must complete before any tenant_id appears in logs.
  - Accounting write (Option A) happens before the response is sent.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession

from coalai.accounting.service import (
    AccountingError,
    confirm_pending,
    write_confirmed,
    write_pending,
)
from coalai.auth.service import verify_api_key
from coalai.cache.redis_client import (
    redis_check_quotas,
    redis_complete_idempotency,
    redis_get_checked,
    redis_set_if_absent,
)
from coalai.config import settings
from coalai.gateway.schemas import ChatCompletionRequest
from coalai.models.contracts import (
    Message,
    NormalizedChunk,
    NormalizedRequest,
    PipelineContext,
    TenantContext,
    utcnow,
)
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.observability import metrics as m
from coalai.observability.logging import bind_request_context, get_logger
from coalai.providers.base import LLMProvider
from coalai.providers.ollama import OllamaProvider
from coalai.providers.registry import RouteTarget
from coalai.reliability.retry import RetryPolicy, retry_with_backoff
from coalai.reliability.routing import FallbackRouter

log = get_logger(__name__)

_RATE_LIMIT_WINDOW_SECONDS = 60  # 1-minute sliding window
_DAILY_QUOTA_WINDOW_SECONDS = 86400  # 24-hour window
_IDEMPOTENCY_IN_FLIGHT_TTL_SECONDS = 900  # 15 minutes; longer than max stream timeout
_IDEMPOTENCY_REPLAY_MAX_BYTES = 256 * 1024



# ── Stage 1: Build pipeline context from HTTP request ─────────────────────────


def build_context(req: ChatCompletionRequest, *, traceparent: str | None = None) -> PipelineContext:
    """
    Create a new PipelineContext from the parsed HTTP request body.
    At this point, tenant identity is not yet known.

    If a W3C traceparent header is provided and propagation is enabled,
    the trace-id portion is used instead of a random UUID.
    """
    request_id = uuid.uuid4()

    # W3C traceparent: "00-<trace-id>-<parent-id>-<flags>"
    trace_id: str
    trace_flags = "01"
    if traceparent and settings.traceparent_propagation_enabled:
        parts = traceparent.split("-")
        valid_traceparent = (
            len(parts) == 4
            and bool(re.fullmatch(r"[0-9a-f]{2}", parts[0]))
            and parts[0] != "ff"
            and bool(re.fullmatch(r"[0-9a-f]{32}", parts[1]))
            and parts[1] != "0" * 32
            and bool(re.fullmatch(r"[0-9a-f]{16}", parts[2]))
            and parts[2] != "0" * 16
            and bool(re.fullmatch(r"[0-9a-f]{2}", parts[3]))
        )
        if valid_traceparent:
            trace_id = parts[1]
            trace_flags = parts[3]
        else:
            trace_id = str(uuid.uuid4()).replace("-", "")
    else:
        trace_id = str(uuid.uuid4()).replace("-", "")  # Phase 4: use OTEL trace ID

    # Log request received with null tenant_id (pre-auth — v0.3 FIX 3)
    bind_request_context(
        request_id=str(request_id),
        trace_id=trace_id,
        tenant_id=None,  # MUST be None until auth completes
    )
    log.info("request_received", path="/v1/chat/completions", stream=req.stream)

    messages = [
        Message(
            role=m.role,
            content=m.content,
            name=m.name,
            tool_calls=m.tool_calls,
            tool_call_id=m.tool_call_id,
        )
        for m in req.messages
    ]

    return PipelineContext(
        request_id=request_id,
        trace_id=trace_id,
        received_at=utcnow(),
        messages=messages,
        model_hint=req.model,
        stream=req.stream,
        trace_flags=trace_flags,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        stop=req.stop,
        seed=req.seed,
        idempotency_key=req.idempotency_key,
        tools=req.tools,
        tool_choice=req.tool_choice,
    )


# ── Stage 2: Authentication ────────────────────────────────────────────────────


async def run_auth(
    ctx: PipelineContext,
    raw_key: str,
    session: AsyncSession,
) -> None:
    """
    Verify the API key and populate ctx.tenant_context.
    After this stage, bind tenant_id to the log context.

    Raises COALAIError on auth failure.
    """
    tenant_ctx: TenantContext = await verify_api_key(raw_key, session)
    ctx.tenant_context = tenant_ctx

    # Now that tenant identity is verified, bind tenant_id to log context
    bind_request_context(
        request_id=str(ctx.request_id),
        trace_id=ctx.trace_id,
        tenant_id=str(tenant_ctx.tenant_id),
    )
    log.debug("auth_completed", api_key_id=str(tenant_ctx.api_key_id))


# ── Stage 3: Rate limiting ─────────────────────────────────────────────────────


async def run_rate_limit(ctx: PipelineContext) -> None:
    """
    Atomically enforce per-tenant RPM and RPD quotas in Redis.

    Quota enforcement fails closed: if Redis is unavailable, do not execute a
    provider request without the configured tenant limits.

    Raises COALAIError(RATE_LIMITED) if RPM is exceeded.
    Raises COALAIError(DAILY_QUOTA_EXCEEDED) if RPD is exceeded.
    """
    assert ctx.tenant_context is not None
    tenant_id = str(ctx.tenant_context.tenant_id)
    rpm_limit = ctx.tenant_context.quotas.requests_per_minute
    rpd_limit = ctx.tenant_context.quotas.requests_per_day

    # Both counters are checked and incremented in one Redis script, so a
    # concurrent request cannot slip between a read and an increment.
    now_ts = int(utcnow().timestamp())
    minute_window = now_ts // _RATE_LIMIT_WINDOW_SECONDS
    minute_key = f"coal:ratelimit:{tenant_id}:{minute_window}"

    date_str = utcnow().strftime("%Y-%m-%d")
    daily_key = f"coal:rpd:{tenant_id}:{date_str}"
    quota_result = await redis_check_quotas(
        rpm_key=minute_key,
        rpd_key=daily_key,
        rpm_limit=rpm_limit,
        rpd_limit=rpd_limit,
        rpm_ttl_seconds=_RATE_LIMIT_WINDOW_SECONDS * 2,
        rpd_ttl_seconds=_DAILY_QUOTA_WINDOW_SECONDS * 2,
    )
    if quota_result is None:
        raise COALAIError(
            COALAIErrorType.SERVICE_UNAVAILABLE,
            "Tenant quota enforcement is temporarily unavailable; retry shortly.",
            http_status=503,
        )

    allowed, exceeded, rpm_count, rpd_count = quota_result
    if not allowed and exceeded == "rpm":
        m.record_rate_limit_exceeded(tenant_id=tenant_id)
        log.warning(
            "rate_limit_exceeded",
            tenant_id=tenant_id,
            count=rpm_count,
            limit=rpm_limit,
        )
        raise COALAIError(
            COALAIErrorType.RATE_LIMITED,
            f"Rate limit exceeded: {rpm_count}/{rpm_limit} requests per minute",
            http_status=429,
        )

    if not allowed and exceeded == "rpd":
        log.warning(
            "daily_quota_exceeded",
            tenant_id=tenant_id,
            count=rpd_count,
            limit=rpd_limit,
        )
        raise COALAIError(
            COALAIErrorType.DAILY_QUOTA_EXCEEDED,
            f"Daily quota exceeded: {rpd_count}/{rpd_limit} requests per day",
            http_status=429,
        )


async def check_idempotency(ctx: PipelineContext) -> None:
    """
    Check if an idempotency key was provided and whether it is already in flight
    or previously executed.

    Prevents duplicate executions and double-billing.
    """
    if not ctx.idempotency_key or not ctx.tenant_context:
        return

    tenant_id = str(ctx.tenant_context.tenant_id)
    idem_key = f"coal:idempotency:{tenant_id}:{ctx.idempotency_key}"

    fingerprint_payload = {
        "model": ctx.model_hint,
        "messages": [asdict(message) for message in ctx.messages],
        "stream": ctx.stream,
        "max_tokens": ctx.max_tokens,
        "temperature": ctx.temperature,
        "stop": ctx.stop,
        "seed": ctx.seed,
        "tools": ctx.tools,
        "tool_choice": ctx.tool_choice,
    }
    ctx.idempotency_fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    reservation = f"in_flight:{ctx.request_id}"
    for _ in range(2):
        reserved = await redis_set_if_absent(
            idem_key,
            reservation,
            ttl_seconds=_IDEMPOTENCY_IN_FLIGHT_TTL_SECONDS,
            use_case="idempotency",
        )
        if reserved is None:
            raise COALAIError(
                COALAIErrorType.SERVICE_UNAVAILABLE,
                "Idempotency protection is temporarily unavailable; retry shortly.",
                http_status=503,
            )
        if reserved:
            return

        existing_value, available = await redis_get_checked(idem_key, use_case="idempotency")
        if not available:
            raise COALAIError(
                COALAIErrorType.SERVICE_UNAVAILABLE,
                "Idempotency protection is temporarily unavailable; retry shortly.",
                http_status=503,
            )
        if existing_value is None:
            continue
        if existing_value.startswith("completed:"):
            try:
                completed = json.loads(existing_value[len("completed:"):])
            except json.JSONDecodeError:
                completed = None
            if isinstance(completed, dict) and completed.get("fingerprint") != ctx.idempotency_fingerprint:
                break
            if (
                isinstance(completed, dict)
                and completed.get("fingerprint") == ctx.idempotency_fingerprint
                and not ctx.stream
                and isinstance(completed.get("response"), dict)
            ):
                ctx.idempotency_replay_response = completed["response"]
                return
            if isinstance(completed, dict) and ctx.stream:
                raise COALAIError(
                    COALAIErrorType.IDEMPOTENCY_CONFLICT,
                    "Streaming responses prevent duplicate execution but cannot be replayed. Use a buffered request to enable replay.",
                    http_status=409,
                )
        break

    raise COALAIError(
        COALAIErrorType.IDEMPOTENCY_CONFLICT,
        "A request with this idempotency key is already in flight, has completed, or was reused with a different payload.",
        http_status=409,
    )


async def finalize_idempotency(
    ctx: PipelineContext,
    *,
    response_body: dict[str, object] | None = None,
) -> None:
    """Persist a successful idempotent result for replay for 24 hours."""
    if not ctx.idempotency_key or not ctx.tenant_context:
        return

    tenant_id = str(ctx.tenant_context.tenant_id)
    idem_key = f"coal:idempotency:{tenant_id}:{ctx.idempotency_key}"

    replay_body = response_body if not ctx.stream else None
    if replay_body is not None:
        encoded_size = len(json.dumps(replay_body, separators=(",", ":")).encode("utf-8"))
        if encoded_size > _IDEMPOTENCY_REPLAY_MAX_BYTES:
            log.warning(
                "idempotency_response_too_large_to_replay",
                request_id=str(ctx.request_id),
                response_size_bytes=encoded_size,
            )
            replay_body = None

    completed_record = {
        "fingerprint": ctx.idempotency_fingerprint,
        "response": replay_body,
    }
    completed_value = "completed:" + json.dumps(
        completed_record, sort_keys=True, separators=(",", ":")
    )
    completed = await redis_complete_idempotency(
        idem_key,
        expected_value=f"in_flight:{ctx.request_id}",
        completed_value=completed_value,
        ttl_seconds=86400,
    )
    if completed is not True:
        raise COALAIError(
            COALAIErrorType.SERVICE_UNAVAILABLE,
            "Could not finalize idempotency protection; retry with the same key.",
            http_status=503,
        )



async def resolve_and_validate_model(
    ctx: PipelineContext,
    session: AsyncSession | None = None,
) -> str:
    """
    Determine the model to use and enforce:
      1. Tenant's enabled_models allowlist (if non-empty).
      2. Model existence & active status in model_registry DB (if DB available).

    Raises COALAIError(MODEL_ACCESS_DENIED) if tenant is not permitted.
    Raises COALAIError(MODEL_NOT_FOUND) if model is unknown/disabled.
    """
    from sqlalchemy import select
    from coalai.db.models import ModelRegistry

    model = ctx.model_hint or settings.ollama_default_model

    # 1. Tenant allowlist enforcement
    if ctx.tenant_context and ctx.tenant_context.enabled_models:
        allowed = ctx.tenant_context.enabled_models
        # Special alias "default" maps to default model
        effective = settings.ollama_default_model if model == "default" else model
        # The "default" entry permits only the "default" alias, never arbitrary models.
        permitted = model in allowed or effective in allowed or (model == "default" and "default" in allowed)
        if not permitted:
            log.warning(
                "model_access_denied",
                tenant_id=str(ctx.tenant_id),
                model=model,
                allowed=allowed,
            )
            raise COALAIError(
                COALAIErrorType.MODEL_ACCESS_DENIED,
                f"Model '{model}' is not in the allowed models list for this tenant",
                http_status=403,
            )

    # 2. Database ModelRegistry validation (if model is explicitly specified and not "default")
    if session is not None and ctx.model_hint and ctx.model_hint != "default":
        try:
            stmt = select(ModelRegistry).where(ModelRegistry.model_id == ctx.model_hint)
            result = await session.execute(stmt)
            db_model = result.scalar_one_or_none()
            if db_model is not None and not db_model.enabled:
                raise COALAIError(
                    COALAIErrorType.MODEL_NOT_FOUND,
                    f"Model '{ctx.model_hint}' is currently disabled in the registry",
                    http_status=404,
                )
        except COALAIError:
            raise
        except Exception as exc:
            # DB registry check fails open if table not populated or connection error
            log.debug("model_registry_check_skipped", error=str(exc))

    log.debug("model_resolved_and_validated", model=model, hint=ctx.model_hint)
    return model


def resolve_model(ctx: PipelineContext) -> str:
    """Backwards-compatible synchronous resolver."""
    model = ctx.model_hint or settings.ollama_default_model
    log.debug("model_resolved", model=model, hint=ctx.model_hint)
    return model


# ── Stage 5: Execute (non-streaming) ──────────────────────────────────────────


async def execute_completion(
    ctx: PipelineContext,
    model: str | None = None,
    provider: LLMProvider | None = None,
    policy: RetryPolicy | None = None,
    *,
    targets: list[RouteTarget] | None = None,
    router: FallbackRouter | None = None,
) -> None:
    """
    Execute completion across target routes with circuit breaker and fallback.
    Maintains backwards-compatibility with direct (model, provider, policy) signatures.
    """
    if router is not None and targets:
        result, target_used = await router.execute(
            ctx,
            targets,
            timeout_seconds=settings.provider_timeout_seconds,
        )
        ctx.result = result
        ctx.all_attempts.append(result)
        log.info(
            "execution_completed",
            model=target_used.model,
            provider=target_used.provider_id,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=round(result.provider_latency_ms, 1),
        )
        return

    # Direct single-provider execution fallback
    assert provider is not None, "Either (router, targets) or (provider, model) must be provided"
    assert model is not None
    if policy is None:
        policy = RetryPolicy.from_settings()

    normalized_req = NormalizedRequest(
        messages=ctx.messages,
        model=model,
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

    attempt_number = 0

    async def _call():
        nonlocal attempt_number
        attempt_number += 1
        result = await provider.complete(
            normalized_req,
            timeout_seconds=settings.provider_timeout_seconds,
        )
        return result

    result = await retry_with_backoff(
        _call,
        policy=policy,
        request_id=str(ctx.request_id),
    )

    ctx.result = result
    ctx.all_attempts.append(result)
    if ctx.routing_reason is None:
        ctx.routing_reason = "direct_provider_execution"

    log.info(
        "execution_completed",
        model=model,
        provider=provider.provider_id,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=round(result.provider_latency_ms, 1),
    )


# ── Stage 5 (streaming variant) ───────────────────────────────────────────────


async def execute_stream(
    ctx: PipelineContext,
    model: str | None = None,
    provider: LLMProvider | None = None,
    *,
    targets: list[RouteTarget] | None = None,
    router: FallbackRouter | None = None,
) -> AsyncIterator[NormalizedChunk]:
    """
    Execute streaming completion across target routes with circuit breaker and fallback.
    """
    ctx.provider_started_at = utcnow()
    if router is not None and targets:
        return await router.stream(
            ctx,
            targets,
            timeout_seconds=settings.provider_streaming_timeout_seconds,
        )

    assert provider is not None
    assert model is not None
    ctx.selected_provider = provider.provider_id
    ctx.selected_model = model
    if ctx.routing_reason is None:
        ctx.routing_reason = "direct_provider_execution"
    normalized_req = NormalizedRequest(
        messages=ctx.messages,
        model=model,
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

    # Adapters are async generators: calling stream() returns the iterator, not a coroutine.
    return provider.stream(
        normalized_req,
        timeout_seconds=settings.provider_streaming_timeout_seconds,
    )


# ── Stage 6: Account (non-streaming) ──────────────────────────────────────────


async def run_accounting_confirmed(
    ctx: PipelineContext,
    session: AsyncSession,
) -> None:
    """
    Write a CONFIRMED accounting record (non-streaming path).

    This runs AFTER the provider responds but BEFORE the HTTP response
    is sent to the client. If this fails, raise so the gateway returns 503.
    """
    try:
        event_id = await write_confirmed(ctx, session=session)
        ctx.accounting_event_id = event_id
        ctx.accounting_status = "CONFIRMED"
    except AccountingError as exc:
        log.error(
            "accounting_failed_returning_503",
            request_id=str(ctx.request_id),
            error=str(exc),
        )
        raise COALAIError(
            COALAIErrorType.ACCOUNTING_WRITE_FAILED,
            "Accounting write failed; request cannot be processed",
            http_status=503,
        ) from exc


async def run_accounting_pending(
    ctx: PipelineContext,
    estimated_input_tokens: int,
    session: AsyncSession,
) -> uuid.UUID:
    """
    Write a PENDING accounting record before streaming begins.

    If this fails, raise so the gateway returns 503 before any chunk is sent.
    Returns the event_id needed for the Phase 2 confirm call.
    """
    try:
        event_id = await write_pending(
            ctx,
            estimated_input_tokens=estimated_input_tokens,
            session=session,
        )
        ctx.accounting_event_id = event_id
        ctx.accounting_status = "PENDING"
        return event_id
    except AccountingError as exc:
        log.error(
            "accounting_pending_failed_returning_503",
            request_id=str(ctx.request_id),
            error=str(exc),
        )
        raise COALAIError(
            COALAIErrorType.ACCOUNTING_WRITE_FAILED,
            "Accounting write failed; request cannot be processed",
            http_status=503,
        ) from exc
