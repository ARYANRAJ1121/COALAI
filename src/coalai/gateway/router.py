"""
FastAPI route handlers for the COALAI gateway.

This module contains ONLY:
  - HTTP request parsing
  - Pipeline orchestration (calling pipeline.py functions in order)
  - HTTP response serialization
  - Error → HTTP response translation

No business logic lives here. Each route handler is a thin shell
around the pipeline functions.
"""

from __future__ import annotations

import asyncio
import hmac
from collections.abc import AsyncGenerator
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from coalai.accounting.cost import calculate_cost
from coalai.accounting.service import confirm_pending
from coalai.auth.service import verify_api_key
from coalai.cache.response_cache import (
    cache_key_for_request,
    deserialize_result,
    get_cached_response,
    is_cacheable,
    serialize_result,
    set_cached_response,
)
from coalai.config import settings
from coalai.db.session import get_db_session, get_session
from coalai.gateway import pipeline
from coalai.gateway.schemas import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionUsageChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    COALAIResponseExtension,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelListResponse,
    ModelObject,
    ReadinessResponse,
    StreamingChoice,
    StreamingDelta,
    UsageInfo,
)
from coalai.models.contracts import PipelineContext, utcnow
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.observability.logging import (
    bind_request_context,
    clear_request_context,
    get_logger,
)
from coalai.observability.metrics import (
    active_requests,
    get_metrics_response,
    record_accounting_failure,
    record_cache_savings,
    record_request_complete,
)
from coalai.providers.ollama import OllamaProvider
from coalai.providers.registry import ProviderRegistry, RouteTarget
from coalai.reliability.retry import RetryPolicy
from coalai.reliability.routing import FallbackRouter, release_budget

log = get_logger(__name__)

router = APIRouter()

_BEARER_PREFIX = "Bearer "


def _filter_targets_by_allowlist(
    targets: list[RouteTarget], ctx: PipelineContext
) -> list[RouteTarget]:
    """
    Drop route targets whose model is not on the tenant's enabled_models list.

    The allowlist is checked against the requested model, but route targets
    (global chain or per-tenant route_order) can name other models, so each
    target must be checked too. With no allowlist, every target is kept.
    """
    tenant = ctx.tenant_context
    allowed = tenant.enabled_models if tenant else []
    if not allowed:
        return targets

    is_default_alias = ctx.model_hint in (None, "default")
    permitted: list[RouteTarget] = []
    for target in targets:
        is_default_target = (
            is_default_alias
            and "default" in allowed
            and target.model == settings.ollama_default_model
        )
        if target.model in allowed or is_default_target:
            permitted.append(target)

    dropped = len(targets) - len(permitted)
    if dropped:
        log.info(
            "route_targets_filtered_by_allowlist",
            tenant_id=str(ctx.tenant_id),
            dropped=dropped,
        )
    if not permitted:
        raise COALAIError(
            COALAIErrorType.MODEL_ACCESS_DENIED,
            "No configured route for this request is permitted by this tenant's allowed models list",
            http_status=403,
        )
    return permitted


def _extract_bearer_token(request: Request) -> str:
    """Extract bearer token from Authorization header. Raises COALAIError on failure."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith(_BEARER_PREFIX) and request.headers.get("x-api-key"):
        # Anthropic-style clients send the key in x-api-key.
        return request.headers["x-api-key"].strip()
    if not auth_header.startswith(_BEARER_PREFIX):
        raise COALAIError(
            COALAIErrorType.AUTHENTICATION_FAILED,
            "Missing or malformed Authorization header. Expected: Bearer <key>",
            http_status=401,
        )
    return auth_header[len(_BEARER_PREFIX):]


def _error_response(exc: COALAIError, request_id: str | None) -> JSONResponse:
    return JSONResponse(
        status_code=exc.http_status,
        content=ErrorResponse(
            error=ErrorDetail(
                error_type=exc.error_type,
                message=exc.message,
                request_id=request_id,
            )
        ).model_dump(),
    )


def _finalize_request(ctx: PipelineContext, *, status: str | None = None) -> None:
    """Record request completion when the response body has actually finished."""
    ctx.responded_at = utcnow()
    final_status = status or (
        "success" if ctx.http_status == 200 else str(getattr(ctx, "_last_error_type", "error"))
    )
    try:
        record_request_complete(ctx, status=final_status)
        log.info(
            "request_completed",
            http_status=ctx.http_status,
            outcome=final_status,
            total_latency_ms=round(ctx.total_latency_ms, 1),
        )
    finally:
        active_requests.dec()
        clear_request_context()


def _get_provider(request: Request) -> OllamaProvider:
    """Retrieve the OllamaProvider singleton from app state."""
    return request.app.state.ollama_provider  # type: ignore[no-any-return]


def _get_retry_policy(request: Request) -> RetryPolicy:
    return request.app.state.retry_policy  # type: ignore[no-any-return]


def _get_fallback_router(request: Request) -> FallbackRouter | None:
    return getattr(request.app.state, "fallback_router", None)


def _get_provider_registry(request: Request) -> ProviderRegistry | None:
    return getattr(request.app.state, "provider_registry", None)


# ── Liveness & readiness ───────────────────────────────────────────────────────


@router.get("/metrics", tags=["observability"], include_in_schema=False)
async def metrics(request: Request) -> Response:
    """Prometheus scrape endpoint protected by a dedicated bearer secret."""
    expected_token = settings.metrics_api_key
    if not expected_token and settings.metrics_api_key_file:
        try:
            expected_token = Path(settings.metrics_api_key_file).read_text(encoding="utf-8").strip()
        except OSError:
            expected_token = ""
    if not expected_token:
        return Response(status_code=404)
    authorization = request.headers.get("authorization", "")
    provided_token = authorization[7:] if authorization.startswith("Bearer ") else ""
    if not hmac.compare_digest(provided_token, expected_token):
        return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
    content, content_type = get_metrics_response()
    return Response(content=content, media_type=content_type)


@router.get("/health", response_model=HealthResponse, tags=["observability"])
async def health() -> HealthResponse:
    """Liveness probe. Returns 200 if the process is alive."""
    return HealthResponse(version=settings.app_version)


@router.get("/ready", tags=["observability"])
async def ready(session: AsyncSession = Depends(get_db_session)) -> JSONResponse:
    """
    Readiness probe. Checks PostgreSQL and Redis connectivity.
    Returns 200 only when both are reachable.
    """
    from sqlalchemy import text

    from coalai.cache.redis_client import redis_ping

    postgres_ok = False
    redis_ok = False

    try:
        await session.execute(text("SELECT 1"))
        postgres_ok = True
    except Exception:
        pass

    redis_ok = await redis_ping()

    http_status = 200 if (postgres_ok and redis_ok) else 503
    return JSONResponse(
        status_code=http_status,
        content=ReadinessResponse(
            status="ready" if (postgres_ok and redis_ok) else "not_ready",
            postgres=postgres_ok,
            redis=redis_ok,
        ).model_dump(),
    )


# ── Models ────────────────────────────────────────────────────────────────────


@router.get("/v1/models", tags=["models"], response_model=ModelListResponse)
async def list_models(
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> ModelListResponse:
    """
    OpenAI-compatible models listing.
    Filters available models based on tenant's enabled_models allowlist.
    """
    raw_key = _extract_bearer_token(request)
    from coalai.db.models import ModelRegistry
    from sqlalchemy import select

    tenant_ctx = await verify_api_key(raw_key, session)

    models_data: list[ModelObject] = []
    try:
        stmt = select(ModelRegistry).where(ModelRegistry.enabled == True)
        if tenant_ctx.enabled_models:
            stmt = stmt.where(ModelRegistry.model_id.in_(tenant_ctx.enabled_models))
        result = await session.execute(stmt)
        db_models = result.scalars().all()

        for m in db_models:
            models_data.append(
                ModelObject(
                    id=m.model_id,
                    object="model",
                    created=int(m.created_at.timestamp()) if m.created_at else 1710000000,
                    owned_by=m.provider,
                    context_window=m.context_window,
                    supports_tools=m.supports_tools,
                    supports_streaming=m.supports_streaming,
                )
            )
    except Exception as exc:
        log.warning("list_models_db_fallback", error=str(exc))

    # Fallback to configured defaults if database table is not populated
    if not models_data:
        allowed = tenant_ctx.enabled_models
        default_models = [
            ("llama3.2:3b", "ollama", 128000, False),
            ("llama3.2:1b", "ollama", 128000, False),
            ("openai/gpt-oss-20b", "groq", 128000, True),
            ("meta-llama/llama-3.1-8b-instruct:free", "openrouter", 128000, True),
        ]
        for mid, prov, ctx_win, tools in default_models:
            if not allowed or mid in allowed:
                models_data.append(
                    ModelObject(
                        id=mid,
                        object="model",
                        created=1710000000,
                        owned_by=prov,
                        context_window=ctx_win,
                        supports_tools=tools,
                        supports_streaming=True,
                    )
                )

    return ModelListResponse(object="list", data=models_data)


# ── Chat completions ───────────────────────────────────────────────────────────


@router.post("/v1/chat/completions", tags=["completions"], response_model=None)
async def chat_completions(
    req: ChatCompletionRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> JSONResponse | StreamingResponse:
    """
    OpenAI-compatible chat completion endpoint.

    Supports both buffered (stream=false) and streaming (stream=true) modes.
    Returns structured JSON errors on all failure cases.
    """
    ctx: PipelineContext | None = None
    stream_lifecycle_deferred = False
    active_requests.inc()
    try:
        # Extract bearer token (pre-auth — tenant_id NOT in logs yet)
        raw_key = _extract_bearer_token(request)

        # Stage 1: Build pipeline context
        ctx = pipeline.build_context(req, traceparent=request.headers.get("traceparent"))
        ctx.cache_opt_in = request.headers.get("x-coalai-cache", "").strip().lower() == "any"
        ctx.include_stream_usage = bool((req.stream_options or {}).get("include_usage"))

        # Stage 2: Auth — after this, tenant_id is bound to log context
        await pipeline.run_auth(ctx, raw_key, session)

        # Stage 3: Rate limiting & daily quotas (fail-closed if Redis unavailable)
        await pipeline.run_rate_limit(ctx)

        # Stage 5: Check idempotency
        await pipeline.check_idempotency(ctx)
        if ctx.idempotency_replay_response is not None:
            ctx.http_status = 200
            return JSONResponse(
                content=ctx.idempotency_replay_response,
                status_code=200,
                headers={"Idempotency-Replayed": "true"},
            )

        # Stage 6: Resolve model policy & targets
        model = await pipeline.resolve_and_validate_model(ctx, session=session)
        registry = _get_provider_registry(request)
        fallback_router = _get_fallback_router(request)

        if registry is not None:
            route_order = ctx.tenant_context.route_order if ctx.tenant_context else []
            if route_order:
                targets = registry.resolve_targets_for_tenant(ctx.model_hint, route_order)
            else:
                targets = registry.resolve_targets(ctx.model_hint)
        else:
            targets = [RouteTarget(provider_id="ollama", model=model)]

        targets = _filter_targets_by_allowlist(targets, ctx)

        provider = _get_provider(request)
        retry_policy = _get_retry_policy(request)

        if not req.stream:
            cache_key: str | None = None
            if is_cacheable(ctx):
                cache_key = cache_key_for_request(
                    ctx,
                    model=model,
                    route_targets=[
                        {"provider": target.provider_id, "model": target.model}
                        for target in targets
                    ],
                )
                cached = await get_cached_response(cache_key)
                if cached is not None:
                    try:
                        ctx.result = deserialize_result(cached)
                        ctx.exact_cache_hit = True
                        ctx.selected_provider = ctx.result.provider_used
                        ctx.selected_model = ctx.result.model_used
                        ctx.routing_reason = "exact_cache_hit"
                        saved_cost_usd = calculate_cost(
                            ctx.result.provider_used,
                            ctx.result.model_used,
                            input_tokens=ctx.result.input_tokens,
                            output_tokens=ctx.result.output_tokens,
                        )
                        saved_latency_ms = float(cached.get("provider_latency_ms", 0.0))
                        record_cache_savings(
                            cache_type="exact",
                            input_tokens=ctx.result.input_tokens,
                            output_tokens=ctx.result.output_tokens,
                            cost_usd=saved_cost_usd,
                            saved_latency_ms=saved_latency_ms,
                        )
                        log.info(
                            "response_cache_hit_served",
                            request_id=str(ctx.request_id),
                            provider=ctx.result.provider_used,
                            model=ctx.result.model_used,
                            saved_input_tokens=ctx.result.input_tokens,
                            saved_output_tokens=ctx.result.output_tokens,
                            estimated_cost_saved_usd=saved_cost_usd,
                            provider_latency_saved_ms=saved_latency_ms,
                        )
                    except (TypeError, ValueError) as exc:
                        log.warning("response_cache_entry_invalid", key=cache_key, error=str(exc))
                        ctx.result = None
                        ctx.exact_cache_hit = False

            # Cached requests have no provider charge, so enforce the monthly
            # spend cap only when an upstream execution is still required.
            if ctx.result is None and ctx.tenant_context:
                from coalai.accounting.service import check_budget_limit

                ctx.budget_headroom_usd = await check_budget_limit(
                    ctx.tenant_context.tenant_id,
                    session,
                    candidate_routes=[(target.provider_id, target.model) for target in targets],
                )

            return await _handle_buffered(
                ctx=ctx,
                model=model,
                targets=targets,
                provider=provider,
                retry_policy=retry_policy,
                router=fallback_router,
                session=session,
                cache_key=cache_key,
            )
        else:
            if ctx.tenant_context:
                from coalai.accounting.service import check_budget_limit

                ctx.budget_headroom_usd = await check_budget_limit(
                    ctx.tenant_context.tenant_id,
                    session,
                    candidate_routes=[(target.provider_id, target.model) for target in targets],
                )
            streaming_response = await _handle_streaming(
                ctx=ctx,
                model=model,
                targets=targets,
                provider=provider,
                router=fallback_router,
                session=session,
            )
            stream_lifecycle_deferred = True
            return streaming_response

    except COALAIError as exc:
        if ctx:
            ctx.http_status = exc.http_status
            ctx._last_error_type = str(exc.error_type)
        log.warning(
            "request_failed",
            error_type=str(exc.error_type),
            http_status=exc.http_status,
            request_id=str(ctx.request_id) if ctx else None,
        )
        return _error_response(exc, str(ctx.request_id) if ctx else None)

    except Exception as exc:
        if ctx:
            ctx.http_status = 500
            ctx._last_error_type = "internal_error"
        log.exception(
            "unexpected_error",
            request_id=str(ctx.request_id) if ctx else None,
            error=str(exc),
        )
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error=ErrorDetail(
                    error_type="internal_error",
                    message="An unexpected error occurred.",
                    request_id=str(ctx.request_id) if ctx else None,
                )
            ).model_dump(),
        )
    finally:
        if not stream_lifecycle_deferred:
            if ctx:
                _finalize_request(ctx)
            else:
                active_requests.dec()
                clear_request_context()
        else:
            # Streaming runs after this handler returns; the body generator
            # rebinds the request context when it starts.
            clear_request_context()


async def _handle_buffered(
    ctx: PipelineContext,
    model: str,
    targets: list[RouteTarget],
    provider: OllamaProvider,
    retry_policy: RetryPolicy,
    router: FallbackRouter | None,
    session: AsyncSession,
    cache_key: str | None = None,
) -> JSONResponse:
    """
    Non-streaming completion.
    Accounting write (CONFIRMED) happens BEFORE HTTP 200 is returned — v0.3 Option A.
    """
    # Stage 5: Execute with circuit breaker & fallback router
    if ctx.result is None:
        await pipeline.execute_completion(
            ctx,
            model=model,
            provider=provider,
            policy=retry_policy,
            targets=targets,
            router=router,
        )
    assert ctx.result is not None

    # Stage 6: Account — must succeed before responding
    await pipeline.run_accounting_confirmed(ctx, session)
    await session.commit()

    if cache_key is not None and not ctx.exact_cache_hit:
        await set_cached_response(
            cache_key,
            serialize_result(
                ctx.result,
                fallback_triggered=bool(
                    targets
                    and (
                        ctx.result.provider_used != targets[0].provider_id
                        or ctx.result.model_used != targets[0].model
                    )
                ),
            ),
        )

    ctx.http_status = 200

    fallback_triggered = bool(
        targets
        and (
            ctx.result.provider_used != targets[0].provider_id
            or ctx.result.model_used != targets[0].model
        )
    )

    # Snapshot elapsed time before serializing this response. The request finalizer
    # runs after the handler returns, which is too late for response metadata.
    ctx.responded_at = utcnow()
    response = ChatCompletionResponse(
        id=f"chatcmpl-{ctx.request_id}",
        model=ctx.result.model_used,
        choices=[
            ChatCompletionChoice(
                message=ChatCompletionResponseMessage(
                    content=ctx.result.content,
                    tool_calls=ctx.result.tool_calls,
                ),
                finish_reason=ctx.result.finish_reason.value,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=ctx.result.input_tokens,
            completion_tokens=ctx.result.output_tokens,
            total_tokens=ctx.result.total_tokens,
        ),
        coalai=COALAIResponseExtension(
            request_id=str(ctx.request_id),
            trace_id=ctx.trace_id,
            provider_used=ctx.result.provider_used,
            model_used=ctx.result.model_used,
            fallback_triggered=fallback_triggered,
            attempt_number=ctx.result.attempt_number,
            cache_hit=ctx.exact_cache_hit,
            cache_type="exact" if ctx.exact_cache_hit else None,
            estimated_cost_usd=ctx.estimated_cost_usd,
            gateway_latency_ms=round(ctx.total_latency_ms - ctx.provider_latency_ms, 1),
            provider_latency_ms=round(ctx.provider_latency_ms, 1),
            total_latency_ms=round(ctx.total_latency_ms, 1),
            ttft_ms=ctx.result.ttft_ms,
            routing_reason=ctx.routing_reason or ("fallback_target" if fallback_triggered else "primary_target"),
            context_compacted_messages=ctx.context_compacted_messages,
            context_tokens_saved=ctx.context_tokens_saved,
            context_summary_used=ctx.context_summary_used,
            context_skipped_targets=ctx.context_skipped_targets,
        ),
    )
    response_body = response.model_dump()
    await pipeline.finalize_idempotency(ctx, response_body=response_body)
    cache_header = (
        {"X-COALAI-Cache": "hit" if ctx.exact_cache_hit else "miss"}
        if cache_key is not None
        else None
    )
    return JSONResponse(content=response_body, status_code=200, headers=cache_header)


async def _handle_streaming(
    ctx: PipelineContext,
    model: str,
    targets: list[RouteTarget],
    provider: OllamaProvider,
    router: FallbackRouter | None,
    session: AsyncSession,
) -> StreamingResponse:
    """
    Streaming completion via SSE.

    v0.3 Option A — two-phase accounting:
      Phase 1: INSERT PENDING before first chunk (raises 503 if it fails).
      Phase 2: UPDATE to CONFIRMED after stream ends (reconciliation handles failures).
    """
    # Rough input-token estimate for the PENDING write (char count ÷ 4).
    estimated_input_tokens = sum(len(m.content) for m in ctx.messages) // 4

    # Open the selected route before writing the pending row so fallback
    # metadata is known and an unavailable provider cannot leave a ghost row.
    stream_iter = await pipeline.execute_stream(
        ctx,
        model=model,
        provider=provider,
        targets=targets,
        router=router,
    )
    try:
        # The provider is selected, but no chunk has been sent to the client.
        event_id = await pipeline.run_accounting_pending(ctx, estimated_input_tokens, session)
        await session.commit()
    except BaseException:
        close = getattr(stream_iter, "aclose", None)
        if close is not None:
            try:
                await close()
            except Exception as exc:  # noqa: BLE001 - preserve the accounting failure/cancellation
                log.warning("provider_stream_close_failed", request_id=str(ctx.request_id), error=str(exc))
        ctx.first_token_at = None  # The prefetched chunk was never delivered to the client.
        await release_budget(ctx)
        raise

    selected_model = ctx.selected_model or model
    ctx.http_status = 200

    async def _sse_generator() -> AsyncGenerator[str, None]:
        actual_input_tokens = 0
        actual_output_tokens = 0
        outcome = "success"
        if ctx.tenant_context is not None:
            bind_request_context(
                request_id=str(ctx.request_id),
                trace_id=ctx.trace_id,
                tenant_id=str(ctx.tenant_context.tenant_id),
            )

        try:
            async for chunk in stream_iter:
                if chunk.content or chunk.tool_calls:
                    if ctx.first_token_at is None:
                        ctx.first_token_at = utcnow()
                    sse_chunk = ChatCompletionChunk(
                        id=f"chatcmpl-{ctx.request_id}",
                        model=selected_model,
                        choices=[
                            StreamingChoice(
                                delta=StreamingDelta(
                                    content=chunk.content if chunk.content else None,
                                    tool_calls=chunk.tool_calls,
                                ),
                                finish_reason=(
                                    chunk.finish_reason.value if chunk.finish_reason else None
                                ),
                            )
                        ],
                    )
                    yield f"data: {sse_chunk.model_dump_json()}\n\n"

                if chunk.input_tokens is not None:
                    actual_input_tokens = chunk.input_tokens
                    ctx.stream_input_tokens = chunk.input_tokens
                if chunk.output_tokens is not None:
                    actual_output_tokens = chunk.output_tokens
                    ctx.stream_output_tokens = chunk.output_tokens

            ctx.provider_completed_at = utcnow()
            if ctx.include_stream_usage:
                usage_chunk = ChatCompletionUsageChunk(
                    id=f"chatcmpl-{ctx.request_id}",
                    model=selected_model,
                    usage=UsageInfo(
                        prompt_tokens=actual_input_tokens or estimated_input_tokens,
                        completion_tokens=actual_output_tokens,
                        total_tokens=(actual_input_tokens or estimated_input_tokens) + actual_output_tokens,
                    ),
                )
                yield f"data: {usage_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
        except asyncio.CancelledError:
            outcome = "cancelled"
            ctx.provider_completed_at = utcnow()
            raise
        except Exception as exc:  # noqa: BLE001 - provider errors are normalized at this boundary
            outcome = "stream_error"
            ctx.provider_completed_at = utcnow()
            log.error("stream_response_failed", request_id=str(ctx.request_id), error=str(exc))
            raise
        finally:
            close = getattr(stream_iter, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception as exc:  # noqa: BLE001 - cleanup must not mask stream outcome
                    log.warning("provider_stream_close_failed", request_id=str(ctx.request_id), error=str(exc))
            ctx.stream_input_tokens = actual_input_tokens or estimated_input_tokens
            ctx.stream_output_tokens = actual_output_tokens
            try:
                # Phase 2 uses a fresh session because the request session may be closed.
                async with get_session() as confirm_session:
                    await confirm_pending(
                        event_id,
                        actual_input_tokens=actual_input_tokens or estimated_input_tokens,
                        actual_output_tokens=actual_output_tokens,
                        status=outcome,
                        provider=ctx.selected_provider or "ollama",
                        model=selected_model,
                        session=confirm_session,
                        request_id=str(ctx.request_id),
                    )
                await pipeline.finalize_idempotency(ctx)
            except Exception as exc:
                record_accounting_failure(phase="confirm")
                log.error(
                    "accounting_confirmation_session_failed",
                    event_id=str(event_id),
                    request_id=str(ctx.request_id),
                    error=str(exc),
                )
            finally:
                # After the ledger row is confirmed, so spend is never uncounted in between.
                await release_budget(ctx)
                _finalize_request(ctx, status=outcome)

    stream_headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-COALAI-Request-ID": str(ctx.request_id),
    }
    # The stream body is plain OpenAI chunks, so context-guard details travel as headers.
    if ctx.context_compacted_messages:
        stream_headers["X-COALAI-Context-Compacted"] = str(ctx.context_compacted_messages)
        stream_headers["X-COALAI-Context-Tokens-Saved"] = str(ctx.context_tokens_saved)
        stream_headers["X-COALAI-Context-Summary"] = "1" if ctx.context_summary_used else "0"
    if ctx.context_skipped_targets:
        stream_headers["X-COALAI-Context-Skipped"] = ",".join(ctx.context_skipped_targets)

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers=stream_headers,
    )
