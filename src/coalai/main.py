"""
COALAI FastAPI application entry point.

Responsibilities:
  - Application factory
  - Startup/shutdown lifespan (DB, Redis, provider initialization)
  - Exception handler registration
  - Router registration

All long-lived resources (DB engine, Redis client, Ollama provider) are
initialized in the lifespan context and stored in app.state so they are
accessible from route handlers.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from coalai.cache.redis_client import close_redis, init_redis
from coalai.config import settings
from coalai.console.routes import router as console_router
from coalai.db.session import close_db, init_db
from coalai.gateway.anthropic_compat import router as anthropic_router
from coalai.gateway.body_limit import RequestBodyLimitMiddleware
from coalai.gateway.router import router
from coalai.gateway.schemas import ErrorDetail, ErrorResponse
from coalai.models.errors import COALAIError
from coalai.observability.logging import configure_logging, get_logger
from coalai.providers.anthropic import AnthropicProvider
from coalai.providers.groq import GroqProvider
from coalai.providers.ollama import OllamaProvider
from coalai.providers.openrouter import OpenRouterProvider
from coalai.providers.registry import ProviderRegistry, RouteTarget
from coalai.reliability.circuit_breaker import CircuitBreaker
from coalai.reliability.retry import RetryPolicy
from coalai.accounting.recovery import run_reconciliation_loop
from coalai.accounting.retention import run_retention_loop
from coalai.reliability.routing import FallbackRouter

log = get_logger(__name__)


class DrainMiddleware:
    """Count HTTP requests through their final body chunk and reject during shutdown."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        application = scope.get("app")
        if application is None:
            await self.app(scope, receive, send)
            return
        state = application.state
        condition: asyncio.Condition | None = getattr(state, "request_condition", None)
        if condition is None:
            await self.app(scope, receive, send)
            return

        async with condition:
            if getattr(state, "shutting_down", False):
                await send({
                    "type": "http.response.start",
                    "status": 503,
                    "headers": [(b"content-type", b"application/json")],
                })
                await send({
                    "type": "http.response.body",
                    "body": b'{"error":{"error_type":"server_shutting_down","message":"The server is shutting down."}}',
                })
                return
            state.in_flight_http_requests += 1

        completed = False

        async def tracked_send(message):
            nonlocal completed
            await send(message)
            if (
                not completed
                and message["type"] == "http.response.body"
                and not message.get("more_body", False)
            ):
                completed = True
                async with condition:
                    state.in_flight_http_requests -= 1
                    condition.notify_all()

        try:
            await self.app(scope, receive, tracked_send)
        finally:
            if not completed:
                async with condition:
                    state.in_flight_http_requests -= 1
                    condition.notify_all()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifespan manager.
    All initialization happens here so it runs before any request is handled.
    Teardown happens on shutdown.
    """
    configure_logging(debug=settings.debug)
    log.info("coalai_starting", version=settings.app_version, debug=settings.debug)
    app.state.request_condition = asyncio.Condition()
    app.state.in_flight_http_requests = 0
    app.state.shutting_down = False

    # Initialize infrastructure
    init_db()
    init_redis()

    # Create provider singleton, circuit breaker, registry, and router
    provider_registry = ProviderRegistry()
    circuit_breaker = CircuitBreaker()
    retry_policy = RetryPolicy.from_settings()

    # ── Tier 1: Ollama (local, always enabled) ────────────────────────────────
    ollama = OllamaProvider(
        base_url=settings.ollama_base_url,
        default_model=settings.ollama_default_model,
    )
    provider_registry.register_provider(ollama)

    # ── Tier 2: Groq (cloud, free tier, opt-in) ──────────────────────────────
    groq: GroqProvider | None = None
    if settings.groq_enabled and settings.groq_api_key:
        groq = GroqProvider(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
            default_model=settings.groq_default_model,
        )
        provider_registry.register_provider(groq)
        log.info("groq_provider_registered", default_model=settings.groq_default_model)

    # ── Tier 3: OpenRouter (cloud, free models, opt-in) ──────────────────────
    openrouter: OpenRouterProvider | None = None
    if settings.openrouter_enabled and settings.openrouter_api_key:
        openrouter = OpenRouterProvider(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            default_model=settings.openrouter_default_model,
        )
        provider_registry.register_provider(openrouter)
        log.info("openrouter_provider_registered", default_model=settings.openrouter_default_model)

    # ── Anthropic (Claude): opt-in, NOT in the global fallback chain ───────────
    # Companies pick it through their own route order (set-route-order), so it is
    # registered here but not added to the default chain.
    anthropic: AnthropicProvider | None = None
    if settings.anthropic_enabled and settings.anthropic_api_key:
        anthropic = AnthropicProvider(
            api_key=settings.anthropic_api_key,
            base_url=settings.anthropic_base_url,
            default_model=settings.anthropic_default_model,
        )
        provider_registry.register_provider(anthropic)
        provider_registry.register_route(
            settings.anthropic_default_model,
            [RouteTarget(provider_id="anthropic", model=settings.anthropic_default_model)],
        )
        log.info("anthropic_provider_registered", default_model=settings.anthropic_default_model)

    # ── Build default fallback route chains ────────────────────────────────────
    # Route "default" and common model aliases through the full failover chain.
    # Primary: Ollama (local) → Fallback: Groq → Emergency: OpenRouter
    default_targets: list[RouteTarget] = [
        RouteTarget(provider_id="ollama", model=settings.ollama_default_model),
    ]
    if groq is not None:
        default_targets.append(
            RouteTarget(provider_id="groq", model=settings.groq_default_model),
        )
    if openrouter is not None:
        default_targets.append(
            RouteTarget(provider_id="openrouter", model=settings.openrouter_default_model),
        )
    provider_registry.register_route("default", default_targets)
    # The default Ollama model is commonly sent explicitly by OpenAI clients.
    # Route that model through the same fallback chain as the "default" alias.
    provider_registry.register_route(settings.ollama_default_model, default_targets)

    fallback_router = FallbackRouter(
        registry=provider_registry,
        circuit_breaker=circuit_breaker,
        retry_policy=retry_policy,
    )

    app.state.provider_registry = provider_registry
    app.state.circuit_breaker = circuit_breaker
    app.state.retry_policy = retry_policy
    app.state.ollama_provider = ollama
    app.state.fallback_router = fallback_router

    active_providers = ["ollama"]
    if groq is not None:
        active_providers.append("groq")
    if openrouter is not None:
        active_providers.append("openrouter")
    if anthropic is not None:
        active_providers.append("anthropic")

    log.info(
        "coalai_started",
        ollama_base_url=settings.ollama_base_url,
        default_model=settings.ollama_default_model,
        active_providers=active_providers,
        fallback_chain_length=len(default_targets),
    )

    # Background sweep that promotes PENDING rows left by crashed streams.
    reconcile_stop = asyncio.Event()
    reconcile_task: asyncio.Task[None] | None = None
    if settings.accounting_reconcile_interval_seconds > 0:
        reconcile_task = asyncio.create_task(
            run_reconciliation_loop(settings.accounting_reconcile_interval_seconds, reconcile_stop)
        )

    # Fold old ledger rows into monthly totals so the table stops growing forever.
    retention_stop = asyncio.Event()
    retention_task: asyncio.Task[None] | None = None
    if settings.ledger_retention_days > 0:
        retention_task = asyncio.create_task(
            run_retention_loop(settings.ledger_retention_interval_seconds, retention_stop)
        )

    try:
        yield  # Application is running
    finally:
        # Stop admitting new requests and wait for buffered responses and SSE
        # streams to finish before closing provider, database, and Redis pools.
        log.info("coalai_shutting_down")
        reconcile_stop.set()
        if reconcile_task is not None:
            await reconcile_task
        retention_stop.set()
        if retention_task is not None:
            await retention_task
        app.state.shutting_down = True
        condition: asyncio.Condition = app.state.request_condition
        try:
            async with condition:
                await asyncio.wait_for(
                    condition.wait_for(lambda: app.state.in_flight_http_requests == 0),
                    timeout=settings.shutdown_drain_timeout_seconds,
                )
        except TimeoutError:
            log.warning(
                "shutdown_drain_timed_out",
                in_flight_requests=app.state.in_flight_http_requests,
                timeout_seconds=settings.shutdown_drain_timeout_seconds,
            )
        finally:
            closers = [ollama.close]
            if groq is not None:
                closers.append(groq.close)
            if openrouter is not None:
                closers.append(openrouter.close)
            if anthropic is not None:
                closers.append(anthropic.close)
            closers.extend([close_db, close_redis])
            for close_resource in closers:
                try:
                    await close_resource()
                except Exception:
                    log.exception("shutdown_resource_close_failed", resource=close_resource.__name__)
            log.info("coalai_stopped")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="COALAI",
        description="Cost-Optimized AI Infrastructure — Production-grade AI execution infrastructure for reliable, cost-aware LLM and agent workloads.",
        version=settings.app_version,
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        # The schema lists every route and field, so it is served only in debug mode.
        openapi_url="/openapi.json" if settings.debug else None,
        lifespan=lifespan,
    )

    # Wrap CORS outside the drain middleware so shutdown rejections retain CORS headers.
    app.add_middleware(DrainMiddleware)
    # Inside CORS, so a 413 still carries the CORS headers a browser client needs.
    app.add_middleware(RequestBodyLimitMiddleware)

    # CORS middleware
    origins = [o.strip() for o in settings.cors_allowed_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-COALAI-Request-ID"],
    )

    # Register routes
    app.include_router(router)
    app.include_router(anthropic_router)
    app.include_router(console_router)

    # Global exception handlers
    @app.exception_handler(COALAIError)
    async def coalai_error_handler(request: Request, exc: COALAIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.http_status,
            content=ErrorResponse(
                error=ErrorDetail(
                    error_type=exc.error_type,
                    message=exc.message,
                )
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_exception", error=str(exc))
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error=ErrorDetail(
                    error_type="internal_error",
                    message="An unexpected error occurred.",
                )
            ).model_dump(),
        )

    return app


# ASGI application instance used by uvicorn
app = create_app()
