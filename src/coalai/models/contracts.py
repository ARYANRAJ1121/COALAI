"""
Core domain contracts.

These types define the data that flows between pipeline stages.
They are the single source of truth for what a "request" and a "result" mean
inside COALAI — independent of HTTP, database, or provider representations.

Design rules:
  - Types used as pipeline inputs/outputs are frozen (immutable).
  - ExecutionTrace is mutable — it is a running record assembled across stages.
  - No FastAPI, SQLAlchemy, or httpx types appear here.
  - No provider-specific types appear here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

if TYPE_CHECKING:
    from coalai.models.errors import COALAIErrorType


# ── Enumerations ──────────────────────────────────────────────────────────────


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALL = "tool_call"
    TOOL_CALLS = "tool_calls"
    ERROR = "error"
    CANCELLED = "cancelled"


# ── Primitive message types ───────────────────────────────────────────────────


@dataclass(frozen=True)
class Message:
    """A single turn in a conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


# ── Tenant context (populated by Auth module after key verification) ───────────


@dataclass(frozen=True)
class TenantQuotas:
    """
    Rate and budget limits for a tenant.

    Requests per minute and per day are enforced in Redis. Monthly budget
    limits live in the Budget table and are enforced by check_budget_limit.
    """

    requests_per_minute: int
    requests_per_day: int
    # Phase 7+: monetary enforcement. Present in schema but ignored until then.
    monthly_budget_usd: float | None = None


@dataclass(frozen=True)
class TenantContext:
    """
    Verified identity and limits for the tenant making this request.
    Only populated AFTER the auth module successfully verifies the API key.
    NEVER derived from untrusted request data.
    """

    tenant_id: UUID
    api_key_id: UUID
    quotas: TenantQuotas
    # Allowlist of model IDs this tenant may request.
    # Empty list = all models permitted.
    enabled_models: list[str]
    # Company-chosen order of "provider:model" routes for default requests.
    # Empty list = use the gateway's global fallback chain.
    route_order: list[str] = field(default_factory=list)


# ── Provider-layer types ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class NormalizedRequest:
    """
    Provider-agnostic request. Created by the pipeline from the client request
    and passed into LLMProvider adapters. Contains no HTTP or database types.
    """

    messages: list[Message]
    model: str  # Provider-specific model name, already resolved
    stream: bool
    request_id: UUID
    max_tokens: int | None = None
    temperature: float | None = None
    stop: list[str] | None = None
    seed: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    traceparent: str | None = None


@dataclass(frozen=True)
class NormalizedChunk:
    """A single chunk from a streaming provider response."""

    content: str
    finish_reason: FinishReason | None
    # Populated only in the final chunk (provider-dependent).
    input_tokens: int | None = None
    output_tokens: int | None = None
    tool_calls: list[dict[str, Any]] | None = None


# ── Execution result (output of the Reliability Engine) ───────────────────────


@dataclass(frozen=True)
class ExecutionResult:
    """
    Normalized output of one provider call attempt (success or failure).
    Produced by the Reliability Engine after all retry/fallback logic is applied.

    One ExecutionResult is created per attempt. The final result (the one
    returned to the client) is stored in ExecutionTrace.result; all attempts
    (including failed retries) are stored in ExecutionTrace.all_attempts.
    """

    success: bool
    content: str | None  # None when success=False
    finish_reason: FinishReason

    # Token accounting — source of truth for cost calculation.
    # Kept separate because providers may charge different rates for each.
    input_tokens: int
    output_tokens: int

    # Provider identity — which provider/model actually handled this attempt.
    provider_used: str
    model_used: str
    # Provider's own request ID, for support correlation. May be None if the
    # provider does not return one (e.g., connection timeout before response).
    provider_request_id: str | None

    # Timing
    execution_started_at: datetime
    execution_completed_at: datetime
    first_token_at: datetime | None = None  # Streaming only; used to compute TTFT

    # Reliability metadata
    attempt_number: int = 1  # 1 = first attempt, 2 = first retry, etc.

    # Error info (populated when success=False)
    error_type: COALAIErrorType | None = None
    error_message: str | None = None
    retryable: bool = False

    # Raw provider response, kept for debugging. Never forwarded to clients.
    raw_provider_response: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def provider_latency_ms(self) -> float:
        delta = self.execution_completed_at - self.execution_started_at
        return delta.total_seconds() * 1000.0

    @property
    def ttft_ms(self) -> float | None:
        """Time-to-first-token in milliseconds. None for non-streaming calls."""
        if self.first_token_at is None:
            return None
        delta = self.first_token_at - self.execution_started_at
        return delta.total_seconds() * 1000.0


# ── Pipeline context (mutable, assembled across pipeline stages) ───────────────


@dataclass
class PipelineContext:
    """
    Mutable context that accumulates state as a request flows through the
    COALAI pipeline. One instance is created per request.

    Stages read from this context and write their outputs back into it.
    The context is never passed across network/process boundaries — it is
    entirely in-process state for one request's lifetime.
    """

    # ── Identity (set at gateway entry, before any pipeline stage) ────────────
    request_id: UUID
    trace_id: str
    received_at: datetime

    # ── Raw request data (from client, before auth) ───────────────────────────
    messages: list[Message]
    model_hint: str | None  # What the client asked for; a hint, not a mandate
    stream: bool
    max_tokens: int | None = None
    temperature: float | None = None
    stop: list[str] | None = None
    seed: int | None = None
    idempotency_key: str | None = None
    idempotency_fingerprint: str | None = None
    idempotency_replay_response: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    routing_reason: str | None = None
    # Context-window guard: targets skipped for size, and turns dropped to fit.
    context_skipped_targets: list[str] = field(default_factory=list)
    context_compacted_messages: int = 0
    context_tokens_saved: int = 0
    context_summary_used: bool = False

    # ── Set by budget check (None = tenant has no monthly budget) ──────────────
    # Remaining USD the tenant can still spend this month. The fallback router
    # skips any target whose worst-case cost would exceed this headroom.
    budget_headroom_usd: float | None = None

    # ── Set by Auth module (post-verification only) ───────────────────────────
    tenant_context: TenantContext | None = None

    # ── Set by provider execution ─────────────────────────────────────────────
    result: ExecutionResult | None = None
    all_attempts: list[ExecutionResult] = field(default_factory=list)
    selected_provider: str | None = None
    selected_model: str | None = None
    provider_started_at: datetime | None = None
    provider_completed_at: datetime | None = None
    first_token_at: datetime | None = None
    stream_input_tokens: int = 0
    stream_output_tokens: int = 0
    trace_flags: str = "01"

    # ── Set by cache module ──────────────────────────────────────────────────
    exact_cache_hit: bool = False
    # Client asked for token usage in the final stream chunk (stream_options.include_usage).
    include_stream_usage: bool = False
    # Client sent X-COALAI-Cache: any, so sampled (temperature > 0) answers may be cached.
    cache_opt_in: bool = False

    # ── Set by accounting module ──────────────────────────────────────────────
    # v0.3 Option A: accounting_status is None only if the request returned 503
    # before any accounting write was attempted.
    accounting_event_id: UUID | None = None
    accounting_status: Literal["CONFIRMED", "PENDING"] | None = None

    # ── Outcome (set by gateway after pipeline completes) ─────────────────────
    http_status: int = 0
    responded_at: datetime | None = None

    @property
    def tenant_id(self) -> UUID | None:
        """
        Convenience accessor. Returns None before auth completes.
        Use this in log entries ONLY after auth has populated tenant_context.
        """
        return self.tenant_context.tenant_id if self.tenant_context else None

    @property
    def total_latency_ms(self) -> float:
        if self.responded_at is None:
            return 0.0
        return (self.responded_at - self.received_at).total_seconds() * 1000.0

    @property
    def provider_latency_ms(self) -> float:
        if self.result:
            return self.result.provider_latency_ms
        if self.provider_started_at and self.provider_completed_at:
            return (self.provider_completed_at - self.provider_started_at).total_seconds() * 1000.0
        return 0.0

    @property
    def input_tokens(self) -> int:
        return self.result.input_tokens if self.result else self.stream_input_tokens

    @property
    def output_tokens(self) -> int:
        return self.result.output_tokens if self.result else self.stream_output_tokens

    @property
    def estimated_cost_usd(self) -> float | None:
        """Estimate provider cost; None means cloud pricing is not configured."""
        if self.result is None or self.exact_cache_hit:
            return 0.0
        from coalai.accounting.cost import calculate_cost

        return calculate_cost(
            self.result.provider_used,
            self.result.model_used,
            input_tokens=self.result.input_tokens,
            output_tokens=self.result.output_tokens,
        )

    @property
    def outgoing_traceparent(self) -> str:
        """Create a W3C traceparent with this request's trace ID and a fresh span ID."""
        return f"00-{self.trace_id}-{uuid4().hex[:16]}-{self.trace_flags}"


def utcnow() -> datetime:
    """Return current UTC time with timezone info. Use instead of datetime.utcnow()."""
    return datetime.now(tz=timezone.utc)
