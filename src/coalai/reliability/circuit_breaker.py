"""
Circuit breaker for upstream providers and models.

States:
  - CLOSED: Normal operation. Requests flow freely.
  - OPEN: Tripped due to consecutive failures. Requests fail fast (or route to fallback).
  - HALF_OPEN: Recovery probe. Limited test requests (canaries) are sent to check if upstream recovered.

Design Rules:
  - Event-loop atomic: Critical sections are purely synchronous and free of await points,
    preventing race conditions on the single-threaded asyncio event loop without locking overhead.
  - Generation Tickets: Every state transition increments `generation`. Reports (success/failure/release)
    require a valid ticket; stale results from previous states are safely ignored.
  - Leased Canary Deadlines: Canary slots have an expiry deadline. If a request hangs, is cancelled,
    or drops without reporting, the slot automatically expires, eliminating permanent wedging.
  - Context Manager Guard: `async with breaker.guard(key) as permitted:` encapsulates admission,
    reporting, and cancellation release in a single bulletproof block.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import AsyncIterator

from coalai.config import settings
from coalai.models.errors import COALAIError
from coalai.observability.logging import get_logger

log = get_logger(__name__)


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5
    recovery_time_seconds: float = 30.0
    half_open_success_threshold: int = 2
    half_open_max_trials: int = 2
    canary_timeout_seconds: float = 10.0

    @classmethod
    def from_settings(cls) -> CircuitBreakerConfig:
        return cls(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_time_seconds=settings.circuit_breaker_recovery_time_seconds,
            half_open_success_threshold=settings.circuit_breaker_half_open_success_threshold,
            half_open_max_trials=settings.circuit_breaker_half_open_max_trials,
            canary_timeout_seconds=settings.circuit_breaker_canary_timeout_seconds,
        )


@dataclass
class _CircuitEntry:
    state: CircuitState = CircuitState.CLOSED
    generation: int = 0
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    opened_at: float | None = None
    trial_deadlines: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class DistributedTicket:
    """Opaque ticket for an admission made against shared Redis state."""

    generation: int
    lease_id: str | None = None
    remote: bool = True


_ACQUIRE_SCRIPT = """
local state = redis.call('HGET', KEYS[1], 'state')
if not state then
  state = 'closed'
  redis.call('HSET', KEYS[1], 'state', state, 'generation', 0, 'failures', 0, 'successes', 0)
end
local generation = tonumber(redis.call('HGET', KEYS[1], 'generation') or '0')
local now = tonumber(ARGV[1])
local recovery = tonumber(ARGV[2])
local max_trials = tonumber(ARGV[3])
local lease_seconds = tonumber(ARGV[4])
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now)
if state == 'open' then
  local opened_at = tonumber(redis.call('HGET', KEYS[1], 'opened_at') or now)
  if now - opened_at < recovery then return {0, generation, state, ''} end
  state = 'half_open'
  generation = generation + 1
  redis.call('HSET', KEYS[1], 'state', state, 'generation', generation, 'successes', 0)
  redis.call('HDEL', KEYS[1], 'opened_at')
end
if state == 'closed' then
  redis.call('PEXPIRE', KEYS[1], 604800000)
  return {1, generation, state, ''}
end
if redis.call('ZCARD', KEYS[2]) >= max_trials then
  return {0, generation, 'half_open', ''}
end
local lease = ARGV[5]
redis.call('ZADD', KEYS[2], now + lease_seconds, lease)
redis.call('PEXPIRE', KEYS[1], 604800000)
redis.call('PEXPIRE', KEYS[2], math.max(1000, lease_seconds * 2000))
return {1, generation, 'half_open', lease}
"""

_REPORT_SCRIPT = """
local state = redis.call('HGET', KEYS[1], 'state')
if not state then return 0 end
local generation = tonumber(redis.call('HGET', KEYS[1], 'generation') or '-1')
if generation ~= tonumber(ARGV[2]) then return 0 end
local lease = ARGV[3]
local action = ARGV[1]
if state == 'half_open' and lease ~= '' and not redis.call('ZSCORE', KEYS[2], lease) then
  return 0
end
if lease ~= '' then redis.call('ZREM', KEYS[2], lease) end
if action == 'release' then return 1 end
if action == 'success' then
  if state == 'closed' then
    redis.call('HSET', KEYS[1], 'failures', 0)
  elseif state == 'half_open' then
    local successes = redis.call('HINCRBY', KEYS[1], 'successes', 1)
    if successes >= tonumber(ARGV[6]) then
      redis.call('HSET', KEYS[1], 'state', 'closed', 'generation', generation + 1, 'failures', 0, 'successes', 0)
      redis.call('DEL', KEYS[2])
    end
  end
elseif action == 'failure' then
  if state == 'half_open' then
    redis.call('HSET', KEYS[1], 'state', 'open', 'generation', generation + 1, 'opened_at', ARGV[4])
    redis.call('DEL', KEYS[2])
  elseif state == 'closed' then
    local failures = redis.call('HINCRBY', KEYS[1], 'failures', 1)
    if failures >= tonumber(ARGV[5]) then
      redis.call('HSET', KEYS[1], 'state', 'open', 'generation', generation + 1, 'opened_at', ARGV[4])
      redis.call('DEL', KEYS[2])
    end
  end
end
redis.call('PEXPIRE', KEYS[1], 604800000)
return 1
"""


class CircuitBreaker:
    """Asyncio-optimized circuit breaker with generation tickets and leased canary probes."""

    def __init__(self, config: CircuitBreakerConfig | None = None) -> None:
        self.config = config or CircuitBreakerConfig.from_settings()
        self._entries: dict[str, _CircuitEntry] = {}

    def _get_entry(self, key: str) -> _CircuitEntry:
        if key not in self._entries:
            self._entries[key] = _CircuitEntry()
        return self._entries[key]

    def get_state(self, key: str) -> CircuitState:
        """
        Pure read-only query of circuit state without mutating entries.
        Reports HALF_OPEN if OPEN and recovery time has elapsed.
        """
        if key not in self._entries:
            return CircuitState.CLOSED

        entry = self._entries[key]
        if entry.state == CircuitState.OPEN and entry.opened_at is not None:
            if (time.monotonic() - entry.opened_at) >= self.config.recovery_time_seconds:
                return CircuitState.HALF_OPEN
        return entry.state

    def can_execute(self, key: str) -> int | None:
        """
        Check if execution is admitted.
        Returns generation ticket (int) if admitted, or None if rejected.
        """
        entry = self._get_entry(key)
        now = time.monotonic()

        if entry.state == CircuitState.CLOSED:
            return entry.generation

        if entry.state == CircuitState.OPEN:
            if entry.opened_at is not None and (now - entry.opened_at) >= self.config.recovery_time_seconds:
                # Transition to HALF_OPEN
                entry.state = CircuitState.HALF_OPEN
                entry.generation += 1
                entry.consecutive_successes = 0
                entry.trial_deadlines = [now + self.config.canary_timeout_seconds]
                log.info(
                    "circuit_state_transition",
                    key=key,
                    old_state=CircuitState.OPEN,
                    new_state=CircuitState.HALF_OPEN,
                    generation=entry.generation,
                    reason="recovery_time_elapsed",
                )
                return entry.generation
            return None

        if entry.state == CircuitState.HALF_OPEN:
            # Expire leaked/abandoned canary leases
            entry.trial_deadlines = [d for d in entry.trial_deadlines if d > now]
            if len(entry.trial_deadlines) < self.config.half_open_max_trials:
                entry.trial_deadlines.append(now + self.config.canary_timeout_seconds)
                return entry.generation
            return None

        return None

    def record_success(self, key: str, ticket: int) -> None:
        """Record success for a specific generation ticket."""
        if key not in self._entries:
            return

        entry = self._entries[key]
        if ticket != entry.generation:
            # Stale response from a previous state generation — ignore
            return

        if entry.state == CircuitState.HALF_OPEN:
            if entry.trial_deadlines:
                entry.trial_deadlines.pop(0)
            entry.consecutive_successes += 1
            if entry.consecutive_successes >= self.config.half_open_success_threshold:
                entry.state = CircuitState.CLOSED
                entry.generation += 1
                entry.consecutive_failures = 0
                entry.consecutive_successes = 0
                entry.opened_at = None
                entry.trial_deadlines.clear()
                log.info(
                    "circuit_state_transition",
                    key=key,
                    old_state=CircuitState.HALF_OPEN,
                    new_state=CircuitState.CLOSED,
                    generation=entry.generation,
                    reason="canary_success_threshold_reached",
                )
        elif entry.state == CircuitState.CLOSED:
            entry.consecutive_failures = 0

    def record_failure(self, key: str, ticket: int, exc: Exception | None = None) -> None:
        """
        Record failure for a specific generation ticket.
        Client errors (non-retryable COALAIError) free the slot without tripping the breaker.
        """
        if isinstance(exc, COALAIError) and not exc.retryable:
            self.release(key, ticket)
            return

        if key not in self._entries:
            return

        entry = self._entries[key]
        if ticket != entry.generation:
            # Stale failure from a previous state generation — ignore
            return

        now = time.monotonic()

        if entry.state == CircuitState.HALF_OPEN:
            entry.state = CircuitState.OPEN
            entry.generation += 1
            entry.opened_at = now
            entry.trial_deadlines.clear()
            log.warning(
                "circuit_state_transition",
                key=key,
                old_state=CircuitState.HALF_OPEN,
                new_state=CircuitState.OPEN,
                generation=entry.generation,
                reason="canary_trial_failed",
            )
        elif entry.state == CircuitState.CLOSED:
            entry.consecutive_failures += 1
            if entry.consecutive_failures >= self.config.failure_threshold:
                entry.state = CircuitState.OPEN
                entry.generation += 1
                entry.opened_at = now
                entry.trial_deadlines.clear()
                log.warning(
                    "circuit_state_transition",
                    key=key,
                    old_state=CircuitState.CLOSED,
                    new_state=CircuitState.OPEN,
                    generation=entry.generation,
                    consecutive_failures=entry.consecutive_failures,
                    threshold=self.config.failure_threshold,
                )

    def release(self, key: str, ticket: int) -> None:
        """Release a canary slot without counting success or failure (e.g. cancellation)."""
        if key not in self._entries:
            return
        entry = self._entries[key]
        if ticket != entry.generation:
            return
        if entry.state == CircuitState.HALF_OPEN:
            if entry.trial_deadlines:
                entry.trial_deadlines.pop(0)

    def trip(self, key: str) -> None:
        """Manually trip circuit breaker to OPEN."""
        entry = self._get_entry(key)
        entry.state = CircuitState.OPEN
        entry.generation += 1
        entry.opened_at = time.monotonic()
        entry.trial_deadlines.clear()

    def reset(self, key: str) -> None:
        """Reset circuit breaker to CLOSED."""
        entry = self._get_entry(key)
        entry.state = CircuitState.CLOSED
        entry.generation += 1
        entry.consecutive_failures = 0
        entry.consecutive_successes = 0
        entry.opened_at = None
        entry.trial_deadlines.clear()

    @staticmethod
    def _redis_keys(key: str) -> list[str]:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        # Shared hash tag keeps both keys in one Redis Cluster slot.
        return [f"coal:circuit:{{{digest}}}:state", f"coal:circuit:{{{digest}}}:leases"]

    async def acquire(self, key: str) -> int | DistributedTicket | None:
        """Acquire a local or shared breaker slot; Redis failure degrades locally."""
        if not settings.circuit_breaker_redis_enabled:
            return self.can_execute(key)
        from coalai.cache.redis_client import redis_eval

        lease_id = uuid.uuid4().hex
        response = await redis_eval(
            _ACQUIRE_SCRIPT,
            keys=self._redis_keys(key),
            args=[
                time.time(),
                self.config.recovery_time_seconds,
                self.config.half_open_max_trials,
                self.config.canary_timeout_seconds,
                lease_id,
            ],
            use_case="circuit_breaker",
        )
        if response is None:
            return self.can_execute(key)
        try:
            allowed, generation, state, returned_lease = response
            if not int(allowed):
                return None
            state = state.decode() if isinstance(state, bytes) else str(state)
            if state == CircuitState.HALF_OPEN:
                returned_lease = (
                    returned_lease.decode()
                    if isinstance(returned_lease, bytes)
                    else str(returned_lease)
                )
                return DistributedTicket(int(generation), returned_lease)
            return DistributedTicket(int(generation))
        except (TypeError, ValueError) as exc:
            log.warning("circuit_breaker_redis_response_invalid", key=key, error=str(exc))
            return self.can_execute(key)

    async def _report_shared(
        self,
        action: str,
        key: str,
        ticket: int | DistributedTicket,
    ) -> bool:
        if not isinstance(ticket, DistributedTicket):
            return False
        from coalai.cache.redis_client import redis_eval

        response = await redis_eval(
            _REPORT_SCRIPT,
            keys=self._redis_keys(key),
            args=[
                action,
                ticket.generation,
                ticket.lease_id or "",
                time.time(),
                self.config.failure_threshold,
                self.config.half_open_success_threshold,
            ],
            use_case="circuit_breaker",
        )
        return response is not None

    async def report_success(self, key: str, ticket: int | DistributedTicket) -> None:
        if isinstance(ticket, DistributedTicket):
            if await self._report_shared("success", key, ticket):
                return
            # Redis failed after admission; record a local best-effort outcome.
            local_ticket = self.can_execute(key)
            if local_ticket is not None:
                self.record_success(key, local_ticket)
            return
        self.record_success(key, ticket)

    async def report_failure(
        self,
        key: str,
        ticket: int | DistributedTicket,
        exc: Exception | None = None,
    ) -> None:
        if isinstance(ticket, DistributedTicket):
            if isinstance(exc, COALAIError) and not exc.retryable:
                await self.report_release(key, ticket)
                return
            if await self._report_shared("failure", key, ticket):
                return
            local_ticket = self.can_execute(key)
            if local_ticket is not None:
                self.record_failure(key, local_ticket, exc)
            return
        self.record_failure(key, ticket, exc)

    async def report_release(self, key: str, ticket: int | DistributedTicket) -> None:
        if isinstance(ticket, DistributedTicket):
            if await self._report_shared("release", key, ticket):
                return
            local_ticket = self.can_execute(key)
            if local_ticket is not None:
                self.release(key, local_ticket)
            return
        self.release(key, ticket)

    @asynccontextmanager
    async def guard_async(self, key: str) -> AsyncIterator[bool]:
        """Async breaker guard using Redis shared state when available."""
        ticket = await self.acquire(key)
        if ticket is None:
            yield False
            return
        try:
            yield True
        except asyncio.CancelledError:
            await self.report_release(key, ticket)
            raise
        except COALAIError as exc:
            if exc.retryable:
                await self.report_failure(key, ticket, exc)
            else:
                await self.report_release(key, ticket)
            raise
        except Exception:
            await self.report_release(key, ticket)
            raise
        else:
            await self.report_success(key, ticket)

    @asynccontextmanager
    async def guard(self, key: str) -> AsyncIterator[bool]:
        """
        Async context manager guarding execution against the circuit breaker.
        Yields True if admitted, False if rejected (OPEN or max trials reached).
        Handles success, failure, and cancellation release automatically.
        """
        ticket = self.can_execute(key)
        if ticket is None:
            yield False
            return

        try:
            yield True
        except asyncio.CancelledError:
            self.release(key, ticket)
            raise
        except COALAIError as exc:
            if not exc.retryable:
                self.release(key, ticket)
            else:
                self.record_failure(key, ticket, exc)
            raise
        except Exception as exc:
            self.release(key, ticket)
            raise
        else:
            self.record_success(key, ticket)
