"""
Redis client wrapper.

All Redis access goes through this module. No other module imports redis directly.

Failure policy per use case:
  - Rate limiting and idempotency: fail closed (reject when state is unavailable)
  - Exact cache:      fail open (treat as miss)
  - Circuit breaker:  fail open (assume CLOSED)
  - Auth key cache:   fail open (fall back to Postgres)
  - Budget tracking:  not cached; enforced from the Postgres accounting ledger

Every method catches Redis errors and applies the appropriate policy.
Callers receive a typed result or a sentinel indicating unavailability —
they never see a Redis exception.
"""

from __future__ import annotations

import asyncio
from typing import Any

import redis.asyncio as aioredis
from redis.asyncio import Redis
from redis.exceptions import ConnectionError, RedisError, TimeoutError

from coalai.config import settings
from coalai.observability.logging import get_logger

log = get_logger(__name__)

_client: Redis | None = None

_QUOTA_SCRIPT = """
local rpm = tonumber(redis.call('GET', KEYS[1]) or '0')
local rpd = tonumber(redis.call('GET', KEYS[2]) or '0')
local rpm_limit = tonumber(ARGV[1])
local rpd_limit = tonumber(ARGV[2])
if rpm >= rpm_limit then return {0, 1, rpm, rpd} end
if rpd >= rpd_limit then return {0, 2, rpm, rpd} end
local new_rpm = redis.call('INCR', KEYS[1])
if new_rpm == 1 then redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3])) end
local new_rpd = redis.call('INCR', KEYS[2])
if new_rpd == 1 then redis.call('EXPIRE', KEYS[2], tonumber(ARGV[4])) end
return {1, 0, new_rpm, new_rpd}
"""

_COMPLETE_IDEMPOTENCY_SCRIPT = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
redis.call('SET', KEYS[1], ARGV[2], 'EX', tonumber(ARGV[3]))
return 1
"""


def init_redis() -> None:
    """Create the Redis client. Called once at application startup."""
    global _client
    _client = aioredis.from_url(
        settings.redis_url,
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=settings.redis_timeout_seconds,
        socket_timeout=settings.redis_timeout_seconds,
    )
    # Avoid logging credentials embedded in Redis URLs.
    log.info("redis_client_initialised")


async def close_redis() -> None:
    """Close the Redis connection. Called at application shutdown."""
    global _client
    if _client is not None:
        await _client.aclose()
        log.info("redis_client_closed")
        _client = None


def _get_client() -> Redis:
    if _client is None:
        raise RuntimeError("Redis not initialised. Call init_redis() first.")
    return _client


async def redis_get(key: str, *, use_case: str) -> str | None:
    """
    GET a key. Returns None on cache miss OR on Redis failure (fail open).
    use_case is included in the failure log for observability.
    """
    try:
        return await asyncio.wait_for(
            _get_client().get(key),
            timeout=settings.redis_timeout_seconds,
        )
    except (RedisError, ConnectionError, TimeoutError, asyncio.TimeoutError, RuntimeError) as exc:
        from coalai.observability.metrics import record_redis_failure
        record_redis_failure(use_case=use_case, operation="get")
        log.warning("redis_get_failed", use_case=use_case, key=key, error=str(exc))
        return None


async def redis_get_checked(key: str, *, use_case: str) -> tuple[str | None, bool]:
    """GET while distinguishing a missing key from Redis unavailability."""
    try:
        value = await asyncio.wait_for(
            _get_client().get(key),
            timeout=settings.redis_timeout_seconds,
        )
        return value, True
    except (RedisError, ConnectionError, TimeoutError, asyncio.TimeoutError, RuntimeError) as exc:
        from coalai.observability.metrics import record_redis_failure

        record_redis_failure(use_case=use_case, operation="get_checked")
        log.warning("redis_get_checked_failed", use_case=use_case, key=key, error=str(exc))
        return None, False


async def redis_set(
    key: str,
    value: str,
    *,
    ttl_seconds: int,
    use_case: str,
) -> bool:
    """
    SET a key with TTL. Returns True on success, False on failure (fail open).
    """
    try:
        await asyncio.wait_for(
            _get_client().set(key, value, ex=ttl_seconds),
            timeout=settings.redis_timeout_seconds,
        )
        return True
    except (RedisError, ConnectionError, TimeoutError, asyncio.TimeoutError) as exc:
        from coalai.observability.metrics import record_redis_failure
        record_redis_failure(use_case=use_case, operation="set")
        log.warning("redis_set_failed", use_case=use_case, key=key, error=str(exc))
        return False


async def redis_delete(key: str, *, use_case: str) -> None:
    """DELETE a key. Failure is logged and swallowed (fail open)."""
    try:
        await asyncio.wait_for(
            _get_client().delete(key),
            timeout=settings.redis_timeout_seconds,
        )
    except (RedisError, ConnectionError, TimeoutError, asyncio.TimeoutError, RuntimeError) as exc:
        from coalai.observability.metrics import record_redis_failure
        record_redis_failure(use_case=use_case, operation="delete")
        log.warning("redis_delete_failed", use_case=use_case, key=key, error=str(exc))


async def redis_incr_with_expire(
    key: str,
    *,
    ttl_seconds: int,
    use_case: str,
) -> int | None:
    """
    Atomically increment a counter and set its TTL if it is new.
    Returns the new counter value, or None on Redis failure.
    Used for rate limiting.
    """
    try:
        pipe = _get_client().pipeline()
        pipe.incr(key)
        pipe.expire(key, ttl_seconds)
        results: list[Any] = await asyncio.wait_for(
            pipe.execute(),
            timeout=settings.redis_timeout_seconds,
        )
        return int(results[0])
    except (RedisError, ConnectionError, TimeoutError, asyncio.TimeoutError) as exc:
        from coalai.observability.metrics import record_redis_failure
        record_redis_failure(use_case=use_case, operation="incr")
        log.warning("redis_incr_failed", use_case=use_case, key=key, error=str(exc))
        return None


async def redis_eval(
    script: str,
    *,
    keys: list[str],
    args: list[str | int | float],
    use_case: str,
) -> Any | None:
    """Run an atomic Lua operation; return None when Redis is unavailable."""
    try:
        return await asyncio.wait_for(
            _get_client().eval(script, len(keys), *keys, *args),
            timeout=settings.redis_timeout_seconds,
        )
    except (RedisError, ConnectionError, TimeoutError, asyncio.TimeoutError, RuntimeError) as exc:
        from coalai.observability.metrics import record_redis_failure

        record_redis_failure(use_case=use_case, operation="eval")
        log.warning("redis_eval_failed", use_case=use_case, error=str(exc))
        return None


async def redis_check_quotas(
    *,
    rpm_key: str,
    rpd_key: str,
    rpm_limit: int,
    rpd_limit: int,
    rpm_ttl_seconds: int,
    rpd_ttl_seconds: int,
) -> tuple[bool, str | None, int, int] | None:
    """Atomically check and consume both tenant request quotas."""
    result = await redis_eval(
        _QUOTA_SCRIPT,
        keys=[rpm_key, rpd_key],
        args=[rpm_limit, rpd_limit, rpm_ttl_seconds, rpd_ttl_seconds],
        use_case="rate_limit",
    )
    if result is None:
        return None
    try:
        allowed, reason, rpm_count, rpd_count = (int(value) for value in result)
    except (TypeError, ValueError) as exc:
        log.error("redis_quota_response_invalid", error=str(exc))
        return None
    reason_text = "rpm" if reason == 1 else "rpd" if reason == 2 else None
    return bool(allowed), reason_text, rpm_count, rpd_count


async def redis_set_if_absent(
    key: str,
    value: str,
    *,
    ttl_seconds: int,
    use_case: str,
) -> bool | None:
    """Atomically reserve a key with SET NX EX; None means Redis failed."""
    try:
        result = await asyncio.wait_for(
            _get_client().set(key, value, ex=ttl_seconds, nx=True),
            timeout=settings.redis_timeout_seconds,
        )
        return bool(result)
    except (RedisError, ConnectionError, TimeoutError, asyncio.TimeoutError, RuntimeError) as exc:
        from coalai.observability.metrics import record_redis_failure

        record_redis_failure(use_case=use_case, operation="set_nx")
        log.warning("redis_set_nx_failed", use_case=use_case, key=key, error=str(exc))
        return None


async def redis_complete_idempotency(
    key: str,
    *,
    expected_value: str,
    completed_value: str,
    ttl_seconds: int,
) -> bool | None:
    """Promote only this request's in-flight reservation to completed."""
    result = await redis_eval(
        _COMPLETE_IDEMPOTENCY_SCRIPT,
        keys=[key],
        args=[expected_value, completed_value, ttl_seconds],
        use_case="idempotency",
    )
    if result is None:
        return None
    return bool(int(result))


async def redis_ping() -> bool:
    """Health check. Returns True if Redis is reachable."""
    try:
        result = await asyncio.wait_for(
            _get_client().ping(),
            timeout=settings.redis_timeout_seconds,
        )
        return bool(result)
    except Exception:
        return False
