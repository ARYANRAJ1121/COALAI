"""
In-flight budget reservations.

The monthly budget check reads spend from the ledger, but a request is only written to the
ledger after it finishes. Requests that overlap all see the same headroom and can together
overshoot the cap. A reservation closes that gap: before a provider call, the request's
worst-case cost is added to a per-tenant set in Redis and the call proceeds only if the sum
of reservations still fits in the headroom. The reservation is released when the call ends
and expires on its own, so a crashed request cannot hold budget forever.

Redis being unavailable is not allowed to block traffic: the caller then falls back to the
ledger-only check that existed before reservations.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime

from coalai.cache.redis_client import redis_eval
from coalai.observability.logging import get_logger

log = get_logger(__name__)

# Members are "<request_id>:<cost>" in a sorted set scored by their expiry time.
_RESERVE_SCRIPT = """
local now = tonumber(ARGV[1])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
local sum = 0
for _, m in ipairs(redis.call('ZRANGE', KEYS[1], 0, -1)) do
  if string.sub(m, 1, #ARGV[2]) ~= ARGV[2] then
    sum = sum + tonumber(string.match(m, ':([^:]+)$'))
  end
end
local cost = tonumber(ARGV[3])
if sum + cost > tonumber(ARGV[4]) then return 0 end
for _, m in ipairs(redis.call('ZRANGE', KEYS[1], 0, -1)) do
  if string.sub(m, 1, #ARGV[2]) == ARGV[2] then redis.call('ZREM', KEYS[1], m) end
end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[5]), ARGV[2] .. string.format('%.10f', cost))
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[5]) + 60)
return 1
"""

_RELEASE_SCRIPT = """
for _, m in ipairs(redis.call('ZRANGE', KEYS[1], 0, -1)) do
  if string.sub(m, 1, #ARGV[1]) == ARGV[1] then redis.call('ZREM', KEYS[1], m) end
end
return 1
"""


def reservation_key(tenant_id: uuid.UUID | str, now: datetime | None = None) -> str:
    when = now or datetime.now(UTC)
    return f"coalai:budget:reserved:{tenant_id}:{when:%Y%m}"


def _prefix(request_id: uuid.UUID | str) -> str:
    return f"{request_id}:"


async def reserve(
    tenant_id: uuid.UUID | str,
    request_id: uuid.UUID | str,
    cost_usd: float,
    headroom_usd: float,
    *,
    ttl_seconds: float,
) -> bool:
    """
    Try to hold cost_usd of the tenant's headroom. False means other in-flight requests
    already hold too much. Redis trouble returns True (fail open to the ledger-only check).
    """
    result = await redis_eval(
        _RESERVE_SCRIPT,
        keys=[reservation_key(tenant_id)],
        args=[time.time(), _prefix(request_id), cost_usd, headroom_usd, max(1.0, ttl_seconds)],
        use_case="budget_reservation",
    )
    if result is None:
        log.warning("budget_reservation_unavailable", tenant_id=str(tenant_id))
        return True
    return int(result) == 1


async def release(tenant_id: uuid.UUID | str, request_id: uuid.UUID | str) -> None:
    await redis_eval(
        _RELEASE_SCRIPT,
        keys=[reservation_key(tenant_id)],
        args=[_prefix(request_id)],
        use_case="budget_reservation",
    )
