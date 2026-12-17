"""
Authentication service.

Responsibility: verify an API key, return a verified TenantContext.

Flow:
  1. sha256(raw_key) → look up in Redis cache (fast path)
  2. On Redis miss or Redis unavailable → query PostgreSQL (fallback)
  3. On PostgreSQL also unavailable → raise COALAIError(SERVICE_UNAVAILABLE)
     The request is rejected with 503. We do NOT proceed without verified auth.
  4. Check key is not revoked and not expired.
  5. Return TenantContext populated from the database record.

Security invariants enforced here:
  - Raw key is NEVER logged or stored — only its sha256 hash.
  - TenantContext is ONLY populated from verified database records.
  - Callers MUST NOT pass untrusted request data into this module.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from coalai.cache.redis_client import redis_get, redis_incr_with_expire, redis_set
from coalai.config import settings
from coalai.db.models import ApiKey, Tenant
from coalai.models.contracts import TenantContext, TenantQuotas
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.observability.logging import get_logger

log = get_logger(__name__)

# Redis key namespace for API key → TenantContext cache.
_KEY_PREFIX = "coal:apikey:"

# One counter per second of unknown-key lookups, shared by every gateway instance.
_UNKNOWN_KEY_PREFIX = "coal:authfail:"


class UnknownKeyError(COALAIError):
    """The key hash is not in the database (as opposed to revoked, expired or suspended)."""

    def __init__(self) -> None:
        super().__init__(COALAIErrorType.AUTHENTICATION_FAILED, "Invalid API key")


def _hash_key(raw_key: str) -> str:
    """sha256 of the raw API key. This is what is stored in the database."""
    return hashlib.sha256(raw_key.encode()).hexdigest()


def _cache_key(key_hash: str) -> str:
    return f"{_KEY_PREFIX}{key_hash}"


def _tenant_context_to_json(ctx: TenantContext, expires_at: datetime | None = None) -> str:
    return json.dumps(
        {
            "tenant_id": str(ctx.tenant_id),
            "api_key_id": str(ctx.api_key_id),
            "quotas": {
                "requests_per_minute": ctx.quotas.requests_per_minute,
                "requests_per_day": ctx.quotas.requests_per_day,
                "monthly_budget_usd": ctx.quotas.monthly_budget_usd,
            },
            "enabled_models": ctx.enabled_models,
            "route_order": ctx.route_order,
            # Carried so a cache hit enforces key expiry without a DB round trip.
            "expires_at": expires_at.isoformat() if expires_at is not None else None,
        }
    )


def _cache_entry_expired(data: str) -> bool:
    """True when a cached entry's key has passed its expiry. Unparseable entries count as expired."""
    try:
        expires_raw = json.loads(data).get("expires_at")
        if expires_raw is None:
            return False
        return datetime.now(tz=timezone.utc) > datetime.fromisoformat(expires_raw)
    except Exception:
        return True


def _tenant_context_from_json(data: str) -> TenantContext:
    d = json.loads(data)
    quotas_d = d["quotas"]
    return TenantContext(
        tenant_id=uuid.UUID(d["tenant_id"]),
        api_key_id=uuid.UUID(d["api_key_id"]),
        quotas=TenantQuotas(
            requests_per_minute=quotas_d["requests_per_minute"],
            requests_per_day=quotas_d["requests_per_day"],
            monthly_budget_usd=quotas_d.get("monthly_budget_usd"),
        ),
        enabled_models=d["enabled_models"],
        # Entries cached before route_order existed have no key; treat them as "use global chain".
        route_order=list(d.get("route_order") or []),
    )


async def _load_from_db(
    key_hash: str,
    session: AsyncSession,
) -> tuple[TenantContext, datetime | None]:
    """
    Load and verify an API key from PostgreSQL.
    Returns the TenantContext and the key's expiry (None if it never expires).
    Raises COALAIError on any failure condition.
    """
    stmt = (
        select(ApiKey, Tenant)
        .join(Tenant, ApiKey.tenant_id == Tenant.tenant_id)
        .where(ApiKey.key_hash == key_hash)
    )
    try:
        row: Any = (await session.execute(stmt)).one_or_none()
    except Exception as exc:
        log.error("auth_db_query_failed", error=str(exc))
        raise COALAIError(
            COALAIErrorType.SERVICE_UNAVAILABLE,
            "Authentication service unavailable",
        ) from exc

    if row is None:
        raise UnknownKeyError()

    api_key: ApiKey = row.ApiKey
    tenant: Tenant = row.Tenant

    # Check revocation
    if api_key.revoked:
        raise COALAIError(
            COALAIErrorType.AUTHENTICATION_FAILED,
            "API key has been revoked",
        )

    # Check expiry
    if api_key.expires_at is not None:
        now = datetime.now(tz=timezone.utc)
        expires = api_key.expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if now > expires:
            raise COALAIError(
                COALAIErrorType.AUTHENTICATION_FAILED,
                "API key has expired",
            )

    # Check tenant status
    if tenant.status != "active":
        raise COALAIError(
            COALAIErrorType.AUTHORIZATION_FAILED,
            "Tenant account is not active",
        )

    ctx = TenantContext(
        tenant_id=api_key.tenant_id,
        api_key_id=api_key.key_id,
        quotas=TenantQuotas(
            requests_per_minute=api_key.requests_per_minute,
            requests_per_day=api_key.requests_per_day,
        ),
        enabled_models=list(tenant.allowed_models or []),
        route_order=list(tenant.route_order or []),
    )
    expires_at = api_key.expires_at
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return ctx, expires_at


async def revoke_api_key(
    key_id: uuid.UUID,
    session: AsyncSession,
) -> bool:
    """
    Revoke an API key in the database and immediately purge it from the Redis cache.

    Returns True if the key was found and revoked, False otherwise.
    """
    from coalai.cache.redis_client import redis_delete

    stmt = select(ApiKey).where(ApiKey.key_id == key_id)
    result = await session.execute(stmt)
    api_key = result.scalar_one_or_none()

    if api_key is None:
        return False

    api_key.revoked = True
    api_key.revoked_at = datetime.now(tz=timezone.utc)
    await session.commit()

    # Invalidate cache so auth fails immediately
    await redis_delete(_cache_key(api_key.key_hash), use_case="auth_cache_revoke")
    log.info("api_key_revoked_and_cache_evicted", key_id=str(key_id))
    return True


async def set_tenant_status(
    tenant_id: uuid.UUID,
    status: str,
    session: AsyncSession,
) -> int | None:
    """
    Set a tenant's status and evict every cached key belonging to it, so a
    suspension takes effect immediately instead of after the cache TTL.

    Returns the number of keys evicted, or None if the tenant does not exist.
    """
    from coalai.cache.redis_client import redis_delete

    tenant = (
        await session.execute(select(Tenant).where(Tenant.tenant_id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        return None

    key_hashes = (
        await session.execute(select(ApiKey.key_hash).where(ApiKey.tenant_id == tenant_id))
    ).scalars().all()

    tenant.status = status
    await session.commit()

    for key_hash in key_hashes:
        await redis_delete(_cache_key(key_hash), use_case="auth_cache_tenant_status")
    log.info(
        "tenant_status_changed_and_cache_evicted",
        tenant_id=str(tenant_id),
        status=status,
        keys_evicted=len(key_hashes),
    )
    return len(key_hashes)


async def set_tenant_route_order(
    tenant_id: uuid.UUID,
    route_order: list[str],
    session: AsyncSession,
) -> int | None:
    """
    Replace a tenant's route order and evict its cached keys, so the new order
    applies on the next request instead of after the cache TTL.

    Returns the number of keys evicted, or None if the tenant does not exist.
    """
    from coalai.cache.redis_client import redis_delete

    tenant = (
        await session.execute(select(Tenant).where(Tenant.tenant_id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        return None

    key_hashes = (
        await session.execute(select(ApiKey.key_hash).where(ApiKey.tenant_id == tenant_id))
    ).scalars().all()

    tenant.route_order = list(route_order)
    await session.commit()

    for key_hash in key_hashes:
        await redis_delete(_cache_key(key_hash), use_case="auth_cache_route_order")
    log.info(
        "tenant_route_order_changed_and_cache_evicted",
        tenant_id=str(tenant_id),
        route_order=route_order,
        keys_evicted=len(key_hashes),
    )
    return len(key_hashes)


def _unknown_key_counter_key() -> str:
    return f"{_UNKNOWN_KEY_PREFIX}{int(time.time())}"


async def _unknown_key_lookups_throttled() -> bool:
    """
    True when this second already saw too many lookups for keys that do not exist.

    Every unknown key costs a database query and nothing else limits it, because rate limits
    apply only after a key is accepted. This keeps a flood of random keys from using up the
    connection pool. It fails open: if Redis is down the lookup goes ahead as before.
    """
    limit = settings.auth_failure_limit_per_second
    if limit <= 0:
        return False
    raw = await redis_get(_unknown_key_counter_key(), use_case="auth_failure_throttle")
    try:
        return raw is not None and int(raw) >= limit
    except (TypeError, ValueError):
        return False


async def _record_unknown_key_lookup() -> None:
    if settings.auth_failure_limit_per_second <= 0:
        return
    try:
        await redis_incr_with_expire(
            _unknown_key_counter_key(), ttl_seconds=5, use_case="auth_failure_throttle"
        )
    except Exception:  # noqa: BLE001 - protection must never break authentication
        log.warning("auth_failure_counter_failed")


async def verify_api_key(
    raw_key: str,
    session: AsyncSession,
) -> TenantContext:
    """
    Verify an API key and return the caller's TenantContext.

    Raises COALAIError on any auth failure.
    Never logs the raw key. Logs only the key_hash prefix for traceability.
    """
    if not raw_key or not raw_key.startswith("coal_"):
        raise COALAIError(
            COALAIErrorType.AUTHENTICATION_FAILED,
            "Malformed API key",
        )

    key_hash = _hash_key(raw_key)
    log_key_prefix = key_hash[:8]  # Safe to log — not the raw key

    # 1. Try Redis cache (fast path)
    cached = await redis_get(_cache_key(key_hash), use_case="auth")
    if cached is not None:
        try:
            if _cache_entry_expired(cached):
                # Expired key: fall through so the DB path rejects it now, not after the TTL.
                log.info("auth_cache_entry_expired", key_prefix=log_key_prefix)
            else:
                ctx = _tenant_context_from_json(cached)
                log.debug("auth_cache_hit", key_prefix=log_key_prefix)
                return ctx
        except Exception as exc:
            # Corrupted cache entry — fall through to DB
            log.warning("auth_cache_corrupted", key_prefix=log_key_prefix, error=str(exc))

    # 2. Query PostgreSQL (authoritative source), unless a flood of unknown keys is under way
    if await _unknown_key_lookups_throttled():
        log.warning("auth_unknown_key_lookups_throttled")
        raise COALAIError(
            COALAIErrorType.RATE_LIMITED,
            "Too many failed authentication attempts. Retry shortly.",
            http_status=429,
        )
    log.debug("auth_cache_miss_querying_db", key_prefix=log_key_prefix)
    try:
        ctx, expires_at = await _load_from_db(key_hash, session)
    except UnknownKeyError:
        await _record_unknown_key_lookup()
        raise

    # 3. Write back to Redis cache (fire-and-forget — cache write failure is acceptable)
    await redis_set(
        _cache_key(key_hash),
        _tenant_context_to_json(ctx, expires_at),
        ttl_seconds=settings.api_key_cache_ttl_seconds,
        use_case="auth",
    )

    log.info(
        "auth_verified",
        key_prefix=log_key_prefix,
        # tenant_id is safe to log here — it came from the verified DB record
        tenant_id=str(ctx.tenant_id),
    )
    return ctx


async def invalidate_key_cache(raw_key: str) -> None:
    """
    Remove a key from the Redis cache (e.g., on revocation).
    This ensures revoked keys are not served from cache.
    """
    key_hash = _hash_key(raw_key)
    from coalai.cache.redis_client import redis_delete

    await redis_delete(_cache_key(key_hash), use_case="auth")
