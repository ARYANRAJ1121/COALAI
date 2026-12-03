"""
Cache hits must not outlive the API key's expiry.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from coalai.auth import service as auth_service
from coalai.models.contracts import TenantContext, TenantQuotas
from coalai.models.errors import COALAIError, COALAIErrorType


def _ctx() -> TenantContext:
    return TenantContext(
        tenant_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        quotas=TenantQuotas(requests_per_minute=60, requests_per_day=100),
        enabled_models=[],
    )


def _cached(expires_at: datetime | None) -> str:
    return auth_service._tenant_context_to_json(_ctx(), expires_at)


def _db_session(expires_at: datetime | None) -> MagicMock:
    api_key = MagicMock(
        revoked=False,
        expires_at=expires_at,
        tenant_id=uuid.uuid4(),
        key_id=uuid.uuid4(),
        requests_per_minute=60,
        requests_per_day=100,
    )
    tenant = MagicMock(status="active", allowed_models=[])
    row = MagicMock(ApiKey=api_key, Tenant=tenant)
    session = MagicMock()
    session.execute = AsyncMock(return_value=MagicMock(one_or_none=MagicMock(return_value=row)))
    return session


@pytest.mark.asyncio
async def test_expired_cache_entry_is_rejected_via_database() -> None:
    past = datetime.now(tz=timezone.utc) - timedelta(minutes=1)
    session = _db_session(expires_at=past)

    with (
        patch.object(auth_service, "redis_get", AsyncMock(return_value=_cached(past))),
        patch.object(auth_service, "redis_set", AsyncMock()) as redis_set,
    ):
        with pytest.raises(COALAIError) as exc_info:
            await auth_service.verify_api_key("coal_testkey", session)

    assert exc_info.value.error_type == COALAIErrorType.AUTHENTICATION_FAILED
    session.execute.assert_awaited_once()  # DB was consulted, not served from cache
    redis_set.assert_not_awaited()  # rejected keys are not written back to cache


@pytest.mark.asyncio
async def test_unexpired_cache_entry_is_served_without_database() -> None:
    future = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    session = _db_session(expires_at=future)

    with patch.object(auth_service, "redis_get", AsyncMock(return_value=_cached(future))):
        ctx = await auth_service.verify_api_key("coal_testkey", session)

    assert ctx.enabled_models == []
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_cache_entry_without_expiry_is_served_from_cache() -> None:
    session = _db_session(expires_at=None)

    with patch.object(auth_service, "redis_get", AsyncMock(return_value=_cached(None))):
        await auth_service.verify_api_key("coal_testkey", session)

    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_written_cache_entry_records_expiry() -> None:
    future = datetime.now(tz=timezone.utc) + timedelta(hours=1)
    session = _db_session(expires_at=future)

    with (
        patch.object(auth_service, "redis_get", AsyncMock(return_value=None)),
        patch.object(auth_service, "redis_set", AsyncMock(return_value=True)) as redis_set,
    ):
        await auth_service.verify_api_key("coal_testkey", session)

    stored = redis_set.await_args.args[1]
    assert auth_service._cache_entry_expired(stored) is False
    assert datetime.fromisoformat(__import__("json").loads(stored)["expires_at"]) == future
