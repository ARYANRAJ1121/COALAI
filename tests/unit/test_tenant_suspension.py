"""
Tenant suspension takes effect immediately: status is stored and every cached key is evicted.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from coalai.auth import service as auth_service
from coalai.cache import redis_client
from coalai.models.errors import COALAIError, COALAIErrorType


def _session(tenant, key_hashes):
    tenant_result = MagicMock()
    tenant_result.scalar_one_or_none.return_value = tenant
    hashes_result = MagicMock()
    hashes_result.scalars.return_value.all.return_value = key_hashes
    session = MagicMock()
    session.execute = AsyncMock(side_effect=[tenant_result, hashes_result])
    session.commit = AsyncMock()
    return session


@pytest.mark.asyncio
async def test_suspend_sets_status_and_evicts_every_cached_key() -> None:
    tenant = MagicMock(status="active")
    session = _session(tenant, ["hash-a", "hash-b"])

    with patch("coalai.cache.redis_client.redis_delete", AsyncMock()) as delete:
        evicted = await auth_service.set_tenant_status(uuid.uuid4(), "suspended", session)

    assert evicted == 2
    assert tenant.status == "suspended"
    session.commit.assert_awaited_once()
    evicted_keys = [call.args[0] for call in delete.await_args_list]
    assert evicted_keys == [
        auth_service._cache_key("hash-a"),
        auth_service._cache_key("hash-b"),
    ]


@pytest.mark.asyncio
async def test_unknown_tenant_returns_none_without_commit() -> None:
    session = _session(None, [])

    result = await auth_service.set_tenant_status(uuid.uuid4(), "suspended", session)

    assert result is None
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_suspended_tenant_is_rejected_by_the_database_path() -> None:
    api_key = MagicMock(
        revoked=False,
        expires_at=None,
        tenant_id=uuid.uuid4(),
        key_id=uuid.uuid4(),
        requests_per_minute=60,
        requests_per_day=100,
    )
    tenant = MagicMock(status="suspended", allowed_models=[])
    row = MagicMock(ApiKey=api_key, Tenant=tenant)
    session = MagicMock()
    session.execute = AsyncMock(return_value=MagicMock(one_or_none=MagicMock(return_value=row)))

    with pytest.raises(COALAIError) as exc_info:
        await auth_service._load_from_db("hash", session)

    assert exc_info.value.error_type == COALAIErrorType.AUTHORIZATION_FAILED


@pytest.mark.asyncio
async def test_eviction_does_not_raise_when_redis_is_not_initialised() -> None:
    # Regression: the CLI used to crash here because it never initialised Redis.
    previous = redis_client._client
    redis_client._client = None
    try:
        await redis_client.redis_delete("coal:apikey:x", use_case="test")
    finally:
        redis_client._client = previous
