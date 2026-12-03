"""
Per-tenant model allowlist: loaded from the tenant row and enforced on requests.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from coalai.auth import service as auth_service
from coalai.gateway import pipeline
from coalai.models.contracts import Message, PipelineContext, TenantContext, TenantQuotas, utcnow
from coalai.models.errors import COALAIError, COALAIErrorType


def _ctx(enabled_models: list[str], model_hint: str) -> PipelineContext:
    tenant_ctx = TenantContext(
        tenant_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        quotas=TenantQuotas(requests_per_minute=60, requests_per_day=100),
        enabled_models=enabled_models,
    )
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="trace-allowlist",
        received_at=utcnow(),
        messages=[Message(role="user", content="hi")],
        model_hint=model_hint,
        stream=False,
        tenant_context=tenant_ctx,
    )


@pytest.mark.asyncio
async def test_load_from_db_carries_tenant_allowlist() -> None:
    tenant_id = uuid.uuid4()
    api_key = MagicMock(
        revoked=False,
        expires_at=None,
        tenant_id=tenant_id,
        key_id=uuid.uuid4(),
        requests_per_minute=60,
        requests_per_day=100,
    )
    tenant = MagicMock(status="active", allowed_models=["llama3.2:3b"])
    row = MagicMock(ApiKey=api_key, Tenant=tenant)
    session = MagicMock()
    session.execute = AsyncMock(return_value=MagicMock(one_or_none=MagicMock(return_value=row)))

    ctx, _ = await auth_service._load_from_db("hash", session)

    assert ctx.enabled_models == ["llama3.2:3b"]


@pytest.mark.asyncio
async def test_load_from_db_empty_allowlist_is_unrestricted() -> None:
    api_key = MagicMock(
        revoked=False,
        expires_at=None,
        tenant_id=uuid.uuid4(),
        key_id=uuid.uuid4(),
        requests_per_minute=60,
        requests_per_day=100,
    )
    tenant = MagicMock(status="active", allowed_models=[])
    row = MagicMock(ApiKey=api_key, Tenant=tenant)
    session = MagicMock()
    session.execute = AsyncMock(return_value=MagicMock(one_or_none=MagicMock(return_value=row)))

    ctx, _ = await auth_service._load_from_db("hash", session)

    assert ctx.enabled_models == []


@pytest.mark.asyncio
async def test_default_alias_entry_does_not_permit_other_models() -> None:
    # Regression: a "default" entry used to allow every model.
    ctx = _ctx(enabled_models=["default"], model_hint="gpt-4o")
    with pytest.raises(COALAIError) as exc_info:
        await pipeline.resolve_and_validate_model(ctx)
    assert exc_info.value.error_type == COALAIErrorType.MODEL_ACCESS_DENIED


@pytest.mark.asyncio
async def test_default_alias_entry_permits_default_alias() -> None:
    ctx = _ctx(enabled_models=["default"], model_hint="default")
    await pipeline.resolve_and_validate_model(ctx)
