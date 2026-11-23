"""
Unit tests for Phase 2: Model policy, Tenant controls, Quotas, Idempotency, and Key Revocation.
"""

from __future__ import annotations

import uuid
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from coalai.auth.service import revoke_api_key
from coalai.gateway import pipeline
from coalai.models.contracts import Message, PipelineContext, TenantContext, TenantQuotas, utcnow
from coalai.models.errors import COALAIError, COALAIErrorType


def make_ctx(
    *,
    enabled_models: list[str] | None = None,
    rpm: int = 60,
    rpd: int = 100,
    model_hint: str | None = None,
    idempotency_key: str | None = None,
) -> PipelineContext:
    tenant_id = uuid.uuid4()
    api_key_id = uuid.uuid4()
    tenant_ctx = TenantContext(
        tenant_id=tenant_id,
        api_key_id=api_key_id,
        quotas=TenantQuotas(requests_per_minute=rpm, requests_per_day=rpd),
        enabled_models=enabled_models or [],
    )
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="trace-123",
        received_at=utcnow(),
        messages=[Message(role="user", content="hello")],
        model_hint=model_hint,
        stream=False,
        tenant_context=tenant_ctx,
        idempotency_key=idempotency_key,
    )


# ── Model Policy & Allowlist ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_allowlist_permits_explicit_model() -> None:
    ctx = make_ctx(enabled_models=["llama3.2:3b", "groq/llama-3.1"], model_hint="llama3.2:3b")
    model = await pipeline.resolve_and_validate_model(ctx)
    assert model == "llama3.2:3b"


@pytest.mark.asyncio
async def test_allowlist_denies_unauthorized_model() -> None:
    ctx = make_ctx(enabled_models=["llama3.2:3b"], model_hint="gpt-4o")
    with pytest.raises(COALAIError) as exc_info:
        await pipeline.resolve_and_validate_model(ctx)
    assert exc_info.value.error_type == COALAIErrorType.MODEL_ACCESS_DENIED
    assert exc_info.value.http_status == 403


@pytest.mark.asyncio
async def test_empty_allowlist_permits_any_model() -> None:
    ctx = make_ctx(enabled_models=[], model_hint="any-custom-model")
    model = await pipeline.resolve_and_validate_model(ctx)
    assert model == "any-custom-model"


# ── Daily Quotas (RPD) ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_daily_quota_exceeded_raises_429() -> None:
    ctx = make_ctx(rpm=1000, rpd=10)

    with patch(
        "coalai.gateway.pipeline.redis_check_quotas",
        return_value=(False, "rpd", 1, 10),
    ):
        with pytest.raises(COALAIError) as exc_info:
            await pipeline.run_rate_limit(ctx)
        assert exc_info.value.error_type == COALAIErrorType.DAILY_QUOTA_EXCEEDED
        assert exc_info.value.http_status == 429


@pytest.mark.asyncio
async def test_rpm_quota_exceeded_raises_429() -> None:
    ctx = make_ctx(rpm=5, rpd=1000)

    with patch(
        "coalai.gateway.pipeline.redis_check_quotas",
        return_value=(False, "rpm", 5, 1),
    ):
        with pytest.raises(COALAIError) as exc_info:
            await pipeline.run_rate_limit(ctx)
        assert exc_info.value.error_type == COALAIErrorType.RATE_LIMITED
        assert exc_info.value.http_status == 429


@pytest.mark.asyncio
async def test_quota_redis_failure_fails_closed() -> None:
    ctx = make_ctx()
    with patch("coalai.gateway.pipeline.redis_check_quotas", return_value=None):
        with pytest.raises(COALAIError) as exc_info:
            await pipeline.run_rate_limit(ctx)
    assert exc_info.value.error_type == COALAIErrorType.SERVICE_UNAVAILABLE
    assert exc_info.value.http_status == 503


# ── Idempotency Deduplication ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_idempotency_in_flight_raises_conflict() -> None:
    ctx = make_ctx(idempotency_key="idem-key-1")
    with patch("coalai.gateway.pipeline.redis_set_if_absent", return_value=False):
        with patch("coalai.gateway.pipeline.redis_get_checked", return_value=("in_flight:other", True)):
            with pytest.raises(COALAIError) as exc_info:
                await pipeline.check_idempotency(ctx)
    assert exc_info.value.error_type == COALAIErrorType.IDEMPOTENCY_CONFLICT
    assert exc_info.value.http_status == 409


@pytest.mark.asyncio
async def test_idempotency_completed_raises_conflict() -> None:
    ctx = make_ctx(idempotency_key="idem-key-2")
    with patch("coalai.gateway.pipeline.redis_set_if_absent", return_value=False):
        with patch("coalai.gateway.pipeline.redis_get_checked", return_value=("completed", True)):
            with pytest.raises(COALAIError) as exc_info:
                await pipeline.check_idempotency(ctx)
    assert exc_info.value.error_type == COALAIErrorType.IDEMPOTENCY_CONFLICT
    assert exc_info.value.http_status == 409


@pytest.mark.asyncio
async def test_idempotency_replays_completed_response_for_same_payload() -> None:
    first = make_ctx(idempotency_key="idem-replay")
    with patch("coalai.gateway.pipeline.redis_set_if_absent", return_value=True):
        await pipeline.check_idempotency(first)
    response = {"id": "chatcmpl-original", "choices": []}
    stored = "completed:" + json.dumps(
        {"fingerprint": first.idempotency_fingerprint, "response": response},
        sort_keys=True,
        separators=(",", ":"),
    )
    retry = make_ctx(idempotency_key="idem-replay")
    retry.tenant_context = first.tenant_context
    with patch("coalai.gateway.pipeline.redis_set_if_absent", return_value=False):
        with patch("coalai.gateway.pipeline.redis_get_checked", return_value=(stored, True)):
            await pipeline.check_idempotency(retry)
    assert retry.idempotency_replay_response == response


@pytest.mark.asyncio
async def test_idempotency_rejects_key_reuse_with_different_payload() -> None:
    first = make_ctx(idempotency_key="idem-payload")
    with patch("coalai.gateway.pipeline.redis_set_if_absent", return_value=True):
        await pipeline.check_idempotency(first)
    stored = "completed:" + json.dumps(
        {"fingerprint": first.idempotency_fingerprint, "response": {"id": "prior"}},
        sort_keys=True,
        separators=(",", ":"),
    )
    retry = make_ctx(idempotency_key="idem-payload")
    retry.tenant_context = first.tenant_context
    retry.messages = [Message(role="user", content="different payload")]
    with patch("coalai.gateway.pipeline.redis_set_if_absent", return_value=False):
        with patch("coalai.gateway.pipeline.redis_get_checked", return_value=(stored, True)):
            with pytest.raises(COALAIError) as exc_info:
                await pipeline.check_idempotency(retry)
    assert exc_info.value.error_type == COALAIErrorType.IDEMPOTENCY_CONFLICT


@pytest.mark.asyncio
async def test_idempotency_new_key_sets_in_flight() -> None:
    ctx = make_ctx(idempotency_key="idem-key-new")
    with patch("coalai.gateway.pipeline.redis_set_if_absent", return_value=True) as mock_reserve:
        await pipeline.check_idempotency(ctx)
        mock_reserve.assert_called_once()
        assert mock_reserve.call_args.args[1].startswith("in_flight:")


@pytest.mark.asyncio
async def test_idempotency_redis_failure_fails_closed() -> None:
    ctx = make_ctx(idempotency_key="idem-key-unavailable")
    with patch("coalai.gateway.pipeline.redis_set_if_absent", return_value=None):
        with pytest.raises(COALAIError) as exc_info:
            await pipeline.check_idempotency(ctx)
    assert exc_info.value.error_type == COALAIErrorType.SERVICE_UNAVAILABLE
    assert exc_info.value.http_status == 503


@pytest.mark.asyncio
async def test_idempotency_completion_requires_owned_reservation() -> None:
    ctx = make_ctx(idempotency_key="idem-key-finalize")
    with patch("coalai.gateway.pipeline.redis_complete_idempotency", return_value=False):
        with pytest.raises(COALAIError) as exc_info:
            await pipeline.finalize_idempotency(ctx)
    assert exc_info.value.error_type == COALAIErrorType.SERVICE_UNAVAILABLE


# ── API Key Revocation & Cache Invalidation ────────────────────────────────────


@pytest.mark.asyncio
async def test_revoke_api_key_updates_db_and_evicts_cache() -> None:
    key_id = uuid.uuid4()
    mock_api_key = MagicMock()
    mock_api_key.key_id = key_id
    mock_api_key.key_hash = "mock_hash_123"
    mock_api_key.revoked = False

    session = MagicMock()
    session.execute = AsyncMock(return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=mock_api_key)))
    session.commit = AsyncMock()

    with patch("coalai.cache.redis_client.redis_delete", new_callable=AsyncMock) as mock_delete:
        success = await revoke_api_key(key_id, session)
        assert success is True
        assert mock_api_key.revoked is True
        assert mock_api_key.revoked_at is not None
        session.commit.assert_awaited_once()
        mock_delete.assert_awaited_once_with("coal:apikey:mock_hash_123", use_case="auth_cache_revoke")
