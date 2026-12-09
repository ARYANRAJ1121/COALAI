"""Route targets must respect the tenant's enabled_models allowlist."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest

from coalai.gateway.router import _filter_targets_by_allowlist
from coalai.models.contracts import PipelineContext, TenantContext, TenantQuotas
from coalai.models.errors import COALAIError
from coalai.providers.registry import RouteTarget


def _ctx(enabled_models: list[str], model_hint: str | None = "llama3.2:3b") -> PipelineContext:
    tenant = TenantContext(
        tenant_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        quotas=TenantQuotas(requests_per_minute=60, requests_per_day=1000),
        enabled_models=enabled_models,
    )
    return PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="test",
        received_at=datetime.now(UTC),
        messages=[],
        model_hint=model_hint,
        stream=False,
        tenant_context=tenant,
    )


GROQ_120B = RouteTarget(provider_id="groq", model="openai/gpt-oss-120b")
OLLAMA_3B = RouteTarget(provider_id="ollama", model="llama3.2:3b")


def test_no_allowlist_keeps_every_target() -> None:
    targets = [GROQ_120B, OLLAMA_3B]
    assert _filter_targets_by_allowlist(targets, _ctx([])) == targets


def test_disallowed_model_is_dropped_from_route_order() -> None:
    result = _filter_targets_by_allowlist(
        [GROQ_120B, OLLAMA_3B], _ctx(["llama3.2:3b"])
    )
    assert result == [OLLAMA_3B]


def test_allowed_targets_keep_their_order() -> None:
    ctx = _ctx(["llama3.2:3b", "openai/gpt-oss-120b"])
    assert _filter_targets_by_allowlist([GROQ_120B, OLLAMA_3B], ctx) == [GROQ_120B, OLLAMA_3B]


def test_no_permitted_target_raises_403() -> None:
    with pytest.raises(COALAIError) as exc:
        _filter_targets_by_allowlist([GROQ_120B], _ctx(["llama3.2:3b"]))
    assert exc.value.http_status == 403


def test_no_tenant_context_keeps_targets() -> None:
    ctx = PipelineContext(
        request_id=uuid.uuid4(),
        trace_id="test",
        received_at=datetime.now(UTC),
        messages=[],
        model_hint="x",
        stream=False,
        tenant_context=None,
    )
    assert _filter_targets_by_allowlist([GROQ_120B], ctx) == [GROQ_120B]
