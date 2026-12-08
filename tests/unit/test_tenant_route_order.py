"""
Per-tenant model route order: parsing, selection rules, and cache round trip.
"""

from __future__ import annotations

import json
import uuid

import pytest

from coalai.auth.service import _tenant_context_from_json, _tenant_context_to_json
from coalai.models.contracts import TenantContext, TenantQuotas
from coalai.providers.registry import ProviderRegistry, RouteTarget


class _FakeProvider:
    def __init__(self, provider_id: str) -> None:
        self.provider_id = provider_id


def _registry(*providers: str) -> ProviderRegistry:
    reg = ProviderRegistry()
    for p in providers:
        reg.register_provider(_FakeProvider(p))
    reg.register_route(
        "default",
        [RouteTarget(provider_id="ollama", model="llama3.2:3b")],
    )
    return reg


def test_from_key_splits_on_first_colon_only() -> None:
    # Model names can contain colons ("llama3.2:3b"); the provider never does.
    target = RouteTarget.from_key("ollama:llama3.2:3b")
    assert target.provider_id == "ollama"
    assert target.model == "llama3.2:3b"
    assert target.key == "ollama:llama3.2:3b"


@pytest.mark.parametrize("bad", ["", "groq", "groq:", ":model"])
def test_from_key_rejects_malformed_keys(bad: str) -> None:
    with pytest.raises(ValueError):
        RouteTarget.from_key(bad)


def test_default_request_uses_tenant_order() -> None:
    reg = _registry("ollama", "groq")
    targets = reg.resolve_targets_for_tenant(
        "default", ["groq:openai/gpt-oss-120b", "ollama:llama3.2:3b"]
    )
    assert [t.key for t in targets] == ["groq:openai/gpt-oss-120b", "ollama:llama3.2:3b"]


def test_no_model_hint_also_uses_tenant_order() -> None:
    reg = _registry("ollama", "groq")
    targets = reg.resolve_targets_for_tenant(None, ["groq:openai/gpt-oss-120b"])
    assert [t.key for t in targets] == ["groq:openai/gpt-oss-120b"]


def test_specific_model_request_ignores_tenant_order() -> None:
    # A client that names a model gets exactly that model's route, not the company order.
    reg = _registry("ollama", "groq")
    targets = reg.resolve_targets_for_tenant("llama3.2:3b", ["groq:openai/gpt-oss-120b"])
    assert [t.key for t in targets] == ["ollama:llama3.2:3b"]


def test_empty_tenant_order_uses_global_chain() -> None:
    reg = _registry("ollama")
    targets = reg.resolve_targets_for_tenant("default", [])
    assert [t.key for t in targets] == ["ollama:llama3.2:3b"]


def test_unconfigured_provider_is_dropped_from_tenant_order() -> None:
    # Groq has no key on this gateway, so a company cannot route to it here.
    reg = _registry("ollama")
    targets = reg.resolve_targets_for_tenant(
        "default", ["groq:openai/gpt-oss-120b", "ollama:llama3.2:3b"]
    )
    assert [t.key for t in targets] == ["ollama:llama3.2:3b"]


def test_invalid_entry_in_tenant_order_is_skipped() -> None:
    reg = _registry("ollama")
    targets = reg.resolve_targets_for_tenant("default", ["not-a-route", "ollama:llama3.2:3b"])
    assert [t.key for t in targets] == ["ollama:llama3.2:3b"]


def test_route_order_survives_cache_round_trip() -> None:
    ctx = TenantContext(
        tenant_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        quotas=TenantQuotas(requests_per_minute=60, requests_per_day=1000),
        enabled_models=[],
        route_order=["groq:openai/gpt-oss-120b", "ollama:llama3.2:3b"],
    )
    restored = _tenant_context_from_json(_tenant_context_to_json(ctx))
    assert restored.route_order == ctx.route_order


def test_old_cache_entry_without_route_order_defaults_to_global_chain() -> None:
    # Entries cached before this feature existed have no route_order key.
    legacy = json.dumps(
        {
            "tenant_id": str(uuid.uuid4()),
            "api_key_id": str(uuid.uuid4()),
            "quotas": {"requests_per_minute": 60, "requests_per_day": 1000},
            "enabled_models": [],
        }
    )
    assert _tenant_context_from_json(legacy).route_order == []
