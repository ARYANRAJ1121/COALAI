"""
Provider Registry and Route Target Definitions.

Manages:
  - Registered LLMProvider instances.
  - Model alias routing mappings (e.g. "default" or "llama3" → [primary, fallback]).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from coalai.config import settings
from coalai.observability.logging import get_logger
from coalai.providers.base import LLMProvider

log = get_logger(__name__)


@dataclass(frozen=True)
class RouteTarget:
    """Target provider and model pair."""
    provider_id: str
    model: str

    @property
    def key(self) -> str:
        """Key used for circuit breaking and metrics."""
        return f"{self.provider_id}:{self.model}"

    @classmethod
    def from_key(cls, key: str) -> RouteTarget:
        """
        Parse a "provider:model" route key. Splits on the first colon only, because
        model names can contain colons (e.g. "llama3.2:3b"). Provider IDs never do.
        """
        provider_id, sep, model = key.partition(":")
        if not sep or not provider_id or not model:
            raise ValueError(f"Route key must look like 'provider:model', got {key!r}")
        return cls(provider_id=provider_id.strip().lower(), model=model.strip())


@dataclass
class ModelRoute:
    """Route definition consisting of an ordered list of targets."""
    model_alias: str
    targets: list[RouteTarget] = field(default_factory=list)


class ProviderRegistry:
    """Registry for active providers and model routing paths."""

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}
        self._routes: dict[str, list[RouteTarget]] = {}

    def register_provider(self, provider: LLMProvider) -> None:
        """Register an LLMProvider implementation."""
        self._providers[provider.provider_id] = provider

    def get_provider(self, provider_id: str) -> LLMProvider | None:
        """Retrieve a provider by its identifier."""
        return self._providers.get(provider_id)

    def register_route(self, alias: str, targets: list[RouteTarget]) -> None:
        """Register an ordered chain of targets for a model alias."""
        self._routes[alias] = targets

    def resolve_targets(self, model_hint: str | None) -> list[RouteTarget]:
        """
        Resolve an incoming model request to an ordered list of targets.
        If the model matches a registered alias, return its targets.
        Otherwise, map to primary provider with requested or default model.
        """
        requested = model_hint or settings.ollama_default_model

        if requested in self._routes:
            return list(self._routes[requested])

        # If "default" alias exists and model_hint was empty/default
        if not model_hint and "default" in self._routes:
            return list(self._routes["default"])

        # Default single-target fallback
        return [RouteTarget(provider_id="ollama", model=requested)]

    def resolve_targets_for_tenant(self, model_hint: str | None, route_order: list[str]) -> list[RouteTarget]:
        """
        Use the tenant's own route order for default requests; otherwise use the global chain.

        A company's order applies when the client asks for "default" (or no model), so a
        client that names a specific model still gets exactly that model's route.
        Entries for providers that are not configured on this gateway are dropped, with a
        warning, so a company cannot route to a provider that has no key here.
        """
        if not route_order or (model_hint and model_hint != "default"):
            return self.resolve_targets(model_hint)

        targets: list[RouteTarget] = []
        for key in route_order:
            try:
                target = RouteTarget.from_key(key)
            except ValueError:
                log.warning("tenant_route_key_invalid", route_key=key)
                continue
            if self.get_provider(target.provider_id) is None:
                log.warning("tenant_route_provider_not_configured", route_key=key)
                continue
            targets.append(target)
        return targets
