"""Abuse limits: request size cap, bounded request fields, key redaction, unknown-key throttle."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError

from coalai.auth.service import UnknownKeyError, _unknown_key_counter_key, verify_api_key
from coalai.config import settings
from coalai.gateway.anthropic_compat import AnthropicMessagesRequest
from coalai.gateway.body_limit import RequestBodyLimitMiddleware
from coalai.gateway.schemas import (
    MAX_IDEMPOTENCY_KEY_LENGTH,
    MAX_MESSAGES,
    MAX_STOP_SEQUENCES,
    MAX_TOOLS,
    ChatCompletionRequest,
)
from coalai.main import create_app
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.reliability.routing import redact_secrets


# ── request size cap ──────────────────────────────────────────────────────────


async def _echo_app(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
    """A tiny ASGI app that reads the whole body and reports how much it got."""
    body = b""
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            break
        body += message.get("body", b"")
        if not message.get("more_body"):
            break
    payload = json.dumps({"received": len(body)}).encode()
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": payload})


def _client(limit: int) -> httpx.AsyncClient:
    app = RequestBodyLimitMiddleware(_echo_app, max_bytes=limit)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


@pytest.mark.asyncio
async def test_body_under_the_cap_passes_through() -> None:
    async with _client(1000) as c:
        r = await c.post("/x", content=b"a" * 900)
    assert r.status_code == 200
    assert r.json() == {"received": 900}


@pytest.mark.asyncio
async def test_declared_length_over_the_cap_gets_413_without_reading_the_body() -> None:
    reached = False

    async def never_called(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        nonlocal reached
        reached = True

    app = RequestBodyLimitMiddleware(never_called, max_bytes=1000)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/v1/chat/completions", content=b"a" * 1001)
    assert r.status_code == 413
    assert r.json()["error"]["error_type"] == "request_too_large"
    assert reached is False


@pytest.mark.asyncio
async def test_chunked_upload_is_stopped_once_it_passes_the_cap() -> None:
    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(50):
            yield b"a" * 100  # no Content-Length, 5000 bytes in total

    async with _client(1000) as c:
        r = await c.post("/x", content=chunks())
    assert r.status_code == 413


@pytest.mark.asyncio
async def test_anthropic_route_gets_an_anthropic_shaped_413() -> None:
    async with _client(10) as c:
        r = await c.post("/v1/messages", content=b"a" * 50)
    assert r.status_code == 413
    body = r.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "request_too_large"


@pytest.mark.asyncio
async def test_get_requests_and_a_zero_cap_are_not_limited() -> None:
    async with _client(10) as c:
        assert (await c.get("/x")).status_code == 200
    async with _client(0) as c:
        assert (await c.post("/x", content=b"a" * 5000)).status_code == 200


@pytest.mark.asyncio
async def test_real_app_rejects_an_oversized_body_before_checking_the_key() -> None:
    app = create_app()
    big = b'{"messages":[{"role":"user","content":"' + b"a" * (settings.max_request_body_bytes + 10) + b'"}]}'
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/v1/chat/completions", content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413


# ── bounded request fields ────────────────────────────────────────────────────


def _msg() -> dict[str, str]:
    return {"role": "user", "content": "hi"}


def test_too_many_messages_are_rejected() -> None:
    ChatCompletionRequest.model_validate({"messages": [_msg()] * MAX_MESSAGES})
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"messages": [_msg()] * (MAX_MESSAGES + 1)})


def test_too_many_tools_and_stop_sequences_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"messages": [_msg()], "tools": [{}] * (MAX_TOOLS + 1)})
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"messages": [_msg()], "stop": ["x"] * (MAX_STOP_SEQUENCES + 1)})


def test_idempotency_key_and_model_name_have_a_length_cap() -> None:
    ChatCompletionRequest.model_validate(
        {"messages": [_msg()], "coalai_idempotency_key": "k" * MAX_IDEMPOTENCY_KEY_LENGTH}
    )
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(
            {"messages": [_msg()], "coalai_idempotency_key": "k" * (MAX_IDEMPOTENCY_KEY_LENGTH + 1)}
        )
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"messages": [_msg()], "model": "m" * 257})


def test_anthropic_request_has_the_same_bounds() -> None:
    base = {"model": "claude-x", "max_tokens": 10}
    AnthropicMessagesRequest.model_validate({**base, "messages": [_msg()] * MAX_MESSAGES})
    with pytest.raises(ValidationError):
        AnthropicMessagesRequest.model_validate({**base, "messages": [_msg()] * (MAX_MESSAGES + 1)})
    with pytest.raises(ValidationError):
        AnthropicMessagesRequest.model_validate({**base, "messages": [_msg()], "tools": [{}] * (MAX_TOOLS + 1)})


# ── key redaction ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "secret",
    [
        "sk-or-v1-0123456789abcdef0123456789abcdef0123456789",  # OpenRouter
        "sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWX1234567890",  # Anthropic
        "gsk_ABCDEFGHIJKLMNOPQRSTUVWX12345678",  # Groq
        "coal_sk_ABCDEFGHIJKLMNOPQRSTUVWX12345678",  # COALAI
    ],
)
def test_bare_provider_keys_are_redacted(secret: str) -> None:
    out = redact_secrets(f"upstream said the key {secret} is not valid")
    assert secret not in out
    assert out.endswith("is not valid")


@pytest.mark.parametrize(
    "text",
    [
        "task-management-system-configuration-error",
        "risk-assessment-for-the-provider-failed",
        "coal-fired-power-plants-are-not-a-key",
        "sk-short",
    ],
)
def test_ordinary_hyphenated_words_are_not_redacted(text: str) -> None:
    assert redact_secrets(text) == text


# ── unknown-key throttle ──────────────────────────────────────────────────────

RAW_KEY = "coal_sk_testkey1234567890abcdefghijklmnopqrstuvwx"


def _session_without_the_key() -> MagicMock:
    session = MagicMock()
    session.execute = AsyncMock()
    session.execute.return_value.one_or_none = MagicMock(return_value=None)
    return session


@pytest.mark.asyncio
async def test_unknown_key_is_counted_after_a_database_miss() -> None:
    session = _session_without_the_key()
    incr = AsyncMock(return_value=1)
    with patch("coalai.auth.service.redis_get", new=AsyncMock(return_value=None)), \
         patch("coalai.auth.service.redis_incr_with_expire", new=incr):
        with pytest.raises(UnknownKeyError) as exc:
            await verify_api_key(RAW_KEY, session)
    assert exc.value.http_status == 401
    incr.assert_awaited_once()
    assert incr.await_args.args[0] == _unknown_key_counter_key()


@pytest.mark.asyncio
async def test_lookups_are_refused_without_touching_the_database_once_the_limit_is_hit() -> None:
    session = _session_without_the_key()

    async def fake_get(key: str, **_: object) -> str | None:
        return str(settings.auth_failure_limit_per_second) if key.startswith("coal:authfail:") else None

    with patch("coalai.auth.service.redis_get", new=fake_get):
        with pytest.raises(COALAIError) as exc:
            await verify_api_key(RAW_KEY, session)
    assert exc.value.error_type == COALAIErrorType.RATE_LIMITED
    assert exc.value.http_status == 429
    session.execute.assert_not_called()


@pytest.mark.asyncio
async def test_cached_keys_are_not_affected_by_the_throttle() -> None:
    from coalai.auth.service import _hash_key, _tenant_context_to_json
    from coalai.models.contracts import TenantContext, TenantQuotas
    import uuid

    ctx = TenantContext(
        tenant_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        quotas=TenantQuotas(requests_per_minute=60, requests_per_day=1000),
        enabled_models=[],
    )
    cached = _tenant_context_to_json(ctx)
    session = _session_without_the_key()

    async def fake_get(key: str, **_: object) -> str | None:
        if key.startswith("coal:authfail:"):
            return "9999"  # flood in progress
        return cached if key.endswith(_hash_key(RAW_KEY)) else None

    with patch("coalai.auth.service.redis_get", new=fake_get):
        got = await verify_api_key(RAW_KEY, session)
    assert got.tenant_id == ctx.tenant_id
    session.execute.assert_not_called()


@pytest.mark.asyncio
async def test_throttle_can_be_switched_off_and_fails_open() -> None:
    session = _session_without_the_key()
    with patch.object(settings, "auth_failure_limit_per_second", 0), \
         patch("coalai.auth.service.redis_get", new=AsyncMock(return_value="9999")), \
         patch("coalai.auth.service.redis_incr_with_expire", new=AsyncMock(side_effect=RuntimeError)):
        with pytest.raises(UnknownKeyError):
            await verify_api_key(RAW_KEY, session)
    session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_broken_counter_does_not_break_authentication() -> None:
    session = _session_without_the_key()
    with patch("coalai.auth.service.redis_get", new=AsyncMock(return_value=None)), \
         patch("coalai.auth.service.redis_incr_with_expire", new=AsyncMock(side_effect=RuntimeError("no redis"))):
        with pytest.raises(UnknownKeyError):
            await verify_api_key(RAW_KEY, session)


# ── API schema is not public ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_openapi_schema_is_hidden_unless_debug() -> None:
    with patch.object(settings, "debug", False):
        app = create_app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.get("/openapi.json")).status_code == 404
    with patch.object(settings, "debug", True):
        app = create_app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.get("/openapi.json")).status_code == 200
