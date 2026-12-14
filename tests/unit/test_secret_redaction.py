"""Credentials must never appear in error text returned to API callers."""

from __future__ import annotations

from coalai.config import Settings
from coalai.reliability.routing import redact_secrets

_URL = "postgresql+asyncpg://u:p@localhost/db"


def test_bearer_token_is_redacted() -> None:
    text = "Groq request error: Illegal header value b'Bearer gsk_AAAAAAAAAAAAAAAAAAAAAAAAAAAA\\n'"
    out = redact_secrets(text)
    assert "gsk_AAAA" not in out
    assert "Bearer ***" in out


def test_api_key_header_is_redacted() -> None:
    out = redact_secrets("x-api-key: sk-ant-abcdefghijklmnopqrstuv failed")
    assert "sk-ant" not in out
    assert out.endswith("failed")


def test_bare_key_is_redacted() -> None:
    assert "gsk_" not in redact_secrets("key gsk_ABCDEFGHIJKLMNOPQRSTUVWX was rejected")


def test_ordinary_error_text_is_unchanged() -> None:
    assert redact_secrets("connection refused to host") == "connection refused to host"


def test_provider_api_keys_are_stripped_of_whitespace() -> None:
    s = Settings(
        database_url=_URL,
        groq_api_key="gsk_x\n",
        openrouter_api_key="  or_y \r\n",
        anthropic_api_key="\tant_z",
    )
    assert s.groq_api_key == "gsk_x"
    assert s.openrouter_api_key == "or_y"
    assert s.anthropic_api_key == "ant_z"
