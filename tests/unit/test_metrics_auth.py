from __future__ import annotations

from unittest.mock import patch

import pytest
from starlette.requests import Request

from coalai.config import settings
from coalai.gateway.router import metrics


def _request(authorization: str = "") -> Request:
    headers = [(b"authorization", authorization.encode())] if authorization else []
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/metrics",
            "raw_path": b"/metrics",
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 1234),
            "server": ("localhost", 8000),
        }
    )


@pytest.mark.asyncio
async def test_metrics_are_hidden_when_no_secret_is_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "metrics_api_key", "")
    monkeypatch.setattr(settings, "metrics_api_key_file", "")

    response = await metrics(_request())

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_metrics_require_the_dedicated_bearer_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "metrics_api_key", "secret-token")
    monkeypatch.setattr(settings, "metrics_api_key_file", "")
    with patch("coalai.gateway.router.get_metrics_response", return_value=(b"metrics", "text/plain")):
        denied = await metrics(_request("Bearer wrong"))
        allowed = await metrics(_request("Bearer secret-token"))

    assert denied.status_code == 401
    assert allowed.status_code == 200
    assert allowed.body == b"metrics"
