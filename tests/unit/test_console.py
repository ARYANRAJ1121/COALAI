"""
Web console: static assets, security headers, and the file allowlist.
"""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from coalai.main import create_app


@pytest.fixture
async def client():
    # ASGITransport does not run the lifespan, so no database or Redis is needed.
    transport = ASGITransport(app=create_app())
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_console_page_is_served_with_security_headers(client: AsyncClient) -> None:
    res = await client.get("/console")

    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    csp = res.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["referrer-policy"] == "no-referrer"


@pytest.mark.asyncio
async def test_console_page_has_no_inline_script_or_style(client: AsyncClient) -> None:
    # The CSP forbids inline code, so the page must reference external files only.
    html = (await client.get("/console")).text

    assert "<script>" not in html
    assert "<style" not in html
    assert " onclick=" not in html
    assert 'src="/console/console.js"' in html
    assert 'href="/console/console.css"' in html


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "content_type"),
    [
        ("console.js", "application/javascript"),
        ("console.css", "text/css"),
    ],
)
async def test_console_assets_are_served(client: AsyncClient, name: str, content_type: str) -> None:
    res = await client.get(f"/console/{name}")

    assert res.status_code == 200
    assert res.headers["content-type"].startswith(content_type)
    assert "content-security-policy" in res.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["routes.py", "secrets.env", "index.html.bak", "..", "%2e%2e"])
async def test_files_outside_the_allowlist_are_not_served(client: AsyncClient, name: str) -> None:
    res = await client.get(f"/console/{name}")

    assert res.status_code == 404
