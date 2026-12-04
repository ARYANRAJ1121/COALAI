"""
Web console: a static, dependency-free chat UI served by the gateway.

Only an explicit allowlist of files is served, so nothing else under the
static directory is reachable. The console talks to the same origin's
/v1 endpoints, so the CSP only needs 'self'.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

_STATIC_DIR = Path(__file__).parent / "static"

_ASSETS: dict[str, str] = {
    "index.html": "text/html; charset=utf-8",
    "console.css": "text/css; charset=utf-8",
    "console.js": "application/javascript; charset=utf-8",
}

_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; base-uri 'none'; "
        "form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}

router = APIRouter(tags=["console"], include_in_schema=False)


def _asset(name: str) -> FileResponse:
    return FileResponse(
        _STATIC_DIR / name,
        media_type=_ASSETS[name],
        headers=_SECURITY_HEADERS,
    )


@router.get("/console")
async def console_index() -> FileResponse:
    return _asset("index.html")


@router.get("/console/{name}")
async def console_asset(name: str) -> FileResponse:
    if name not in _ASSETS:
        raise HTTPException(status_code=404, detail="Not found")
    return _asset(name)
