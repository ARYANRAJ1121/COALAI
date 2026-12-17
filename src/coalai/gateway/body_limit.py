"""
Request body size cap.

FastAPI reads and validates a whole JSON body before the handler runs, and the API key is
checked inside the handler. Without a cap, a caller with no key at all can make the gateway
read an arbitrarily large body into memory. This middleware answers 413 first: from the
Content-Length header when it is present, otherwise as soon as the bytes received pass the cap.
"""

from __future__ import annotations

import asyncio
from typing import Any

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from coalai.config import settings
from coalai.observability.logging import get_logger

log = get_logger(__name__)

_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

# A client that is still uploading when we answer sees a connection reset instead of the 413,
# because the server closes the socket with unread data. So an oversized upload is read and
# thrown away (never kept in memory) up to this many bytes and seconds, then answered.
_DRAIN_LIMIT_BYTES = 32 * 1024 * 1024
_DRAIN_TIMEOUT_SECONDS = 5.0


async def _discard_rest_of_body(receive: Receive, already_read: int) -> None:
    total = already_read
    try:
        async with asyncio.timeout(_DRAIN_TIMEOUT_SECONDS):
            while total < _DRAIN_LIMIT_BYTES:
                message = await receive()
                if message["type"] != "http.request":
                    return
                total += len(message.get("body", b""))
                if not message.get("more_body", False):
                    return
    except TimeoutError:
        return


def _too_large_body(path: str, limit: int) -> dict[str, Any]:
    message = f"Request body is larger than the {limit} byte limit."
    if path.startswith("/v1/messages"):
        # Anthropic clients expect their own error envelope.
        return {"type": "error", "error": {"type": "request_too_large", "message": message}}
    return {"error": {"error_type": "request_too_large", "message": message}}


class RequestBodyLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int | None = None) -> None:
        self.app = app
        self._max_bytes = max_bytes

    def _limit(self) -> int:
        return settings.max_request_body_bytes if self._max_bytes is None else self._max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        limit = self._limit()
        if scope["type"] != "http" or limit <= 0 or scope["method"] in _SAFE_METHODS:
            await self.app(scope, receive, send)
            return

        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > limit
            except ValueError:
                too_big = False  # the HTTP server rejects a malformed length itself
            if too_big:
                if int(declared) <= _DRAIN_LIMIT_BYTES:
                    await _discard_rest_of_body(receive, 0)
                await self._reject(scope, send, limit)
                return

        received = 0
        rejected = False

        async def limited_receive() -> Message:
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request" and not rejected:
                received += len(message.get("body", b""))
                if received > limit:
                    # No Content-Length (chunked upload): stop as soon as the cap is passed.
                    rejected = True
                    if message.get("more_body", False):
                        await _discard_rest_of_body(receive, received)
                    await self._reject(scope, send, limit)
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            if not rejected:  # the app notices the disconnect and tries to answer; drop that
                await send(message)

        await self.app(scope, limited_receive, guarded_send)

    @staticmethod
    async def _reject(scope: Scope, send: Send, limit: int) -> None:
        log.info("request_body_too_large", path=scope.get("path"), limit_bytes=limit)

        async def no_receive() -> Message:
            return {"type": "http.disconnect"}

        response = JSONResponse(
            _too_large_body(scope.get("path", ""), limit),
            status_code=413,
            headers={"Connection": "close"},
        )
        await response(scope, no_receive, send)
