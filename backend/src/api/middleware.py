"""HTTP middleware: request correlation IDs and request-size guards."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from src.security.errors import PayloadTooLargeError, UnsupportedMediaTypeError
from src.security.request_context import bind_request_id, reset_request_id

REQUEST_ID_HEADER = "X-Request-Id"


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a stable request id to each HTTP request/response."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id
        token = bind_request_id(request_id)
        try:
            response = await call_next(request)
            response.headers.setdefault(REQUEST_ID_HEADER, request_id)
            return response
        finally:
            reset_request_id(token)


class RequestLimitsMiddleware(BaseHTTPMiddleware):
    """Enforce Content-Length and JSON Content-Type on mutating routes before body parsing."""

    def __init__(self, app, *, max_bytes: int, json_paths: frozenset[str]) -> None:  # noqa: ANN001
        super().__init__(app)
        self._max_bytes = max_bytes
        self._json_paths = json_paths

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method in {"POST", "PUT", "PATCH"} and request.url.path in self._json_paths:
            content_type = request.headers.get("content-type", "")
            if not content_type.lower().startswith("application/json"):
                error = UnsupportedMediaTypeError("unsupported_content_type")
                return JSONResponse(
                    status_code=int(error.status_code),
                    content={"error": error.public_message, "request_id": _request_id(request)},
                )
            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > self._max_bytes:
                        error = PayloadTooLargeError("payload_too_large")
                        return JSONResponse(
                            status_code=int(error.status_code),
                            content={
                                "error": error.public_message,
                                "request_id": _request_id(request),
                            },
                        )
                except ValueError:
                    pass
        return await call_next(request)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", uuid.uuid4().hex)