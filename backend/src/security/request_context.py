"""Per-request correlation IDs (async-safe via contextvars)."""

from __future__ import annotations

import contextvars
import uuid

_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)


def get_request_id() -> str | None:
    return _request_id.get()


def get_or_create_request_id() -> str:
    current = _request_id.get()
    if current is not None:
        return current
    new_id = uuid.uuid4().hex
    _request_id.set(new_id)
    return new_id


def bind_request_id(request_id: str) -> contextvars.Token[str | None]:
    return _request_id.set(request_id)


def reset_request_id(token: contextvars.Token[str | None]) -> None:
    _request_id.reset(token)