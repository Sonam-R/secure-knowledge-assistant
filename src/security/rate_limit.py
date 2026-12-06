"""Per-principal request rate limiting (in-process, shared by REST and MCP)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

from src.security.context import AuthContext
from src.security.errors import RateLimitExceededError


@dataclass
class RateLimiter:
    """Fixed-window counter keyed by principal_id. limit=0 disables enforcement."""

    limit: int
    window_seconds: int = 60
    _events: dict[str, deque[float]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def check(self, auth: AuthContext) -> None:
        if self.limit < 1:
            return
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._events.setdefault(auth.principal_id, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                raise RateLimitExceededError("rate_limit_exceeded")
            bucket.append(now)