"""Authorization-scoped result cache.

Isolation guarantees:
  1. Entries are partitioned by the caller's effective authorization scope, so one team can
     never be served another team's entry.
  2. Every hit is RE-AUTHORIZED against the central policy before use; a single failing item
     evicts the entry and is treated as a miss.
  3. Entries expire (TTL). This is the defined policy for authorization changes: a principal
     whose team changes moves to a different scope immediately (new partition), and stale
     entries age out within `ttl_seconds`.
"""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

from src.security.context import AuthContext, require_auth_context
from src.security.policy import can_access_document

Item = TypeVar("Item")

DEFAULT_TTL_SECONDS = 300.0
DEFAULT_MAX_ENTRIES = 1024


class AuthorizedResultCache(Generic[Item]):
    def __init__(
        self,
        classification_of: Callable[[Item], object],
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._classification_of = classification_of
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[object, ...], tuple[float, tuple[Item, ...]]] = (
            OrderedDict()
        )

    @staticmethod
    def _full_key(context: AuthContext, key: tuple[str, ...]) -> tuple[object, ...]:
        return (context.scope_key, *key)

    def get(self, context: object, key: tuple[str, ...]) -> tuple[Item, ...] | None:
        auth = require_auth_context(context)
        full_key = self._full_key(auth, key)
        with self._lock:
            entry = self._entries.get(full_key)
            if entry is None:
                return None
            stored_at, items = entry
            expired = self._clock() - stored_at > self._ttl_seconds
            reauthorized = all(
                can_access_document(auth.team, self._classification_of(item)) for item in items
            )
            if expired or not reauthorized:
                del self._entries[full_key]
                return None
            return items

    def put(self, context: object, key: tuple[str, ...], items: tuple[Item, ...]) -> None:
        auth = require_auth_context(context)
        # Never cache something the caller could not read in the first place.
        if not all(can_access_document(auth.team, self._classification_of(i)) for i in items):
            return
        with self._lock:
            self._entries[self._full_key(auth, key)] = (self._clock(), items)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
