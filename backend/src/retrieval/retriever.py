"""Secure retrieval: the authorization filter is applied BEFORE the vector query.

Flow for every call (first attempt, retry, or rewritten query alike):
  1. Require a genuine server-issued AuthContext (401 otherwise).
  2. Derive the allowed classifications from the central policy using the context's team.
  3. Refuse to run if the store cannot enforce metadata filters (fail closed).
  4. Query the store WITH the mandatory filter; unrestricted retrieval does not exist.
  5. Verify every returned item against the policy; any violation fails closed.
Authorization never depends on the query text or on model output.
"""

import logging

from src.retrieval.cache import AuthorizedResultCache
from src.retrieval.vector_store import (
    CLASSIFICATION_METADATA_KEY,
    TENANT_METADATA_KEY,
    IndexedSection,
    LifecycleFilter,
    RetrievalFilter,
    VectorStore,
    lifecycle_matches,
)
from src.security.audit import SecurityEvent, log_security_event
from src.security.context import AuthContext, require_auth_context
from src.security.errors import InternalSecurityError, InvalidRequestError, SecurityError
from src.security.policy import can_access_document, can_access_tenant

logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 2000
DEFAULT_TOP_K = 4


def validate_query(query: object) -> str:
    """Queries are untrusted text: must be a non-empty, bounded string."""
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_LENGTH:
        raise InvalidRequestError("invalid_query")
    return query.strip()


def classification_of_section(section: IndexedSection) -> object:
    return section.metadata.get(CLASSIFICATION_METADATA_KEY)


class SecureRetriever:
    def __init__(
        self,
        store: VectorStore,
        cache: AuthorizedResultCache[IndexedSection] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._store = store
        self._cache = cache
        self._top_k = top_k

    def retrieve(
        self,
        context: object,
        query: object,
        *,
        lifecycle: LifecycleFilter | None = None,
        top_k: int | None = None,
    ) -> tuple[IndexedSection, ...]:
        """Authorized retrieval. `lifecycle` can only NARROW results (version/status/dates);
        it never replaces the classification and tenant filter built from the context."""
        auth: AuthContext = require_auth_context(context)
        clean_query = validate_query(query)
        if top_k is not None and top_k < 1:
            raise InvalidRequestError("invalid_top_k")
        try:
            return self._retrieve(auth, clean_query, lifecycle, top_k or self._top_k)
        except SecurityError:
            raise
        except Exception as error:
            # e.g. the vector DB rejecting the filter. Never retry without it.
            log_security_event(SecurityEvent.FAIL_CLOSED, reason="retrieval_backend_failure")
            raise InternalSecurityError("retrieval_backend_failure") from error

    def _retrieve(
        self, auth: AuthContext, query: str, lifecycle: LifecycleFilter | None, top_k: int
    ) -> tuple[IndexedSection, ...]:
        if not self._store.supports_metadata_filter:
            log_security_event(SecurityEvent.FAIL_CLOSED, reason="store_lacks_metadata_filter")
            raise InternalSecurityError("store_lacks_metadata_filter")

        metadata_filter = RetrievalFilter(
            auth.permitted_classifications, tenant_id=auth.tenant_id, lifecycle=lifecycle
        )
        if not metadata_filter.allowed_classifications:
            return ()

        cache_key = ("retrieval", query.lower(), str(top_k), repr(lifecycle))
        if self._cache is not None:
            cached = self._cache.get(auth, cache_key)
            if cached is not None:
                return cached

        results = self._store.search(query, metadata_filter, top_k)
        for item in results:
            if (
                not can_access_document(auth.team, classification_of_section(item))
                or not can_access_tenant(auth.tenant_id, item.metadata.get(TENANT_METADATA_KEY))
                or (lifecycle is not None and not lifecycle_matches(item, lifecycle))
            ):
                # The store ignored or mishandled the filter. Discard everything.
                log_security_event(SecurityEvent.FAIL_CLOSED, reason="filter_violation")
                raise InternalSecurityError("filter_violation")
        verified = tuple(results)
        if self._cache is not None:
            self._cache.put(auth, cache_key, verified)
        return verified
