"""The trusted, server-issued authentication context.

An AuthContext is created ONLY by the Authenticator after a key has been validated against
server-side storage. Its team comes exclusively from the stored key record. It is immutable,
and it is passed explicitly (never through globals) so concurrent requests and background
tasks cannot inherit each other's permissions.

Limitation: Python cannot make forgery impossible inside a hostile process. The construction
guard stops accidental or LLM-driven misuse (e.g. a dict or string passed as "context"),
not code that already runs inside the server.
"""

from src.security.errors import AuthenticationError
from src.security.policy import DocumentClassification, Team, permitted_classifications

_ISSUER_TOKEN = object()


class AuthContext:
    """Immutable identity: who the caller is and which team the SERVER says they belong to."""

    __slots__ = ("_principal_id", "_key_id", "_team", "_tenant_id")

    _principal_id: str
    _key_id: str
    _team: Team
    _tenant_id: str

    def __init__(
        self, *, principal_id: str, key_id: str, team: Team, tenant_id: str, _issuer: object
    ) -> None:
        if _issuer is not _ISSUER_TOKEN:
            raise TypeError("AuthContext can only be issued by the Authenticator")
        object.__setattr__(self, "_principal_id", principal_id)
        object.__setattr__(self, "_key_id", key_id)
        object.__setattr__(self, "_team", team)
        object.__setattr__(self, "_tenant_id", tenant_id)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("AuthContext is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("AuthContext is immutable")

    @property
    def principal_id(self) -> str:
        return self._principal_id

    @property
    def key_id(self) -> str:
        return self._key_id

    @property
    def team(self) -> Team:
        return self._team

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    @property
    def permitted_classifications(self) -> frozenset[DocumentClassification]:
        """Always derived from the central policy, never stored or overridable."""
        return permitted_classifications(self._team)

    @property
    def scope_key(self) -> tuple[str, ...]:
        """Effective authorization scope; used to partition caches."""
        classifications = sorted(item.value for item in self.permitted_classifications)
        return (self._tenant_id, *classifications)

    def __repr__(self) -> str:
        return (
            f"AuthContext(principal_id={self._principal_id!r}, team={self._team.value!r}, "
            f"tenant_id={self._tenant_id!r})"
        )


def issue_auth_context(
    *, principal_id: str, key_id: str, team: Team, tenant_id: str
) -> AuthContext:
    """Create a context. Call ONLY from the Authenticator after validating a key."""
    return AuthContext(
        principal_id=principal_id,
        key_id=key_id,
        team=team,
        tenant_id=tenant_id,
        _issuer=_ISSUER_TOKEN,
    )


def require_auth_context(candidate: object) -> AuthContext:
    """Reject anything that is not a genuine server-issued context (HTTP 401)."""
    if not isinstance(candidate, AuthContext):
        raise AuthenticationError("missing_trusted_context")
    return candidate
