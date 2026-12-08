"""Security-related exceptions with fixed, generic public messages.

Each error maps to exactly one HTTP status. The `public_message` is the ONLY text that may
reach a client. `reason` is an internal code for audit logs; it is never sent to clients and
never contains secrets, document content, or document identifiers.
"""

from http import HTTPStatus

NOT_FOUND_MESSAGE = "Resource not found."


class SecurityError(Exception):
    """Base class. Subclasses define the HTTP status and the safe public message."""

    status_code: HTTPStatus = HTTPStatus.INTERNAL_SERVER_ERROR
    public_message: str = "Internal error."

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class AuthenticationError(SecurityError):
    """Missing, malformed, unknown, revoked or expired credentials (always HTTP 401)."""

    status_code = HTTPStatus.UNAUTHORIZED
    public_message = "Authentication required."


class InvalidRequestError(SecurityError):
    """The request is structurally invalid (HTTP 400). Never echoes the offending value."""

    status_code = HTTPStatus.BAD_REQUEST
    public_message = "Invalid request."


class ResourceNotFoundError(SecurityError):
    """Resource is missing OR the caller may not see it (HTTP 404, identical response)."""

    status_code = HTTPStatus.NOT_FOUND
    public_message = NOT_FOUND_MESSAGE


class InternalSecurityError(SecurityError):
    """An authorization control could not be applied or verified: fail closed (HTTP 500)."""

    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    public_message = "Internal error."


class RateLimitExceededError(SecurityError):
    """Too many requests for this principal (HTTP 429)."""

    status_code = HTTPStatus.TOO_MANY_REQUESTS
    public_message = "Too many requests."


class PayloadTooLargeError(SecurityError):
    """Request body exceeds the configured limit (HTTP 413)."""

    status_code = HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    public_message = "Request too large."


class UnsupportedMediaTypeError(SecurityError):
    """Content-Type is not supported for this endpoint (HTTP 415)."""

    status_code = HTTPStatus.UNSUPPORTED_MEDIA_TYPE
    public_message = "Unsupported media type."


class ServiceUnavailableError(SecurityError):
    """A required dependency is temporarily unavailable (HTTP 503)."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    public_message = "Service temporarily unavailable."
