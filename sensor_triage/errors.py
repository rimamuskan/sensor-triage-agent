"""Typed errors for the sensor platform client.

Every failure the tools can hit maps to exactly one of these classes, so the
MCP layer can hand the model a structured error dict instead of a stack trace.
Each error carries a stable ``code`` the agent can branch on, a human message,
the upstream HTTP status when there was one, and whether a retry could help.
"""

from __future__ import annotations

from typing import Any


class PlatformError(Exception):
    """Base class for every failure talking to the sensor platform."""

    code: str = "platform_error"
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """The shape the tools return to the model."""
        return {
            "code": self.code,
            "message": self.message,
            "status": self.status,
            "retryable": self.retryable,
            "details": self.details,
        }


class AuthError(PlatformError):
    """Missing or rejected API key. Never retried: the key will not change."""

    code = "auth_error"


class NotFoundError(PlatformError):
    """The platform has no such job, device or reading. Not retried."""

    code = "not_found"


class ConflictError(PlatformError):
    """The resource exists but is in the wrong state, e.g. a job still running."""

    code = "conflict"


class ValidationError(PlatformError):
    """The platform rejected the arguments, e.g. an unknown metric name."""

    code = "validation_error"


class UpstreamTimeout(PlatformError):
    """The request timed out. Worth retrying."""

    code = "upstream_timeout"
    retryable = True


class UpstreamUnavailable(PlatformError):
    """5xx, 429, or a connection that never opened. Worth retrying."""

    code = "upstream_unavailable"
    retryable = True


class LLMError(PlatformError):
    """The model call failed or returned something unusable.

    Not a platform error, but it uses the same envelope so a node can report
    either kind of failure the same way.
    """

    code = "llm_error"
