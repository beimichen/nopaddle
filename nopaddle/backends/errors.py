"""
Backend-neutral VLM error taxonomy.

Every backend (api / onnx) raises one of two errors so the parser reacts
uniformly without importing any provider SDK:

  * :class:`TransientBackendError` — a blip (network, rate-limit, 5xx, OOM):
    worth retrying, and if it still fails, degrade *this* region and keep parsing
    the rest of the document.
  * :class:`FatalBackendError` — a config/billing/bad-request problem that won't
    fix itself (bad key, depleted credits, unknown model): abort the whole parse
    with an actionable message.

Each error carries an :class:`ApiErrorKind` so logs and messages are
self-describing, e.g. ``RATE_LIMIT (429)`` vs ``INSUFFICIENT_QUOTA (429)``.
"""

from __future__ import annotations

from enum import Enum


class ApiErrorKind(Enum):
    """Named, human-readable error kinds carrying HTTP status + transient flag.

    Two kinds deliberately share status 429 (``RATE_LIMIT`` vs
    ``INSUFFICIENT_QUOTA``) and two share 400 — they are distinct members (unique
    labels) because the HTTP status alone cannot tell a retryable blip from an
    unrecoverable billing/quota error; the provider's body decides.
    """

    def __new__(cls, label: str, status: int | None, transient: bool):
        obj = object.__new__(cls)
        obj._value_ = label              # unique label → members never alias
        obj.status = status              # HTTP status (None for client-side)
        obj.transient = transient        # retry-worthy?
        return obj

    #                       label                  status  transient
    BAD_REQUEST         = ("bad_request",          400,   False)
    BILLING_NOT_ENABLED = ("billing_not_enabled",  400,   False)  # Gemini FAILED_PRECONDITION
    AUTHENTICATION      = ("authentication",       401,   False)
    PERMISSION_DENIED   = ("permission_denied",    403,   False)
    NOT_FOUND           = ("not_found",            404,   False)
    REQUEST_TIMEOUT     = ("request_timeout",      408,   True)
    CONFLICT            = ("conflict",             409,   True)
    UNPROCESSABLE       = ("unprocessable",        422,   False)
    RATE_LIMIT          = ("rate_limit",           429,   True)   # RPM/TPM — back off
    INSUFFICIENT_QUOTA  = ("insufficient_quota",   429,   False)  # credits/quota depleted
    SERVER_ERROR        = ("server_error",         500,   True)
    SERVICE_UNAVAILABLE = ("service_unavailable",  503,   True)
    TIMEOUT             = ("timeout",              None,  True)   # client-side timeout
    CONNECTION          = ("connection",           None,  True)   # network/DNS/TLS
    STALE_CACHE         = ("stale_cache",          403,   True)   # Gemini CachedContent not found
    UNKNOWN             = ("unknown",              None,  False)

    def __str__(self) -> str:
        return f"{self.name} ({self.status})" if self.status is not None else self.name


class VlmBackendError(RuntimeError):
    """Base VLM-backend error: an actionable message + a typed :class:`ApiErrorKind`."""

    def __init__(
        self,
        message: str,
        *,
        kind: ApiErrorKind,
        provider: str = "VLM",
        retry_after: float | None = None,
        cause: Exception | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.kind = kind
        self.provider = provider
        self.retry_after = retry_after
        if cause is not None:
            self.__cause__ = cause

    @property
    def code(self) -> str:
        return self.kind.value

    @property
    def status(self) -> int | None:
        return self.kind.status

    def __str__(self) -> str:
        return f"[{self.provider} {self.kind}] {self.message}"


class TransientBackendError(VlmBackendError):
    """Retryable; after retries are exhausted, degrade this region and continue."""


class FatalBackendError(VlmBackendError):
    """Unrecoverable config/billing/bad-request — abort the whole parse."""


__all__ = [
    "ApiErrorKind",
    "VlmBackendError",
    "TransientBackendError",
    "FatalBackendError",
]
