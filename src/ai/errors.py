"""Framework error hierarchy."""

from __future__ import annotations

import dataclasses
import datetime
import email.utils
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    import httpx2 as httpx


@dataclasses.dataclass(frozen=True)
class HTTPErrorContext:
    """HTTP transport context captured from a provider API error."""

    status_code: int
    """HTTP response status code."""

    request: httpx.Request | None = None
    """Concrete ``httpx.Request`` for the provider call, when available."""

    response: httpx.Response | None = None
    """Concrete ``httpx.Response`` for the provider call, when available."""


class AIError(Exception):
    """Base class for framework errors."""


class ConfigurationError(AIError):
    """Required SDK configuration is missing or invalid."""


class InstallationError(ConfigurationError):
    """Required optional dependency is not installed."""


class ProviderError(AIError):
    """Base class for errors raised by model providers."""

    message: str
    """Human-readable error message."""

    provider: str | None
    """Provider name or id associated with the failure, when known."""

    is_retryable: bool
    """Whether retrying the same request may reasonably succeed."""

    retry_after: float | None
    """Suggested delay in seconds before retrying, when available."""

    def __init__(
        self,
        message: str = "Provider request failed",
        *,
        provider: str | None = None,
    ) -> None:
        """Create a provider error.

        Args:
            message: Human-readable error message.
            provider: Provider name or id associated with the failure, when
                known.

        """
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.is_retryable = getattr(type(self), "is_retryable", False)
        self.retry_after = None


class ProviderNotConfiguredError(ProviderError):
    """Provider cannot be used because required configuration is missing."""


class ProviderAPIError(ProviderError):
    """Provider API request failed before a narrower category was known."""

    request_id: str | None
    """Provider-assigned request identifier, when available."""

    http_context: HTTPErrorContext | None
    """HTTP request/response metadata, when available."""

    body: object | None
    """Provider response body decoded or exposed by the upstream SDK."""

    code: str | None
    """Provider-specific machine-readable error code, when available."""

    param: str | None
    """Provider-specific request parameter associated with the error."""

    type: str | None
    """Provider-specific machine-readable error type, when available."""

    def __init__(
        self,
        message: str = "Provider request failed",
        *,
        provider: str | None = None,
        request_id: str | None = None,
        http_context: HTTPErrorContext | None = None,
        body: object | None = None,
        code: str | None = None,
        param: str | None = None,
        error_type: str | None = None,
        is_retryable: bool | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Create a provider API error.

        Args:
            message: Human-readable error message.
            provider: Provider name or id associated with the failure, when
                known.
            request_id: Provider-assigned request identifier, if the upstream
                SDK exposes one. Header names differ by provider, so this is
                normalized by each provider mapper.
            http_context: HTTP request/response metadata for failures that
                reached an HTTP status code. This is ``None`` for failures
                without a status, such as connection errors and client-side
                timeouts. ``HTTPErrorContext.status_code`` is required whenever
                this context is present.
            body: Provider response body decoded or exposed by the upstream
                SDK. OpenAI-compatible providers usually expose the inner
                ``error`` object; Anthropic-compatible providers usually expose
                the full response object.
            code: Provider-specific machine-readable error code, when
                available.
            param: Provider-specific request parameter associated with the
                error, when available.
            error_type: Provider-specific machine-readable error type, when
                available. This is stored as ``.type`` to mirror upstream APIs.
            is_retryable: Whether retrying the same request may reasonably
                succeed. Defaults to the class value, or the HTTP status for
                generic API and status errors. An explicit value takes priority.
            retry_after: Suggested delay in seconds before retrying. When
                omitted, read from the HTTP response headers, if available.

        """
        super().__init__(message, provider=provider)
        self.request_id = request_id
        self.http_context = http_context
        self.body = body
        self.code = code
        self.param = param
        self.type = error_type
        if is_retryable is None:
            is_retryable = getattr(type(self), "is_retryable", None)
        self.is_retryable = (
            _is_retryable_status(
                http_context.status_code if http_context else None
            )
            if is_retryable is None
            else is_retryable
        )
        if (
            retry_after is None
            and http_context
            and http_context.response is not None
        ):
            retry_after = retry_after_seconds(http_context.response.headers)
        self.retry_after = retry_after


class ProviderConnectionError(ProviderAPIError):
    """Provider request failed because the client could not connect."""

    is_retryable = True


class ProviderTimeoutError(ProviderConnectionError):
    """Provider request timed out."""


class ProviderResponseError(ProviderAPIError):
    """Provider returned a malformed or unexpected response."""


class ProviderIncompleteResponseError(ProviderResponseError):
    """Provider stream ended before the response was complete.

    Raised when a streaming response terminates without the provider's
    finish event — e.g. the transport connection dropped mid-response —
    leaving a partial message (reasoning-only output, or a tool call
    with truncated arguments).
    """

    is_retryable = True


class ProviderStatusError(ProviderAPIError):
    """Provider returned a non-success HTTP status code."""


class ProviderBadRequestError(ProviderStatusError):
    """Provider rejected the request as malformed or invalid (HTTP 400)."""

    is_retryable = False


class ProviderAuthenticationError(ProviderStatusError):
    """Provider rejected the request credentials (HTTP 401)."""

    is_retryable = False


class ProviderPermissionDeniedError(ProviderStatusError):
    """Provider rejected the request permissions (HTTP 403)."""

    is_retryable = False


class ProviderNotFoundError(ProviderStatusError):
    """Provider resource or model was not found (HTTP 404)."""

    is_retryable = False


class ProviderModelNotFoundError(ProviderNotFoundError):
    """Provider reported that a specific model was not found (HTTP 404)."""

    model_id: str | None
    """Model id that was not found, when known."""

    def __init__(
        self,
        message: str = "Model not found",
        *,
        model_id: str | None = None,
        provider: str | None = None,
        request_id: str | None = None,
        http_context: HTTPErrorContext | None = None,
        body: object | None = None,
        code: str | None = None,
        param: str | None = None,
        error_type: str | None = None,
        is_retryable: bool | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Create a model-not-found provider API error.

        Args:
            message: Human-readable error message.
            model_id: Model id that was not found, when known.
            provider: Provider name or id associated with the failure, when
                known.
            request_id: Provider-assigned request identifier, if available.
            http_context: HTTP request/response metadata for failures that
                reached an HTTP status code.
            body: Provider response body decoded or exposed by the upstream SDK.
            code: Provider-specific machine-readable error code, when available.
            param: Provider-specific request parameter associated with the
                error, when available.
            error_type: Provider-specific machine-readable error type, when
                available. This is stored as ``.type`` to mirror upstream APIs.
            is_retryable: Whether retrying the same request may reasonably
                succeed. Defaults to False; an explicit value takes priority.
            retry_after: Suggested delay in seconds before retrying, or read
                from the HTTP response headers when omitted.

        """
        super().__init__(
            message,
            provider=provider,
            request_id=request_id,
            http_context=http_context,
            body=body,
            code=code,
            param=param,
            error_type=error_type,
            is_retryable=is_retryable,
            retry_after=retry_after,
        )
        self.model_id = model_id


class ProviderConflictError(ProviderStatusError):
    """Provider request conflicted with current state (HTTP 409)."""

    is_retryable = True


class ProviderRequestTooLargeError(ProviderStatusError):
    """Provider rejected an oversized request (HTTP 413)."""

    is_retryable = False


class ProviderUnprocessableEntityError(ProviderStatusError):
    """Provider rejected a semantically invalid request (HTTP 422)."""

    is_retryable = False


class ProviderRateLimitError(ProviderStatusError):
    """Provider rate limit was exceeded (HTTP 429)."""

    is_retryable = True


class ProviderInternalServerError(ProviderStatusError):
    """Provider returned an internal server error (HTTP 5xx)."""

    is_retryable = True


class ProviderServiceUnavailableError(ProviderInternalServerError):
    """Provider service is unavailable (HTTP 503)."""


class ProviderDeadlineExceededError(ProviderInternalServerError):
    """Provider request deadline was exceeded (HTTP 504)."""


class ProviderOverloadedError(ProviderInternalServerError):
    """Provider is overloaded (HTTP 529)."""


class UnsupportedProviderError(AIError):
    """The SDK does not support or recognize this provider yet."""

    def __init__(self, provider_id: str) -> None:
        self.provider_id = provider_id
        super().__init__(f"unsupported provider {provider_id!r}")

    def __reduce__(self) -> tuple[object, ...]:
        # Pickle and copy need the provider ID, not the formatted message,
        # to avoid formatting the message twice.
        return type(self), (self.provider_id,), self.__dict__


def http_status_to_provider_status_error_class(
    status_code: int,
) -> type[ProviderStatusError]:
    """Return the provider status error class for an HTTP status code."""
    if status_code == 400:
        return ProviderBadRequestError
    if status_code == 401:
        return ProviderAuthenticationError
    if status_code == 403:
        return ProviderPermissionDeniedError
    if status_code == 404:
        return ProviderNotFoundError
    if status_code == 409:
        return ProviderConflictError
    if status_code == 413:
        return ProviderRequestTooLargeError
    if status_code == 422:
        return ProviderUnprocessableEntityError
    if status_code == 429:
        return ProviderRateLimitError
    if status_code == 503:
        return ProviderServiceUnavailableError
    if status_code == 504:
        return ProviderDeadlineExceededError
    if status_code == 529:
        return ProviderOverloadedError
    if status_code >= 500:
        return ProviderInternalServerError
    return ProviderStatusError


def retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    """Read a finite, non-negative retry delay in seconds from HTTP headers."""
    headers = {key.lower(): value for key, value in headers.items()}
    try:
        if (raw := headers.get("retry-after-ms")) is not None:
            delay = float(raw) / 1000
        elif (raw := headers.get("retry-after")) is None:
            return None
        else:
            try:
                delay = float(raw)
            except ValueError:
                when = email.utils.parsedate_to_datetime(raw)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=datetime.UTC)
                delay = (
                    when - datetime.datetime.now(datetime.UTC)
                ).total_seconds()
    except (TypeError, ValueError, OverflowError):
        return None
    return max(delay, 0.0) if math.isfinite(delay) else None


def _is_retryable_status(status_code: int | None) -> bool:
    return status_code is not None and (
        status_code in {408, 409, 429} or status_code >= 500
    )


__all__ = [
    "AIError",
    "ConfigurationError",
    "HTTPErrorContext",
    "InstallationError",
    "ProviderAPIError",
    "ProviderAuthenticationError",
    "ProviderBadRequestError",
    "ProviderConflictError",
    "ProviderConnectionError",
    "ProviderDeadlineExceededError",
    "ProviderError",
    "ProviderIncompleteResponseError",
    "ProviderInternalServerError",
    "ProviderModelNotFoundError",
    "ProviderNotConfiguredError",
    "ProviderNotFoundError",
    "ProviderOverloadedError",
    "ProviderPermissionDeniedError",
    "ProviderRateLimitError",
    "ProviderRequestTooLargeError",
    "ProviderResponseError",
    "ProviderServiceUnavailableError",
    "ProviderStatusError",
    "ProviderTimeoutError",
    "ProviderUnprocessableEntityError",
    "UnsupportedProviderError",
    "http_status_to_provider_status_error_class",
    "retry_after_seconds",
]
