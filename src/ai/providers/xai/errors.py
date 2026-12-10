"""Map xAI HTTP, transport, and stream errors to public ai errors."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

import httpx2 as httpx

from ... import errors as ai_errors

_HTTP_STATUS_CODE_RE = re.compile(r"^\d{3}$")

_STREAM_CODE_MAP: dict[
    str, tuple[type[ai_errors.ProviderStatusError], bool]
] = {
    "rate_limit_exceeded": (ai_errors.ProviderRateLimitError, True),
    "rate_limit_error": (ai_errors.ProviderRateLimitError, True),
    "resource-exhausted": (ai_errors.ProviderRateLimitError, True),
    "insufficient_quota": (ai_errors.ProviderRateLimitError, False),
    "api_error": (ai_errors.ProviderInternalServerError, True),
    "internal_server_error": (ai_errors.ProviderInternalServerError, True),
    "server_error": (ai_errors.ProviderInternalServerError, True),
    "internal": (ai_errors.ProviderInternalServerError, True),
    "overloaded_error": (ai_errors.ProviderServiceUnavailableError, True),
    "service_unavailable": (ai_errors.ProviderServiceUnavailableError, True),
    "unavailable": (ai_errors.ProviderServiceUnavailableError, True),
    "timeout": (ai_errors.ProviderDeadlineExceededError, True),
    "timeout_error": (ai_errors.ProviderDeadlineExceededError, True),
    "deadline-exceeded": (ai_errors.ProviderDeadlineExceededError, True),
    "authentication_error": (ai_errors.ProviderAuthenticationError, False),
    "invalid_api_key": (ai_errors.ProviderAuthenticationError, False),
    "unauthenticated": (ai_errors.ProviderAuthenticationError, False),
    "permission_error": (ai_errors.ProviderPermissionDeniedError, False),
    "permission-denied": (ai_errors.ProviderPermissionDeniedError, False),
    "not_found_error": (ai_errors.ProviderNotFoundError, False),
    "model_not_found": (ai_errors.ProviderNotFoundError, False),
    "not-found": (ai_errors.ProviderNotFoundError, False),
    "bad_request": (ai_errors.ProviderBadRequestError, False),
    "context_length_exceeded": (ai_errors.ProviderBadRequestError, False),
    "invalid_request_error": (ai_errors.ProviderBadRequestError, False),
    "invalid_argument": (ai_errors.ProviderBadRequestError, False),
    "invalid-argument": (ai_errors.ProviderBadRequestError, False),
}


def _as_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    if value is not None and not isinstance(value, dict | list | bool):
        return str(value)
    return None


def _parse_http_body(
    response: httpx.Response,
) -> tuple[str, object | None, str | None, str | None, str | None]:
    """Extract (message, body, code, error_type, param) from an HTTP error."""
    raw_text = response.text
    body: object | None = raw_text if raw_text else None
    message = raw_text.strip()
    code: str | None = None
    error_type: str | None = None
    param: str | None = None

    if raw_text:
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = None

        if isinstance(parsed, Mapping):
            body = dict(parsed)
            err = parsed.get("error")
            if isinstance(err, Mapping):
                if isinstance(err.get("message"), str) and err["message"]:
                    message = err["message"]
                code = _as_str(err.get("code"))
                error_type = _as_str(err.get("type"))
                param = _as_str(err.get("param"))
            elif isinstance(err, str) and err:
                message = err
                code = _as_str(parsed.get("code"))
                error_type = _as_str(parsed.get("type"))
                param = _as_str(parsed.get("param"))
            elif isinstance(parsed.get("message"), str) and parsed["message"]:
                message = parsed["message"]
                code = _as_str(parsed.get("code"))
                error_type = _as_str(parsed.get("type"))
                param = _as_str(parsed.get("param"))
        elif parsed is not None:
            body = parsed

    if not message:
        reason = response.reason_phrase
        message = (
            f"HTTP {response.status_code} {reason}"
            if reason
            else f"HTTP {response.status_code}"
        )

    return message, body, code, error_type, param


def map_http_error(
    response: httpx.Response,
    *,
    provider: str = "xai",
    model_id: str | None = None,
) -> ai_errors.ProviderStatusError:
    """Map an HTTP error response from xAI to the public provider hierarchy."""
    status = response.status_code
    message, body, code, error_type, param = _parse_http_body(response)
    request_id = (
        response.headers.get("x-request-id")
        or response.headers.get("x-trace-id")
        or None
    )
    try:
        request: httpx.Request | None = response.request
    except RuntimeError:
        request = None
    http_context = ai_errors.HTTPErrorContext(
        status_code=status,
        request=request,
        response=response,
    )

    if status == 400 and message.startswith("Incorrect API key"):
        return ai_errors.ProviderAuthenticationError(
            message,
            provider=provider,
            request_id=request_id,
            http_context=http_context,
            body=body,
            code=code,
            param=param,
            error_type=error_type,
        )

    if status == 404 and model_id is not None:
        return ai_errors.ProviderModelNotFoundError(
            message,
            model_id=model_id,
            provider=provider,
            request_id=request_id,
            http_context=http_context,
            body=body,
            code=code,
            param=param,
            error_type=error_type,
        )

    error_cls = ai_errors.http_status_to_provider_status_error_class(status)
    return error_cls(
        message,
        provider=provider,
        request_id=request_id,
        http_context=http_context,
        body=body,
        code=code,
        param=param,
        error_type=error_type,
    )


def map_transport_error(
    exc: httpx.HTTPError,
    *,
    provider: str = "xai",
) -> ai_errors.ProviderAPIError:
    """Map an ``httpx2`` transport or SSE error to the public hierarchy."""
    if isinstance(exc, httpx.TimeoutException):
        return ai_errors.ProviderTimeoutError(
            str(exc) or "xAI request timed out",
            provider=provider,
        )
    if isinstance(exc, httpx.SSEError):
        return ai_errors.ProviderResponseError(
            str(exc) or "Invalid xAI event stream",
            provider=provider,
        )
    if isinstance(exc, httpx.TransportError):
        return ai_errors.ProviderConnectionError(
            str(exc) or "xAI connection failed",
            provider=provider,
        )
    return ai_errors.ProviderResponseError(
        str(exc) or "xAI request failed",
        provider=provider,
    )


def _status_from_code(value: Any) -> int | None:
    if isinstance(value, str) and _HTTP_STATUS_CODE_RE.match(value):
        status = int(value)
    elif isinstance(value, int) and not isinstance(value, bool):
        status = value
    else:
        return None
    return status if 400 <= status <= 599 else None


def map_stream_error(
    event: Mapping[str, Any],
    *,
    provider: str = "xai",
    model_id: str | None = None,
) -> ai_errors.ProviderStatusError:
    """Map an xAI stream ``error`` or ``response.failed`` event to an error."""
    event_type = _as_str(event.get("type"))
    response_obj = event.get("response")
    # Never copy ``event["response"]`` into ``body``: xAI echoes MCP tool
    # ``authorization`` and ``headers`` in the response object.
    if isinstance(response_obj, Mapping):
        resp_error = response_obj.get("error")
        if isinstance(resp_error, Mapping):
            err_obj: Mapping[str, Any] = resp_error
            body: dict[str, Any] | None = dict(resp_error)
        else:
            err_obj = (
                {"error": resp_error} if isinstance(resp_error, str) else {}
            )
            body = None
    elif isinstance(event.get("error"), Mapping):
        err_obj = event["error"]
        body = dict(err_obj)
    else:
        err_obj = event
        body = {k: v for k, v in event.items() if k != "response"} or None

    raw_code = err_obj.get("code")
    code = _as_str(raw_code)
    inner_type = _as_str(err_obj.get("type"))
    error_type = (
        inner_type
        if inner_type and inner_type not in {"error", "response.failed"}
        else event_type
    )
    param = _as_str(err_obj.get("param"))
    message = _as_str(err_obj.get("message")) or (
        _as_str(err_obj.get("error"))
        if isinstance(err_obj.get("error"), str)
        else None
    )
    if not message:
        message = "xAI stream failed"

    status = _status_from_code(raw_code)
    is_retryable: bool | None = None

    if status is not None:
        if status == 404 and model_id is not None:
            return ai_errors.ProviderModelNotFoundError(
                message,
                model_id=model_id,
                provider=provider,
                body=body,
                code=code,
                param=param,
                error_type=error_type,
                is_retryable=False,
            )
        error_cls = ai_errors.http_status_to_provider_status_error_class(status)
        is_retryable = status in {408, 409, 429} or status >= 500
    else:
        mapped = None
        for key in (code, inner_type):
            if not key:
                continue
            mapped = _STREAM_CODE_MAP.get(key) or _STREAM_CODE_MAP.get(
                key.partition(":")[0]
            )
            if mapped is not None:
                break
        if mapped is not None:
            error_cls, is_retryable = mapped
            if (
                error_cls is ai_errors.ProviderNotFoundError
                and model_id is not None
            ):
                return ai_errors.ProviderModelNotFoundError(
                    message,
                    model_id=model_id,
                    provider=provider,
                    body=body,
                    code=code,
                    param=param,
                    error_type=error_type,
                    is_retryable=False,
                )
        else:
            # Matches openai/errors.py, openai/protocol.py, and
            # anthropic/errors.py: unknown stream errors map to retryable 500.
            error_cls = ai_errors.ProviderInternalServerError
            is_retryable = True

    return error_cls(
        message,
        provider=provider,
        body=body,
        code=code,
        param=param,
        error_type=error_type,
        is_retryable=is_retryable,
    )


__all__ = ["map_http_error", "map_stream_error", "map_transport_error"]
