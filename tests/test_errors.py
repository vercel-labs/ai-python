from __future__ import annotations

import copy
import datetime
import email.utils
import pickle

import httpx2 as httpx
import pytest

import ai
from ai import errors


@pytest.mark.parametrize(
    ("error_cls", "retryable"),
    [
        (errors.ProviderConnectionError, True),
        (errors.ProviderTimeoutError, True),
        (errors.ProviderIncompleteResponseError, True),
        (errors.ProviderConflictError, True),
        (errors.ProviderRateLimitError, True),
        (errors.ProviderInternalServerError, True),
        (errors.ProviderServiceUnavailableError, True),
        (errors.ProviderDeadlineExceededError, True),
        (errors.ProviderOverloadedError, True),
        (errors.ProviderBadRequestError, False),
        (errors.ProviderAuthenticationError, False),
        (errors.ProviderPermissionDeniedError, False),
        (errors.ProviderNotFoundError, False),
        (errors.ProviderModelNotFoundError, False),
        (errors.ProviderRequestTooLargeError, False),
        (errors.ProviderUnprocessableEntityError, False),
    ],
)
def test_class_retry_default(
    error_cls: type[errors.ProviderAPIError], retryable: bool
) -> None:
    assert error_cls.is_retryable is retryable
    assert error_cls().is_retryable is retryable
    # A narrow class names the failure even when the HTTP status differs.
    context = errors.HTTPErrorContext(400 if retryable else 500)
    assert error_cls(http_context=context).is_retryable is retryable
    assert error_cls(is_retryable=not retryable).is_retryable is not retryable

    custom_error = type("CustomError", (error_cls,), {})

    assert custom_error().is_retryable is retryable


@pytest.mark.parametrize(
    "error_cls", [errors.ProviderAPIError, errors.ProviderStatusError]
)
@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (None, False),
        (200, False),
        (400, False),
        (408, True),
        (409, True),
        (429, True),
        (500, True),
    ],
)
def test_generic_retry_default(
    error_cls: type[errors.ProviderAPIError],
    status: int | None,
    retryable: bool,
) -> None:
    context = errors.HTTPErrorContext(status) if status is not None else None
    assert error_cls(http_context=context).is_retryable is retryable
    assert (
        error_cls(http_context=context, is_retryable=not retryable).is_retryable
        is not retryable
    )

    custom_error = type("CustomError", (error_cls,), {})

    assert custom_error(http_context=context).is_retryable is retryable


@pytest.mark.parametrize(
    "error_cls", [errors.ProviderError, errors.ProviderNotConfiguredError]
)
def test_base_provider_fields(error_cls: type[errors.ProviderError]) -> None:
    assert error_cls().is_retryable is False
    assert error_cls().retry_after is None


def test_server_error_parent() -> None:
    assert all(
        issubclass(cls, errors.ProviderInternalServerError)
        for cls in (
            errors.ProviderServiceUnavailableError,
            errors.ProviderDeadlineExceededError,
        )
    )


def test_base_provider_class_default() -> None:
    class RetryableError(errors.ProviderError):
        is_retryable = True

    assert RetryableError().is_retryable is True


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, None),
        ({"retry-after-ms": "1500", "Retry-After": "12"}, 1.5),
        ({"Retry-After": "12"}, 12),
        ({"retry-after": "0.5"}, 0.5),
        ({"retry-after": "-1"}, 0),
        ({"retry-after-ms": "-1000"}, 0),
        ({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}, 0),
        ({"retry-after": "Wed, 21 Oct 2015 07:28:00"}, 0),
        ({"retry-after": "invalid"}, None),
        ({"retry-after": ""}, None),
        ({"retry-after": "nan"}, None),
        ({"retry-after": "inf"}, None),
        ({"retry-after": "1e9999"}, None),
        ({"retry-after-ms": "nan"}, None),
        ({"retry-after-ms": "inf"}, None),
        ({"retry-after-ms": "invalid", "retry-after": "12"}, None),
    ],
)
def test_retry_after_seconds(
    headers: dict[str, str], expected: float | None
) -> None:
    assert errors.retry_after_seconds(headers) == expected
    assert errors.retry_after_seconds(httpx.Headers(headers)) == expected


def test_retry_after_http_date() -> None:
    when = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=60)
    value = errors.retry_after_seconds(
        {"Retry-After": email.utils.format_datetime(when, usegmt=True)}
    )
    assert value is not None and 58 <= value <= 60


@pytest.mark.parametrize(
    "error_cls", [errors.ProviderAPIError, errors.ProviderModelNotFoundError]
)
def test_retry_after_context_and_override(
    error_cls: type[errors.ProviderAPIError],
) -> None:
    response = httpx.Response(429, headers={"Retry-After": "12"})
    context = errors.HTTPErrorContext(429, response=response)
    assert error_cls(http_context=context).retry_after == 12
    assert error_cls(http_context=context, retry_after=0).retry_after == 0
    assert (
        error_cls(http_context=errors.HTTPErrorContext(429)).retry_after is None
    )
    assert error_cls().retry_after is None


def test_unsupported_provider_error_preserves_message_and_attributes() -> None:
    """Pickle and deep copy preserve the provider ID and formatted text."""
    error = ai.UnsupportedProviderError("zzz")

    assert str(error) == "unsupported provider 'zzz'"
    for restored in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
        assert type(restored) is type(error)
        assert str(restored) == str(error)
        assert restored.args == error.args
        assert restored.__dict__ == error.__dict__
        assert restored.provider_id == "zzz"
