"""Classify HTTP transport failures shared by provider adapters."""

from __future__ import annotations

import ssl
import sys

import httpx2 as httpx

from .. import errors

_PERMANENT_TLS_REASONS = frozenset(
    {
        "CERTIFICATE_VERIFY_FAILED",
        "NO_PROTOCOLS_AVAILABLE",
        "SSLV3_ALERT_HANDSHAKE_FAILURE",
        "TLSV1_ALERT_PROTOCOL_VERSION",
        "TLSV1_ALERT_UNRECOGNIZED_NAME",
        "UNSUPPORTED_PROTOCOL",
        "WRONG_VERSION_NUMBER",
    }
)


def transport_exceptions(
    *extra: type[Exception],
) -> tuple[type[Exception], ...]:
    """Return ``extra`` plus unmapped httpcore2 AnyIO transport errors."""
    anyio = sys.modules.get("anyio")
    end_of_stream = getattr(anyio, "EndOfStream", None)
    if isinstance(end_of_stream, type) and issubclass(end_of_stream, Exception):
        return (*extra, ssl.SSLError, end_of_stream)
    return (*extra, ssl.SSLError)


def _is_permanent_tls(exc: ssl.SSLError) -> bool:
    if isinstance(exc, ssl.SSLCertVerificationError):
        return True
    reason = getattr(exc, "reason", None)
    # TypeSafe's redacted exception copy keeps the message but not SSL.reason.
    if reason is None and exc.args and isinstance(exc.args[0], str):
        prefix, bracket, _ = exc.args[0].partition("]")
        if bracket and prefix.startswith("[SSL: "):
            reason = prefix.removeprefix("[SSL: ")
    return reason in _PERMANENT_TLS_REASONS


def classify_transport_error(
    exc: BaseException,
    *,
    default: type[errors.ProviderConnectionError] | None = None,
) -> tuple[type[errors.ProviderAPIError], bool] | None:
    """Return ``(error_class, is_retryable)`` for a transport failure."""
    if (
        isinstance(exc, httpx.TimeoutException)
        or default is errors.ProviderTimeoutError
    ):
        return (errors.ProviderTimeoutError, True)

    if default is None:
        if not isinstance(
            exc,
            transport_exceptions(httpx.TransportError, httpx.DecodingError),
        ):
            return None
        default = errors.ProviderConnectionError

    seen: set[int] = set()
    error: BaseException | None = exc
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, httpx.SSEError | httpx.DecodingError):
            return (errors.ProviderResponseError, False)
        if isinstance(
            error, httpx.LocalProtocolError | httpx.UnsupportedProtocol
        ) or (isinstance(error, ssl.SSLError) and _is_permanent_tls(error)):
            return (errors.ProviderConnectionError, False)
        if error.__cause__ is not None:
            error = error.__cause__
        elif not error.__suppress_context__ and (
            error is exc or isinstance(error, httpx.HTTPError)
        ):
            error = error.__context__
        else:
            error = None
    return (default, True)
