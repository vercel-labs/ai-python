"""Classify HTTP transport failures shared by provider adapters."""

from __future__ import annotations

import ssl

import httpx2 as httpx

from .. import errors


def _is_transient_tls(exc: ssl.SSLError) -> bool:
    return isinstance(exc, ssl.SSLEOFError) or getattr(exc, "reason", None) in {
        "DECRYPTION_FAILED_OR_BAD_RECORD_MAC",
        "SSLV3_ALERT_BAD_RECORD_MAC",
        "UNEXPECTED_EOF_WHILE_READING",
    }


def transport_error_class(
    exc: BaseException,
    *,
    default: type[errors.ProviderConnectionError] | None = None,
) -> type[errors.ProviderAPIError] | None:
    """Classify a transport error, including SDK connection wrappers."""
    if default is None:
        if isinstance(exc, httpx.TimeoutException):
            default = errors.ProviderTimeoutError
        elif isinstance(exc, httpx.TransportError | ssl.SSLError):
            default = errors.ProviderConnectionError
        else:
            return None

    seen: set[int] = set()
    pending = [exc]
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(
            error,
            ssl.SSLCertVerificationError
            | httpx.SSEError
            | httpx.LocalProtocolError
            | httpx.UnsupportedProtocol
            | httpx.DecodingError,
        ) or (isinstance(error, ssl.SSLError) and not _is_transient_tls(error)):
            return errors.ProviderResponseError
        if error.__cause__ is not None:
            pending.append(error.__cause__)
        if error.__context__ is not None:
            pending.append(error.__context__)
    return default
