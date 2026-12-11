"""Classify HTTP transport failures shared by provider adapters."""

from __future__ import annotations

import ssl

import httpx2 as httpx

from .. import errors


def _is_transient_tls(exc: ssl.SSLError) -> bool:
    if isinstance(
        exc,
        ssl.SSLWantReadError
        | ssl.SSLWantWriteError
        | ssl.SSLEOFError
        | ssl.SSLSyscallError
        | ssl.SSLZeroReturnError,
    ):
        return True
    reason = getattr(exc, "reason", None)
    # TypeSafe's redacted exception copy keeps the message but not SSL.reason.
    if reason is None and exc.args and isinstance(exc.args[0], str):
        prefix, bracket, _ = exc.args[0].partition("]")
        if bracket and prefix.startswith("[SSL: "):
            reason = prefix.removeprefix("[SSL: ")
    return reason in {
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
    if isinstance(exc, httpx.TimeoutException):
        default = errors.ProviderTimeoutError
    elif default is None:
        if not isinstance(
            exc, httpx.TransportError | httpx.DecodingError | ssl.SSLError
        ):
            return None
        default = errors.ProviderConnectionError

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
