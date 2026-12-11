"""Map AI Gateway client errors to public ai errors."""

from __future__ import annotations

from ... import errors as ai_errors
from .. import _transport_errors
from .client import errors as client_errors


def map_error(exc: client_errors.GatewayError) -> ai_errors.ProviderAPIError:
    """Map a Gateway client error to the public provider hierarchy."""
    response = exc.response
    context = (
        ai_errors.HTTPErrorContext(
            status_code=response.status_code,
            request=response.request,
            response=response,
        )
        if response is not None
        else None
    )
    cls: type[ai_errors.ProviderAPIError]
    is_retryable: bool | None = None
    transport = (
        _transport_errors.classify_transport_error(exc.__cause__)
        if isinstance(exc, client_errors.GatewayResponseError)
        and response is None
        and exc.__cause__ is not None
        else None
    )
    if isinstance(exc, client_errors.GatewayTimeoutError):
        cls = ai_errors.ProviderTimeoutError
    elif transport is not None:
        cls, is_retryable = transport
    elif isinstance(exc, client_errors.GatewayAuthenticationError):
        cls = ai_errors.ProviderAuthenticationError
    elif isinstance(exc, client_errors.GatewayInvalidRequestError):
        cls = ai_errors.ProviderBadRequestError
    elif isinstance(exc, client_errors.GatewayRateLimitError):
        cls = ai_errors.ProviderRateLimitError
    elif isinstance(exc, client_errors.GatewayModelNotFoundError):
        return ai_errors.ProviderModelNotFoundError(
            str(exc),
            model_id=exc.model_id,
            provider="ai-gateway",
            http_context=context,
            body=exc.response_body,
            error_type=exc.type,
        )
    elif response is not None:
        cls = ai_errors.http_status_to_provider_status_error_class(
            response.status_code
        )
    elif isinstance(exc, client_errors.GatewayResponseError):
        cls = ai_errors.ProviderResponseError
    else:
        cls = ai_errors.ProviderInternalServerError
    return cls(
        str(exc),
        provider="ai-gateway",
        http_context=context,
        body=exc.response_body,
        error_type=exc.type,
        is_retryable=is_retryable,
    )


__all__ = ["map_error"]
