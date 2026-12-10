"""Minimal async HTTP client for the xAI REST and SSE APIs."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import httpx2 as httpx

from ... import errors as ai_errors
from . import errors

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence

_DEFAULT_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


class XAIClient:
    """Small async HTTP client wrapping ``httpx2`` for xAI endpoints.

    All HTTP requests and SSE streams for the xAI provider flow through this
    client. It handles base URL joining, auth header merging, multipart
    uploads with preserved field ordering, raw bytes and JSON responses, HTTP
    202 polling responses, per-call timeouts, and mapping HTTP and transport
    errors into :mod:`ai.errors`.

    Ownership: when *client* is omitted, ``XAIClient`` creates and owns an
    ``httpx2.AsyncClient`` closed by :meth:`aclose`. When *client* is passed,
    the caller keeps ownership and :meth:`aclose` leaves it open.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        provider: str = "xai",
        timeout: httpx.Timeout | float | None = None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.headers = dict(headers or {})
        self.provider = provider
        self._owns_http = client is None
        self._http = client or httpx.AsyncClient(
            timeout=_DEFAULT_TIMEOUT if timeout is None else timeout,
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP client when owned by this instance."""
        if self._owns_http and not self._http.is_closed:
            await self._http.aclose()

    def url(self, path: str) -> str:
        """Join *path* onto :attr:`base_url`."""
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"

    def _build_headers(
        self,
        headers: Mapping[str, str] | None = None,
        *,
        default_accept: str | None = None,
    ) -> httpx.Headers:
        merged = httpx.Headers()
        if default_accept is not None:
            merged["Accept"] = default_accept
        if self.api_key:
            merged["Authorization"] = f"Bearer {self.api_key}"
        if self.headers:
            merged.update(self.headers)
        if headers:
            merged.update(headers)
        return merged

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        data: Mapping[str, Any] | None = None,
        files: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: httpx.Timeout | float | None = None,
        model_id: str | None = None,
    ) -> httpx.Response:
        """Send an HTTP request and return the ``httpx2.Response``.

        Supports JSON bodies (*json*), form/multipart bodies (*data*, *files* —
        pass a list of ``(name, value)`` tuples to preserve field order as
        required by ``/files`` and ``/stt``), raw bytes responses (read via
        ``response.content``), query parameters (*params*), extra *headers*,
        and per-call *timeout*.

        HTTP 2xx responses (including 202 Accepted for video polling) are
        returned directly. Status codes ``>= 400`` and ``httpx2`` transport
        failures raise mapped :class:`ai.errors.ProviderAPIError` exceptions.
        Pass *model_id* when a 404 should map to
        :class:`ai.errors.ProviderModelNotFoundError`.
        """
        request_headers = self._build_headers(headers)
        effective_timeout: Any = (
            httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
        )
        try:
            response = await self._http.request(
                method,
                self.url(path),
                json=json,
                data=data,
                files=files,
                params=params,
                headers=request_headers,
                timeout=effective_timeout,
            )
        except httpx.HTTPError as exc:
            raise errors.map_transport_error(
                exc, provider=self.provider
            ) from exc

        if response.status_code >= 400:
            try:
                await response.aread()
            except httpx.HTTPError as exc:
                raise errors.map_transport_error(
                    exc, provider=self.provider
                ) from exc
            raise errors.map_http_error(
                response,
                provider=self.provider,
                model_id=model_id,
            )
        return response

    @asynccontextmanager
    async def stream_events(
        self,
        path: str,
        *,
        json: Any,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: httpx.Timeout | float | None = None,
        model_id: str | None = None,
    ) -> AsyncIterator[AsyncIterator[dict[str, Any]]]:
        """Open a streaming ``POST`` SSE request and yield decoded JSON events.

        The HTTP status is checked before yielding, so non-2xx responses raise
        a mapped :class:`ai.errors.ProviderStatusError` prior to entering the
        caller's stream loop (before ``StreamStart`` is emitted).

        Events are parsed with ``httpx2.EventSource(response,
        max_event_size=None)`` so large ``response.completed`` payloads (such
        as inline base64 images) are not truncated. Empty frames and ``[DONE]``
        sentinels are ignored. Malformed JSON raises
        :class:`ai.errors.ProviderResponseError`. Mid-stream transport or
        timeout errors raise :class:`ai.errors.ProviderConnectionError` or
        :class:`ai.errors.ProviderTimeoutError`.
        """
        request_headers = self._build_headers(
            headers, default_accept="text/event-stream"
        )
        effective_timeout: Any = (
            httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
        )

        async def _iter_events(
            response: httpx.Response,
        ) -> AsyncIterator[dict[str, Any]]:
            try:
                async for sse in httpx.EventSource(
                    response, max_event_size=None
                ):
                    if not sse.data or sse.data == "[DONE]":
                        continue
                    try:
                        payload = _decode_event_json(sse.data)
                    except ValueError as exc:
                        # Omit raw sse.data from body: truncated response.*
                        # frames can carry echoed MCP authorization/headers.
                        raise ai_errors.ProviderResponseError(
                            str(exc),
                            provider=self.provider,
                        ) from exc
                    yield payload
            except httpx.HTTPError as exc:
                raise errors.map_transport_error(
                    exc, provider=self.provider
                ) from exc

        try:
            async with self._http.stream(
                "POST",
                self.url(path),
                json=json,
                params=params,
                headers=request_headers,
                timeout=effective_timeout,
            ) as response:
                if not response.is_success:
                    await response.aread()
                    raise errors.map_http_error(
                        response,
                        provider=self.provider,
                        model_id=model_id,
                    )
                yield _iter_events(response)
        except httpx.HTTPError as exc:
            raise errors.map_transport_error(
                exc, provider=self.provider
            ) from exc


def _decode_event_json(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON in xAI event stream") from exc
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object in xAI event stream")
    return value


__all__ = ["XAIClient"]
