from __future__ import annotations

import json
import pickle
from collections.abc import AsyncIterator
from typing import Any

import httpx2 as httpx
import pytest

import ai
from ai.providers.xai import client as client_module


class _FaultyBody(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes | type[httpx.TransportError]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            if isinstance(chunk, type):
                raise chunk("stream failed")
            yield chunk


def _client(
    handler: Any,
    *,
    api_key: str | None = "xai-test",
    headers: dict[str, str] | None = None,
) -> client_module.XAIClient:
    return client_module.XAIClient(
        base_url="https://xai.test/v1",
        api_key=api_key,
        headers=headers,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


@pytest.mark.parametrize(
    ("status", "body", "expected_cls", "expected_msg", "expected_code"),
    [
        (
            400,
            {"code": "invalid-argument", "error": "Bad temperature value"},
            ai.ProviderBadRequestError,
            "Bad temperature value",
            "invalid-argument",
        ),
        (
            422,
            {"error": "Failed to deserialize the JSON body: missing `input`"},
            ai.ProviderUnprocessableEntityError,
            "Failed to deserialize the JSON body: missing `input`",
            None,
        ),
        (
            429,
            {
                "error": {
                    "message": "Rate limit reached",
                    "type": "rate_limit_error",
                    "code": "rate_limit_exceeded",
                    "param": "model",
                }
            },
            ai.ProviderRateLimitError,
            "Rate limit reached",
            "rate_limit_exceeded",
        ),
        (
            422,
            "Failed to deserialize the JSON body: missing field `language`",
            ai.ProviderUnprocessableEntityError,
            "Failed to deserialize the JSON body: missing field `language`",
            None,
        ),
        (
            500,
            "",
            ai.ProviderInternalServerError,
            "HTTP 500 Internal Server Error",
            None,
        ),
    ],
)
async def test_http_error_body_shapes(
    status: int,
    body: Any,
    expected_cls: type[ai.ProviderStatusError],
    expected_msg: str,
    expected_code: str | None,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    client = _client(_handler)
    with pytest.raises(expected_cls) as exc_info:
        await client.request("POST", "/responses", json={})

    exc = exc_info.value
    assert type(exc) is expected_cls
    assert exc.message == expected_msg
    assert exc.code == expected_code
    assert exc.provider == "xai"
    assert exc.http_context is not None
    assert exc.http_context.status_code == status


async def test_wrong_key_400_maps_to_authentication_error() -> None:
    client = _client(
        lambda _: httpx.Response(
            400,
            json={
                "code": "invalid-argument",
                "error": (
                    "Incorrect API key provided. You can obtain an API key "
                    "from https://console.x.ai."
                ),
            },
        )
    )

    with pytest.raises(ai.ProviderAuthenticationError) as exc_info:
        await client.request("GET", "/models")

    exc = exc_info.value
    assert type(exc) is ai.ProviderAuthenticationError
    assert exc.is_retryable is False
    assert exc.code == "invalid-argument"
    assert exc.http_context is not None
    assert exc.http_context.status_code == 400


async def test_404_with_and_without_model_id() -> None:
    client = _client(
        lambda _: httpx.Response(
            404, json={"code": "not-found", "error": "Not found"}
        )
    )

    with pytest.raises(ai.ProviderModelNotFoundError) as with_id:
        await client.request("GET", "/models/grok-99", model_id="grok-99")
    assert with_id.value.model_id == "grok-99"

    with pytest.raises(ai.ProviderNotFoundError) as without_id:
        await client.request("GET", "/files/missing")
    assert type(without_id.value) is ai.ProviderNotFoundError


@pytest.mark.parametrize(
    ("status", "expected_cls", "retryable"),
    [
        (401, ai.ProviderAuthenticationError, False),
        (403, ai.ProviderPermissionDeniedError, False),
        (408, ai.ProviderStatusError, True),
        (409, ai.ProviderConflictError, True),
        (413, ai.ProviderRequestTooLargeError, False),
        (429, ai.ProviderRateLimitError, True),
        (500, ai.ProviderInternalServerError, True),
        (503, ai.ProviderServiceUnavailableError, True),
        (504, ai.ProviderDeadlineExceededError, True),
        (529, ai.ProviderOverloadedError, True),
    ],
)
async def test_http_status_matrix(
    status: int,
    expected_cls: type[ai.ProviderStatusError],
    retryable: bool,
) -> None:
    client = _client(lambda _: httpx.Response(status, json={"error": "boom"}))

    with pytest.raises(expected_cls) as exc_info:
        await client.request("GET", "/models")

    assert type(exc_info.value) is expected_cls
    assert exc_info.value.is_retryable is retryable


async def test_retry_after_and_request_id_headers() -> None:
    client = _client(
        lambda _: httpx.Response(
            429,
            json={"error": "slow down"},
            headers={"Retry-After": "12", "x-request-id": "req-1"},
        )
    )
    with pytest.raises(ai.ProviderRateLimitError) as exc_info:
        await client.request("POST", "/responses", json={})
    assert exc_info.value.retry_after == 12.0
    assert exc_info.value.request_id == "req-1"

    trace_client = _client(
        lambda _: httpx.Response(
            429,
            text="slow down",
            headers={"retry-after-ms": "1500", "x-trace-id": "trace-2"},
        )
    )
    with pytest.raises(ai.ProviderRateLimitError) as trace_exc:
        await trace_client.request("POST", "/tts", json={})
    assert trace_exc.value.retry_after == 1.5
    assert trace_exc.value.request_id == "trace-2"


@pytest.mark.parametrize(
    ("exc_cls", "expected_cls"),
    [
        (httpx.ConnectError, ai.ProviderConnectionError),
        (httpx.ReadTimeout, ai.ProviderTimeoutError),
    ],
)
async def test_request_transport_errors(
    exc_cls: type[httpx.TransportError],
    expected_cls: type[ai.ProviderAPIError],
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        raise exc_cls("network broke")

    client = _client(_handler)
    with pytest.raises(expected_cls) as exc_info:
        await client.request("GET", "/models")

    assert type(exc_info.value) is expected_cls
    assert exc_info.value.is_retryable is True
    assert exc_info.value.http_context is None


async def test_http_202_returns_response_without_error() -> None:
    client = _client(
        lambda _: httpx.Response(202, json={"status": "pending", "progress": 1})
    )
    response = await client.request("GET", "/videos/req-1")
    assert response.status_code == 202
    assert response.json() == {"status": "pending", "progress": 1}

    empty_client = _client(lambda _: httpx.Response(202, content=b""))
    empty_response = await empty_client.request("GET", "/videos/req-2")
    assert empty_response.status_code == 202
    assert empty_response.content == b""


async def test_multipart_preserves_field_order_and_raw_bytes_response() -> None:
    captured_body: bytes = b""

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = request.content
        return httpx.Response(
            200,
            content=b"\x00\x01\x02audio-bytes",
            headers={"content-type": "audio/mpeg"},
        )

    client = _client(_handler)
    response = await client.request(
        "POST",
        "/files",
        files=[
            ("expires_after", (None, "3600")),
            ("file", ("sample.txt", b"hello", "text/plain")),
        ],
    )

    body_text = captured_body.decode("latin1")
    assert body_text.find('name="expires_after"') < body_text.find(
        'name="file"'
    )
    assert response.content == b"\x00\x01\x02audio-bytes"


async def test_request_params_headers_override_and_timeout() -> None:
    seen_url: str = ""
    seen_headers: dict[str, str] = {}
    seen_timeout: Any = None

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_url, seen_timeout
        seen_url = str(request.url)
        seen_headers.update(dict(request.headers))
        seen_timeout = request.extensions.get("timeout")
        return httpx.Response(200, json={"ok": True})

    client = _client(
        _handler,
        api_key="default-key",
        headers={"X-Base": "1", "X-Shared": "from-provider"},
    )
    await client.request(
        "GET",
        "/models",
        params={"limit": "10"},
        headers={"authorization": "Bearer call-key", "x-shared": "from-call"},
        timeout=15.0,
    )

    assert seen_url == "https://xai.test/v1/models?limit=10"
    assert seen_headers["authorization"] == "Bearer call-key"
    assert seen_headers["x-base"] == "1"
    assert seen_headers["x-shared"] == "from-call"
    assert seen_timeout == {
        "connect": 15.0,
        "read": 15.0,
        "write": 15.0,
        "pool": 15.0,
    }


async def test_stream_events_decodes_sse_and_ignores_done() -> None:
    # > 1 MiB payload exceeds httpx2's default EventSource max_event_size.
    big_payload = "x" * (1024 * 1024 + 4096)
    completed_json = json.dumps(
        {"type": "response.completed", "blob": big_payload}
    )
    sse = (
        "event: response.created\n"
        'data: {"type": "response.created", "sequence_number": 0}\n\n'
        "data: \n\n"
        "event: response.completed\n"
        f"data: {completed_json}\n\n"
        "data: [DONE]\n\n"
    ).encode()

    client = _client(
        lambda _: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse,
        )
    )

    received: list[dict[str, Any]] = []
    async with client.stream_events(
        "/responses", json={"model": "grok-4.7", "stream": True}
    ) as events:
        async for event in events:
            received.append(event)

    assert len(received) == 2
    assert received[0] == {"type": "response.created", "sequence_number": 0}
    assert received[1]["type"] == "response.completed"
    assert len(received[1]["blob"]) == len(big_payload)


async def test_stream_events_raises_http_error_before_yield() -> None:
    entered = False
    client = _client(
        lambda _: httpx.Response(
            404,
            json={"code": "not-found", "error": "model missing"},
        )
    )

    with pytest.raises(ai.ProviderModelNotFoundError) as exc_info:
        async with client.stream_events(
            "/responses", json={"model": "bad"}, model_id="bad"
        ) as events:
            entered = True
            async for _ in events:
                pass

    assert entered is False
    assert exc_info.value.model_id == "bad"


@pytest.mark.parametrize("raw_data", ["{bad json", "[1, 2, 3]"])
async def test_stream_events_bad_json_raises_response_error(
    raw_data: str,
) -> None:
    client = _client(
        lambda _: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=f"data: {raw_data}\n\n".encode(),
        )
    )

    with pytest.raises(ai.ProviderResponseError):
        async with client.stream_events("/responses", json={}) as events:
            async for _ in events:
                pass


async def test_stream_events_bad_json_omits_raw_frame_body() -> None:
    secret = "Bearer sk-mcp-secret-truncated"
    truncated = (
        '{"type":"response.created","response":{"tools":['
        f'{{"type":"mcp","authorization":"{secret}"'
    )
    client = _client(
        lambda _: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=f"event: response.created\ndata: {truncated}\n\n".encode(),
        )
    )

    with pytest.raises(ai.ProviderResponseError) as exc_info:
        async with client.stream_events("/responses", json={}) as events:
            async for _ in events:
                pass

    exc = exc_info.value
    assert exc.body is None
    assert secret not in str(exc)
    assert secret not in repr(exc)
    assert secret.encode() not in pickle.dumps(exc)


@pytest.mark.parametrize(
    ("fault", "expected_cls"),
    [
        (httpx.ReadError, ai.ProviderConnectionError),
        (httpx.ReadTimeout, ai.ProviderTimeoutError),
    ],
)
async def test_stream_events_mid_stream_transport_error(
    fault: type[httpx.TransportError],
    expected_cls: type[ai.ProviderAPIError],
) -> None:
    body = _FaultyBody(
        b'event: response.created\ndata: {"type": "response.created"}\n\n',
        fault,
    )
    client = _client(
        lambda _: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=body,
        )
    )

    seen: list[str] = []
    with pytest.raises(expected_cls) as exc_info:
        async with client.stream_events("/responses", json={}) as events:
            async for event in events:
                seen.append(event["type"])

    assert seen == ["response.created"]
    assert type(exc_info.value) is expected_cls
    assert exc_info.value.is_retryable is True
