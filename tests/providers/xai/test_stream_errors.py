"""Stream error handling tests for xAI Responses."""

from __future__ import annotations

import json
import pickle
from collections.abc import AsyncIterator

import httpx2 as httpx
import pytest

import ai
from ai import errors as ai_errors
from ai.providers import xai


class _FaultyStream(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes | type[httpx.TransportError]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            if isinstance(chunk, type):
                raise chunk("stream broke")
            yield chunk


def _model(response: httpx.Response) -> ai.Model:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: response)
        ),
    )
    return ai.Model(id="grok-4.7", provider=provider)


async def test_wrong_key_400_raises_auth_error_before_stream_start() -> None:
    model = _model(
        httpx.Response(
            400,
            json={
                "code": "invalid-argument",
                "error": "Incorrect API key provided.",
            },
        )
    )
    seen: list[str] = []
    with pytest.raises(ai_errors.ProviderAuthenticationError) as caught:
        async with ai.stream(model, [ai.user_message("hi")]) as s:
            async for ev in s:
                seen.append(type(ev).__name__)
    assert seen == []
    assert caught.value.is_retryable is False
    assert caught.value.http_context is not None
    assert caught.value.http_context.status_code == 400


@pytest.mark.parametrize(
    ("sse_payload", "expected_cls", "retryable", "expected_last"),
    [
        (
            b"event: error\n"
            b'data: {"type":"error","code":"rate_limit_exceeded",'
            b'"message":"slow down"}\n\n',
            ai_errors.ProviderRateLimitError,
            True,
            "StreamStart",
        ),
        (
            b"event: error\n"
            b'data: {"type":"error","code":"insufficient_quota",'
            b'"message":"out of credit"}\n\n',
            ai_errors.ProviderRateLimitError,
            False,
            "StreamStart",
        ),
        (
            b"event: error\n"
            b'data: {"type":"error","code":"overloaded_error",'
            b'"message":"overloaded"}\n\n',
            ai_errors.ProviderOverloadedError,
            True,
            "StreamStart",
        ),
        (
            b"event: response.failed\n"
            b'data: {"type":"response.failed","response":{"status":"failed",'
            b'"error":{"code":"invalid_api_key","message":"bad key"}}}\n\n',
            ai_errors.ProviderAuthenticationError,
            False,
            "StreamStart",
        ),
        (
            b"event: response.failed\n"
            b'data: {"type":"response.failed","response":{"status":"failed",'
            b'"error":{"code":"context_length_exceeded",'
            b'"message":"too long"}}}\n\n',
            ai_errors.ProviderBadRequestError,
            False,
            "StreamStart",
        ),
        (
            b"event: response.completed\n"
            b'data: {"type":"response.completed",'
            b'"response":{"status":"failed"}}\n\n',
            ai_errors.ProviderInternalServerError,
            True,
            "StreamStart",
        ),
        (
            b"event: response.output_text.delta\n"
            b'data: {"type":"response.output_text.delta",'
            b'"item_id":"m1","delta":"Hi"}\n\n'
            b"event: error\n"
            b'data: {"type":"error","code":"server_error",'
            b'"message":"boom"}\n\n',
            ai_errors.ProviderInternalServerError,
            True,
            "TextDelta",
        ),
    ],
)
async def test_sse_error_and_failed_events(
    sse_payload: bytes,
    expected_cls: type[ai_errors.ProviderAPIError],
    retryable: bool,
    expected_last: str,
) -> None:
    model = _model(
        httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_payload,
        )
    )
    last_event: str | None = None
    with pytest.raises(expected_cls) as caught:
        async with ai.stream(model, [ai.user_message("hi")]) as s:
            async for ev in s:
                last_event = type(ev).__name__
    assert type(caught.value) is expected_cls
    assert caught.value.is_retryable is retryable
    assert last_event == expected_last


async def test_truncated_stream_without_terminal_event_raises_incomplete() -> (
    None
):
    model = _model(
        httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=(
                b"event: response.output_text.delta\n"
                b'data: {"type":"response.output_text.delta",'
                b'"item_id":"m1","delta":"Hi"}\n\n'
            ),
        )
    )
    last_event: str | None = None
    with pytest.raises(ai_errors.ProviderIncompleteResponseError) as caught:
        async with ai.stream(model, [ai.user_message("hi")]) as s:
            async for ev in s:
                last_event = type(ev).__name__
    assert caught.value.is_retryable is True
    assert last_event == "TextEnd"


async def test_truncated_stream_closes_text_and_reasoning_only_not_tools() -> (
    None
):
    sse = (
        b"event: response.output_item.added\n"
        b'data: {"type":"response.output_item.added","output_index":0,"item":'
        b'{"id":"rs_1","type":"reasoning","summary":[]}}\n\n'
        b"event: response.output_item.added\n"
        b'data: {"type":"response.output_item.added","output_index":1,"item":'
        b'{"id":"fc_1","call_id":"call_1","type":"function_call",'
        b'"name":"get_weather","arguments":""}}\n\n'
        b"event: response.output_item.added\n"
        b'data: {"type":"response.output_item.added","output_index":2,"item":'
        b'{"id":"ws_1","type":"web_search_call","status":"in_progress"}}\n\n'
        b"event: response.output_text.delta\n"
        b'data: {"type":"response.output_text.delta","item_id":"m1",'
        b'"output_index":3,"delta":"Hi"}\n\n'
    )
    model = _model(
        httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse,
        )
    )
    seen: list[str] = []
    with pytest.raises(ai_errors.ProviderIncompleteResponseError):
        async with ai.stream(model, [ai.user_message("hi")]) as s:
            async for ev in s:
                seen.append(type(ev).__name__)

    assert "TextEnd" in seen
    assert "ReasoningEnd" in seen
    assert "ToolEnd" not in seen
    assert "BuiltinToolEnd" not in seen
    assert "BuiltinToolResult" not in seen


@pytest.mark.parametrize(
    ("fault", "expected_cls"),
    [
        (httpx.ReadError, ai_errors.ProviderConnectionError),
        (httpx.ReadTimeout, ai_errors.ProviderTimeoutError),
    ],
)
async def test_mid_stream_transport_errors(
    fault: type[httpx.TransportError],
    expected_cls: type[ai_errors.ProviderAPIError],
) -> None:
    body = _FaultyStream(
        b"event: response.output_text.delta\n"
        b'data: {"type":"response.output_text.delta",'
        b'"item_id":"m1","delta":"Hi"}\n\n',
        fault,
    )
    model = _model(
        httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=body,
        )
    )
    last_event: str | None = None
    with pytest.raises(expected_cls) as caught:
        async with ai.stream(model, [ai.user_message("hi")]) as s:
            async for ev in s:
                last_event = type(ev).__name__
    assert type(caught.value) is expected_cls
    assert caught.value.is_retryable is True
    assert last_event == "TextDelta"


@pytest.mark.parametrize(
    ("code", "expected_cls", "retryable"),
    [
        ("404", ai_errors.ProviderModelNotFoundError, False),
        ("503", ai_errors.ProviderServiceUnavailableError, True),
        ("not-found", ai_errors.ProviderModelNotFoundError, False),
        (
            "unauthenticated:no-credentials",
            ai_errors.ProviderAuthenticationError,
            False,
        ),
        ("permission-denied", ai_errors.ProviderPermissionDeniedError, False),
        ("resource-exhausted", ai_errors.ProviderRateLimitError, True),
        ("deadline-exceeded", ai_errors.ProviderDeadlineExceededError, True),
        ("unavailable", ai_errors.ProviderServiceUnavailableError, True),
        ("internal", ai_errors.ProviderInternalServerError, True),
        ("unknown_future_code", ai_errors.ProviderInternalServerError, True),
    ],
)
async def test_sse_numeric_and_grpc_error_codes(
    code: str,
    expected_cls: type[ai_errors.ProviderAPIError],
    retryable: bool,
) -> None:
    event = {"type": "error", "code": code, "message": "stream failure"}
    sse = f"event: error\ndata: {json.dumps(event)}\n\n".encode()
    model = _model(
        httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse,
        )
    )
    with pytest.raises(expected_cls) as caught:
        async with ai.stream(model, [ai.user_message("hi")]) as s:
            async for _ in s:
                pass
    exc = caught.value
    assert type(exc) is expected_cls
    assert exc.is_retryable is retryable
    if expected_cls is ai_errors.ProviderModelNotFoundError:
        assert isinstance(exc, ai_errors.ProviderModelNotFoundError)
        assert exc.model_id == "grok-4.7"


@pytest.mark.parametrize("with_error_obj", [True, False])
async def test_response_failed_does_not_leak_echoed_mcp_secrets(
    with_error_obj: bool,
) -> None:
    auth_secret = "Bearer sk-mcp-secret-auth-123"
    header_secret = "sk-mcp-secret-header-456"
    response_obj: dict[str, object] = {
        "id": "r1",
        "status": "failed",
        "tools": [
            {
                "type": "mcp",
                "server_url": "https://mcp.example.com/mcp",
                "server_label": "x",
                "authorization": auth_secret,
                "headers": {"X-Api-Secret": header_secret},
            }
        ],
    }
    if with_error_obj:
        response_obj["error"] = {
            "code": "server_error",
            "message": "upstream failed",
        }
    failed = {
        "type": "response.failed",
        "sequence_number": 3,
        "response": response_obj,
    }
    sse = f"event: response.failed\ndata: {json.dumps(failed)}\n\n".encode()
    model = _model(
        httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse,
        )
    )
    tool = xai.tools.mcp(
        server_url="https://mcp.example.com/mcp",
        server_label="x",
        authorization=auth_secret,
        headers={"X-Api-Secret": header_secret},
    )

    with pytest.raises(ai_errors.ProviderInternalServerError) as caught:
        await ai.generate(model, [ai.user_message("hi")], tools=[tool])

    exc = caught.value
    if with_error_obj:
        assert exc.body == {
            "code": "server_error",
            "message": "upstream failed",
        }
    else:
        assert exc.body is None
    body_json = json.dumps(exc.body)
    pickled = pickle.dumps(exc)
    for secret in (auth_secret, header_secret):
        assert secret not in str(exc)
        assert secret not in repr(exc)
        assert secret not in body_json
        assert secret.encode() not in pickled
