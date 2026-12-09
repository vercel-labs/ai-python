"""Gateway stream failures through both public protocol paths."""

from __future__ import annotations

from typing import Any

import httpx2 as httpx
import pytest

import ai
from ai.providers.ai_gateway import GatewayV3Protocol, GatewayV4Protocol

from .conftest import SSE_HEADERS, sse


@pytest.mark.parametrize("protocol", [GatewayV3Protocol, GatewayV4Protocol])
@pytest.mark.parametrize(
    ("parts", "last_event"),
    [
        ([{"type": "error", "error": "failed"}], "StreamStart"),
        ([{"type": "finish", "finishReason": "error"}], "StreamStart"),
        (
            [
                {
                    "type": "finish",
                    "finishReason": {"unified": "error", "raw": "failed"},
                }
            ],
            "StreamStart",
        ),
        (
            [
                {"type": "finish", "finishReason": "stop"},
                {"type": "error", "error": "failed"},
            ],
            "StreamEnd",
        ),
    ],
)
async def test_stream_failure(
    protocol: type[GatewayV3Protocol] | type[GatewayV4Protocol],
    parts: list[dict[str, Any]],
    last_event: str,
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers=SSE_HEADERS, text=sse(*parts)
            )
        )
    ) as client:
        provider = ai.get_provider("vercel", api_key="k", client=client)
        model = ai.Model(id="openai/gpt-5", provider=provider).with_protocol(
            protocol()
        )
        last = None
        with pytest.raises(ai.ProviderInternalServerError) as caught:
            async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                async for event in stream:
                    last = type(event).__name__
    assert type(caught.value) is ai.ProviderInternalServerError
    assert caught.value.is_retryable is True
    assert caught.value.retry_after is None
    assert caught.value.http_context is None
    assert last == last_event


@pytest.mark.parametrize("protocol", [GatewayV3Protocol, GatewayV4Protocol])
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            {
                "message": "bad key",
                "type": "authentication_error",
                "statusCode": 500,
            },
            ai.ProviderAuthenticationError,
        ),
        (
            {"message": "wait", "type": "rate_limit_exceeded"},
            ai.ProviderRateLimitError,
        ),
        (
            {"message": "bad input", "type": "invalid_request_error"},
            ai.ProviderBadRequestError,
        ),
        (
            {"message": "missing", "type": "model_not_found"},
            ai.ProviderModelNotFoundError,
        ),
        (
            {
                "message": "overloaded",
                "type": "provider_overloaded",
                "statusCode": 503,
            },
            ai.ProviderServiceUnavailableError,
        ),
        (
            {
                "message": "unavailable",
                "type": "internal_server_error",
                "statusCode": 503,
            },
            ai.ProviderServiceUnavailableError,
        ),
        (
            {"message": "failed", "type": "internal_server_error"},
            ai.ProviderInternalServerError,
        ),
        (
            {"type": "rate_limit_exceeded"},
            ai.ProviderInternalServerError,
        ),
        (
            {"type": "rate_limit_exceeded", "statusCode": 401},
            ai.ProviderAuthenticationError,
        ),
        (
            {"message": "bad key", "statusCode": 401},
            ai.ProviderAuthenticationError,
        ),
        (
            {"message": "unknown", "statusCode": "401"},
            ai.ProviderInternalServerError,
        ),
        (
            {"message": "unknown", "statusCode": 200},
            ai.ProviderInternalServerError,
        ),
        (
            {"message": "unknown", "statusCode": True},
            ai.ProviderInternalServerError,
        ),
    ],
)
async def test_structured_stream_error(
    protocol: type[GatewayV3Protocol] | type[GatewayV4Protocol],
    error: dict[str, Any],
    expected: type[ai.ProviderAPIError],
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers=SSE_HEADERS,
                text=sse({"type": "error", "error": error}),
            )
        )
    ) as client:
        model = ai.Model(
            id="test",
            provider=ai.get_provider("vercel", api_key="k", client=client),
        ).with_protocol(protocol())
        with pytest.raises(expected) as caught:
            async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                async for _ in stream:
                    pass
    assert type(caught.value) is expected
    assert caught.value.is_retryable is expected.is_retryable
    assert caught.value.http_context is None


@pytest.mark.parametrize("protocol", [GatewayV3Protocol, GatewayV4Protocol])
@pytest.mark.parametrize(
    ("status", "expected", "retryable"),
    [
        (408, ai.ProviderStatusError, True),
        (400, ai.ProviderBadRequestError, False),
    ],
)
async def test_structured_stream_error_status_retryable(
    protocol: type[GatewayV3Protocol] | type[GatewayV4Protocol],
    status: int,
    expected: type[ai.ProviderAPIError],
    retryable: bool,
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers=SSE_HEADERS,
                text=sse(
                    {
                        "type": "error",
                        "error": {"message": "failed", "statusCode": status},
                    }
                ),
            )
        )
    ) as client:
        model = ai.Model(
            id="test",
            provider=ai.get_provider("vercel", api_key="k", client=client),
        ).with_protocol(protocol())
        with pytest.raises(expected) as caught:
            async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                async for _ in stream:
                    pass
    assert type(caught.value) is expected
    assert caught.value.is_retryable is retryable
    assert caught.value.http_context is None


@pytest.mark.parametrize("protocol", [GatewayV3Protocol, GatewayV4Protocol])
@pytest.mark.parametrize("operation", ["stream", "video"])
async def test_malformed_stream_frame(
    protocol: type[GatewayV3Protocol] | type[GatewayV4Protocol],
    operation: str,
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers=SSE_HEADERS, text="data: not JSON\n\n"
            )
        )
    ) as client:
        model = ai.Model(
            id="test",
            provider=ai.get_provider("vercel", api_key="k", client=client),
        ).with_protocol(protocol())
        with pytest.raises(ai.ProviderResponseError) as caught:
            if operation == "video":
                await ai.ops.generate_video(model, "Hi")
            else:
                async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                    async for _ in stream:
                        pass
    assert type(caught.value) is ai.ProviderResponseError
    assert caught.value.is_retryable is False
    assert caught.value.http_context is None


@pytest.mark.parametrize("protocol", [GatewayV3Protocol, GatewayV4Protocol])
async def test_wrong_stream_params_with_key(
    protocol: type[GatewayV3Protocol] | type[GatewayV4Protocol],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_request(*args: Any, **kwargs: Any) -> httpx.Response:
        pytest.fail("Invalid params must fail before a request")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_request)
    provider = ai.get_provider("vercel", api_key="k")
    model = ai.Model(id="test", provider=provider).with_protocol(protocol())
    params: Any = object()
    try:
        with pytest.raises(
            TypeError,
            match=r"^ai-gateway stream params must be InferenceRequestParams$",
        ):
            async with ai.stream(
                model, [ai.user_message("Hi")], params=params
            ) as stream:
                async for _ in stream:
                    pass
    finally:
        await provider.aclose()


@pytest.mark.parametrize("protocol", [GatewayV3Protocol, GatewayV4Protocol])
@pytest.mark.parametrize(
    "frame", ["retry: 3000\n\n", "event: ping\n\n", "id: 1\n\n", "data:\n\n"]
)
async def test_data_less_stream_frame(
    protocol: type[GatewayV3Protocol] | type[GatewayV4Protocol],
    frame: str,
) -> None:
    body = frame + sse(
        {"type": "text-start", "id": "t"},
        {"type": "text-delta", "id": "t", "delta": "Hi"},
        {"type": "finish", "finishReason": "stop"},
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, headers=SSE_HEADERS, text=body)
        )
    ) as client:
        model = ai.Model(
            id="test",
            provider=ai.get_provider("vercel", api_key="k", client=client),
        ).with_protocol(protocol())
        result = await ai.generate(model, [ai.user_message("Hi")])
    assert result.text == "Hi"
