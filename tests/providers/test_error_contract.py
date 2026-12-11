"""Provider error contract through real SDKs and HTTP transports."""
# ruff: noqa: E501

from __future__ import annotations

import asyncio
import dataclasses
import ssl
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import anyio
import httpx2 as httpx
import pytest

import ai
from ai import errors
from ai.ops import experimental as decisions
from ai.providers import openai, typesafe
from ai.providers.ai_gateway import GatewayV3Protocol, GatewayV4Protocol

E = errors


@dataclasses.dataclass
class Case:
    wire: str
    response: int | httpx.Response | type[httpx.TransportError]
    error: type[E.ProviderAPIError]
    retryable: bool
    retry_after: float | None = 12
    model_id: str | None = "test-model"
    operation: str = "stream"
    body: object | None = None
    headers: dict[str, str] | None = None
    context_status: int | None = None
    last_event: str | None = None


class Body(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes | type[httpx.TransportError]) -> None:
        self.chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            if isinstance(chunk, type):
                raise chunk("failed")
            yield chunk


_HTTP = [
    (400, E.ProviderBadRequestError, False),
    (401, E.ProviderAuthenticationError, False),
    (403, E.ProviderPermissionDeniedError, False),
    (404, E.ProviderModelNotFoundError, False),
    (408, E.ProviderStatusError, True),
    (409, E.ProviderConflictError, True),
    (413, E.ProviderRequestTooLargeError, False),
    (422, E.ProviderUnprocessableEntityError, False),
    (429, E.ProviderRateLimitError, True),
    (500, E.ProviderInternalServerError, True),
]

# Each wire owns its body and rows; keep the rows on one line.
# fmt: off
# OpenAI Responses
_RESPONSES_BODY = {"error": {"message": "failed"}}
_RESPONSES = [Case("responses", *row) for row in _HTTP] + [
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","code":"invalid_api_key","message":"failed"}\n\n'), E.ProviderAuthenticationError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: response.completed\ndata: {"type":"response.completed","response":{"status":"failed"}}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","code":"unsupported_image_media_type","message":"failed"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","code":"empty_image_file","message":"failed"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","code":"failed_to_download_image","message":"failed"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"rate_limit_exceeded"}\n\n'), E.ProviderRateLimitError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"invalid_prompt"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":null}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"server_error"}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"future_error"}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"invalid_image"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"invalid_image_format"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"invalid_base64_image"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"invalid_image_url"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"image_too_large"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"image_too_small"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"image_parse_error"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"image_content_policy_violation"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"invalid_image_mode"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"image_file_too_large"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","message":"failed","code":"image_file_not_found"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: response.failed\ndata: {"type":"response.failed","response":{"status":"failed","error":{"code":"invalid_prompt","message":"failed"}}}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: response.failed\ndata: {"type":"response.failed","response":{"status":"failed"}}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: response.failed\ndata: {"type":"response.failed","response":{"id":"resp_1","status":"failed","error":{"message":"failed","code":"rate_limit_exceeded"}}}\n\n'), E.ProviderRateLimitError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: response.failed\ndata: {"type":"response.failed","response":{"id":"resp_1","status":"failed","error":{"message":"failed","code":"server_error"}}}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_1","delta":"Hi"}\n\nevent: error\ndata: {"type":"error","message":"failed"}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="TextDelta"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_1","delta":"Hi"}\n\n'), E.ProviderIncompleteResponseError, True, retry_after=None, last_event="TextEnd"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b''), E.ProviderIncompleteResponseError, True, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: response.failed\ndata: {"type":"response.failed","response":{"status":"failed","error":{"message":"failed","code":"invalid_api_key","type":"invalid_request_error"}}}\n\n'), E.ProviderAuthenticationError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"message":"failed","code":"data_residency_mismatch","type":"error"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"message":"failed","code":"bio_policy","type":"error"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"message":"failed","code":"misalignment_policy_violation","type":"error"}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'data: {bad json\n\n'), E.ProviderResponseError, False, retry_after=None, last_event="StreamStart"),
    Case("responses", 503, E.ProviderServiceUnavailableError, True),
    Case("responses", 504, E.ProviderDeadlineExceededError, True),
    Case("responses", 529, E.ProviderOverloadedError, True),
    Case("responses", 400, E.ProviderRateLimitError, True, body={"error": {"message": "wait", "code": "rate_limit_exceeded"}}),
    Case("responses", 404, E.ProviderRateLimitError, True, body={"error": {"message": "wait", "code": "rate_limit_exceeded"}}),
    Case("responses", 404, E.ProviderNotFoundError, False, model_id=None),
    Case("responses", httpx.ConnectError, E.ProviderConnectionError, True, retry_after=None),
    Case("responses", httpx.ReadTimeout, E.ProviderTimeoutError, True, retry_after=None),
    Case("responses", 401, E.ProviderAuthenticationError, False, operation="generate"),
    Case("responses", 429, E.ProviderRateLimitError, True, retry_after=1.5, body={"error": {"message": "wait"}}, headers={"retry-after-ms": "1500"}),
]

# OpenAI Chat
_CHAT_BODY = {"error": {"message": "failed"}}
_CHAT = [Case("chat", *row) for row in _HTTP] + [
    Case("chat", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b""), E.ProviderIncompleteResponseError, True, retry_after=None, last_event="StreamStart"),
    Case("chat", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'data: {"id":"chat_1","object":"chat.completion.chunk","created":0,"model":"test-model","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n'), E.ProviderIncompleteResponseError, True, retry_after=None, last_event="TextDelta"),
    Case("chat", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'data: {"error":{"message":"failed","code":"invalid_api_key","type":"invalid_request_error"}}\n\n'), E.ProviderAuthenticationError, False, retry_after=None, last_event="StreamStart"),
    Case("chat", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'data: {"error":{"message":"failed","code":null,"type":"invalid_request_error"}}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("chat", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'data: {bad json\n\n'), E.ProviderResponseError, False, retry_after=None, last_event="StreamStart"),
    Case("chat", 503, E.ProviderServiceUnavailableError, True),
    Case("chat", 504, E.ProviderDeadlineExceededError, True),
    Case("chat", 529, E.ProviderOverloadedError, True),
    Case("chat", 400, E.ProviderRateLimitError, True, body={"error": {"message": "wait", "code": "rate_limit_exceeded"}}),
    Case("chat", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'data: {"error":{"message":"failed","code":"rate_limit_exceeded"}}\n\n'), E.ProviderRateLimitError, True, retry_after=None, last_event="StreamStart"),
    Case("chat", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'data: {"error":{"message":"failed","code":null}}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("chat", 404, E.ProviderRateLimitError, True, body={"error": {"message": "wait", "code": "rate_limit_exceeded"}}),
    Case("chat", 404, E.ProviderNotFoundError, False, model_id=None),
    Case("chat", httpx.ConnectError, E.ProviderConnectionError, True, retry_after=None),
    Case("chat", httpx.ReadTimeout, E.ProviderTimeoutError, True, retry_after=None),
]

# fmt: on


@pytest.mark.parametrize("chat", [False, True])
async def test_openai_wrong_stream_params_type(chat: bool) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: pytest.fail("no request expected")
        )
    ) as client:
        provider = ai.get_provider(
            "openai",
            api_key="k",
            client=client,
            protocol=openai.OpenAIChatCompletionsProtocol() if chat else None,
        )
        params: Any = object()
        message = (
            "openai stream params must be InferenceRequestParams"
            if chat
            else "openai responses stream params must be InferenceRequestParams"
        )
        with pytest.raises(TypeError, match=f"^{message}$"):
            async with ai.stream(
                ai.Model(id="test-model", provider=provider),
                [ai.user_message("Hi")],
                params=params,
            ) as stream:
                async for _ in stream:
                    pass


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("operation", ["stream", "generate"])
@pytest.mark.parametrize(
    "config",
    [
        "default",
        "http_client",
        "base_url",
        "env_base_url",
        "deepseek",
        "other_header",
    ],
)
async def test_openai_missing_key(
    chat: bool, operation: str, config: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    if config == "env_base_url":
        monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")

    async def no_send(*args: Any, **kwargs: Any) -> None:
        pytest.fail("missing credentials must fail before HTTP send")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_send)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: pytest.fail("no request expected")
        )
    ) as client:
        provider = ai.get_provider(
            "deepseek" if config == "deepseek" else "openai",
            base_url="http://127.0.0.1:1234/v1"
            if config == "base_url"
            else None,
            client=client if config == "http_client" else None,
            headers={"X-Org": "o"} if config == "other_header" else None,
            protocol=openai.OpenAIChatCompletionsProtocol()
            if chat
            else openai.OpenAIResponsesProtocol(),
        )
        model = ai.Model(id="test-model", provider=provider)
        try:
            with pytest.raises(E.ProviderNotConfiguredError) as caught:
                if operation == "generate":
                    await ai.generate(model, [ai.user_message("Hi")])
                else:
                    async with ai.stream(
                        model, [ai.user_message("Hi")]
                    ) as stream:
                        async for _ in stream:
                            pass
        finally:
            await provider.aclose()
    assert caught.value.provider == (
        "deepseek" if config == "deepseek" else "openai"
    )
    assert caught.value.is_retryable is False


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("operation", ["stream", "generate"])
@pytest.mark.parametrize(
    "custom",
    [
        "sdk_client",
        "base_url",
        "headers",
        "lower_headers",
        "request_headers",
        "openai_env",
        "deepseek_env",
    ],
)
async def test_openai_custom_auth_without_key(
    chat: bool, operation: str, custom: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openai as openai_sdk

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    if custom == "openai_env":
        monkeypatch.setenv("OPENAI_API_KEY", "token")
    if custom == "deepseek_env":
        monkeypatch.setenv("DEEPSEEK_API_KEY", "token")
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            401, json={"error": {"message": "mock rejection"}}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as client:

        async def token() -> str:
            return "token"

        sdk_client = openai_sdk.AsyncOpenAI(api_key=token, http_client=client)
        provider = ai.get_provider(
            "deepseek" if custom == "deepseek_env" else "openai",
            base_url="https://provider.test" if custom == "base_url" else None,
            client=sdk_client if custom == "sdk_client" else client,
            headers={
                "authorization"
                if custom == "lower_headers"
                else "Authorization": "Bearer token"
            }
            if custom in {"base_url", "headers", "lower_headers"}
            else None,
            protocol=openai.OpenAIChatCompletionsProtocol()
            if chat
            else openai.OpenAIResponsesProtocol(),
        )
        model = ai.Model(id="test-model", provider=provider)
        params = (
            ai.InferenceRequestParams(
                extra_headers={"Authorization": "Bearer token"}
            )
            if custom == "request_headers"
            else None
        )
        with pytest.raises(E.ProviderAuthenticationError):
            if operation == "generate":
                await ai.generate(model, [ai.user_message("Hi")], params=params)
            else:
                async with ai.stream(
                    model, [ai.user_message("Hi")], params=params
                ) as stream:
                    async for _ in stream:
                        pass
    assert len(requests) == 1
    assert requests[0].headers["authorization"] == "Bearer token"


# fmt: off
# Anthropic
_ANTHROPIC_BODY = {"type": "error", "error": {"type": "api_error", "message": "failed"}}
_ANTHROPIC = [Case("anthropic", *row) for row in _HTTP] + [
    Case("anthropic", 404, E.ProviderNotFoundError, False, model_id=None, body={"type": "error", "error": {"type": "not_found_error", "message": "failed"}}),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"authentication_error","message":"failed"}}\n\n'), E.ProviderAuthenticationError, False, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"permission_error","message":"failed"}}\n\n'), E.ProviderPermissionDeniedError, False, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"rate_limit_error","message":"failed"}}\n\n'), E.ProviderRateLimitError, True, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"timeout_error","message":"failed"}}\n\n'), E.ProviderDeadlineExceededError, True, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"failed"}}\n\n'), E.ProviderOverloadedError, True, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"unknown_error","message":"failed"}}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"invalid_request_error","message":"failed"}}\n\n'), E.ProviderBadRequestError, False, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"not_found_error","message":"failed"}}\n\n'), E.ProviderNotFoundError, False, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"failed"}}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: error\ndata: {"type":"error","error":{"type":"billing_error","message":"failed"}}\n\n'), E.ProviderStatusError, False, retry_after=None, last_event="StreamStart"),
    Case("anthropic", 422, E.ProviderUnprocessableEntityError, False, body={"type": "error", "error": {"type": "invalid_request_error", "message": "failed"}}),
    Case("anthropic", 422, E.ProviderUnprocessableEntityError, False, body={"type": "error", "error": {"type": "not_found_error", "message": "failed"}}),
    Case("anthropic", 422, E.ProviderUnprocessableEntityError, False, body={"type": "error", "error": {"type": "billing_error", "message": "failed"}}),
    Case("anthropic", 422, E.ProviderUnprocessableEntityError, False, body={"type": "error", "error": {"type": "api_error", "message": "failed"}}),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: message_start\ndata: {broken\n\n'), E.ProviderResponseError, False, retry_after=None, last_event="StreamStart"),
    Case("anthropic", 500, E.ProviderAuthenticationError, False, body={"type": "error", "error": {"type": "authentication_error", "message": "failed"}}),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Body(b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"test-model","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\nevent: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\nevent: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n', httpx.ReadError)), E.ProviderConnectionError, True, retry_after=None, last_event="TextDelta"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Body(b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"test-model","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\nevent: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\nevent: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n', httpx.ReadTimeout)), E.ProviderTimeoutError, True, retry_after=None, last_event="TextDelta"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"test-model","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\nevent: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\nevent: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n'), E.ProviderIncompleteResponseError, True, retry_after=None, last_event="TextDelta"),
    Case("anthropic", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b''), E.ProviderIncompleteResponseError, True, retry_after=None, last_event="StreamStart"),
]

# Gateway
_GATEWAY_BODY = {"error": {"type": "rate_limit_exceeded", "message": "failed"}}
_GATEWAY_TEXT = b'data: {"type":"text-start","id":"t"}\n\ndata: {"type":"text-delta","id":"t","delta":"Hi"}\n\n'
_GATEWAY_TIMEOUT = httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Body(_GATEWAY_TEXT, httpx.ReadTimeout))
_GATEWAY = [
    Case("gateway", 429, E.ProviderRateLimitError, True),
    Case("gateway", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text='data: not JSON\n\n'), E.ProviderResponseError, False, retry_after=None, last_event="StreamStart"),
    Case("gateway", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text='data: {"type":"error","error":{"message":"bad key","type":"authentication_error"}}\n\n'), E.ProviderAuthenticationError, False, retry_after=None, last_event="StreamStart"),
    Case("gateway", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text='data: {"type":"error","error":{"message":"wait","statusCode":429}}\n\n'), E.ProviderRateLimitError, True, retry_after=None, last_event="StreamStart"),
    Case("gateway", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text='data: {"type":"error","error":"failed"}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("gateway", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text='data: {"type":"finish","finishReason":"error"}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamStart"),
    Case("gateway", httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text='data: {"type":"finish","finishReason":"stop"}\n\ndata: {"type":"error","error":"failed"}\n\n'), E.ProviderInternalServerError, True, retry_after=None, last_event="StreamEnd"),
    Case("gateway", 400, E.ProviderBadRequestError, False, body={"error": {"type": "invalid_request_error", "message": "failed"}}),
    Case("gateway", 401, E.ProviderAuthenticationError, False, body={"error": {"type": "authentication_error", "message": "failed"}}),
    Case("gateway", 404, E.ProviderModelNotFoundError, False, body={"error": {"type": "model_not_found", "message": "failed"}}),
    Case("gateway", 400, E.ProviderBadRequestError, False, body={"error": {"type": "unknown", "message": "failed"}}),
    Case("gateway", 403, E.ProviderPermissionDeniedError, False, body={"error": {"type": "unknown", "message": "failed"}}),
    Case("gateway", 503, E.ProviderServiceUnavailableError, True, body={"error": {"type": "unknown", "message": "failed"}}),
    Case("gateway", 500, E.ProviderAuthenticationError, False, body={"error": {"type": "authentication_error", "message": "failed"}}),
    Case("gateway", 500, E.ProviderBadRequestError, False, body={"error": {"type": "invalid_request_error", "message": "failed"}}),
    Case("gateway", 400, E.ProviderRateLimitError, True, body={"error": {"type": "rate_limit_exceeded", "message": "failed"}}),
    Case("gateway", 404, E.ProviderModelNotFoundError, False, model_id=None, body={"error": {"type": "model_not_found", "message": "failed"}}),
    Case("gateway", httpx.Response(500, text="not JSON"), E.ProviderInternalServerError, True, retry_after=None, context_status=500),
    Case("gateway", 429, E.ProviderRateLimitError, True, body="not JSON"),
    Case("gateway", httpx.ConnectError, E.ProviderConnectionError, True, retry_after=None),
    Case("gateway", httpx.ReadTimeout, E.ProviderTimeoutError, True, retry_after=None),
    Case("gateway", _GATEWAY_TIMEOUT, E.ProviderTimeoutError, True, retry_after=None, last_event="TextDelta"),
]


@pytest.mark.parametrize("operation", ["stream", "generate"])
@pytest.mark.parametrize("extra_headers", [None, {}, {"Authorization": "Bearer per-request"}])
async def test_gateway_missing_credential(
    monkeypatch: pytest.MonkeyPatch, operation: str, extra_headers: dict[str, str] | None
) -> None:
    for name in ("AI_GATEWAY_API_KEY", "VERCEL", "VERCEL_OIDC_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    requests: list[httpx.Request] = []

    async def send(self: httpx.AsyncClient, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        assert extra_headers
        requests.append(request)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, request=request, text='data: {"type":"finish","finishReason":"stop"}\n\n')

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    provider = ai.get_provider("vercel")
    model = ai.Model(id="test-model", provider=provider)
    params = ai.InferenceRequestParams(extra_headers=extra_headers)
    try:
        if operation == "generate":
            await ai.generate(model, [ai.user_message("Hi")], params=params)
        else:
            async with ai.stream(model, [ai.user_message("Hi")], params=params) as stream:
                async for _ in stream:
                    pass
    except errors.ProviderNotConfiguredError as exc:
        assert not extra_headers
        assert type(exc) is errors.ProviderNotConfiguredError
        assert exc.provider == "ai-gateway"
    else:
        assert extra_headers
    finally:
        await provider.aclose()
    assert len(requests) == (1 if extra_headers else 0)
    if extra_headers:
        assert requests[0].headers["Authorization"] == "Bearer per-request"


# TypeSafe
_TYPESAFE_BODY = {"error": {"message": "failed"}}
_TYPESAFE = [
    Case("typesafe", 401, E.ProviderAuthenticationError, False, retry_after=12, operation="list"),
    Case("typesafe", 401, E.ProviderAuthenticationError, False, retry_after=12, operation="decide"),
    Case("typesafe", 429, E.ProviderRateLimitError, True, operation="decide"),
    Case("typesafe", 503, E.ProviderServiceUnavailableError, True, retry_after=0, operation="decide", headers={"Retry-After": "0"}),
    Case("typesafe", 404, E.ProviderModelNotFoundError, False, operation="decide"),
    Case("typesafe", httpx.Response(200, json={"model": "jev-1.13.0"}, headers={"Retry-After": "12"}), E.ProviderResponseError, False, operation="decide"),
]
# fmt: on


@pytest.mark.parametrize(
    ("case", "body"),
    [
        (case, body)
        for cases, body in [
            (_RESPONSES, _RESPONSES_BODY),
            (_CHAT, _CHAT_BODY),
            (_ANTHROPIC, _ANTHROPIC_BODY),
            (_GATEWAY, _GATEWAY_BODY),
            (_TYPESAFE, _TYPESAFE_BODY),
        ]
        for case in cases
    ],
)
async def test_error_contract(case: Case, body: object) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(case.response, type):
            raise case.response("failed", request=request)
        if isinstance(case.response, httpx.Response):
            return case.response
        headers = (
            {"Retry-After": "12"} if case.headers is None else case.headers
        )
        return httpx.Response(
            case.response,
            json=body if case.body is None else case.body,
            headers={**headers, "x-should-retry": "false"},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as client:
        if case.wire == "typesafe":
            provider: ai.Provider[Any] = typesafe.TypeSafeProvider(
                api_key_value="k", client=client
            )
        else:
            provider = ai.get_provider(
                {
                    "responses": "openai",
                    "chat": "openai",
                    "gateway": "vercel",
                }.get(case.wire, case.wire),
                api_key="k",
                base_url="https://provider.test",
                client=client,
                protocol=openai.OpenAIChatCompletionsProtocol()
                if case.wire == "chat"
                else None,
            )
        last_event = None
        with pytest.raises(case.error) as caught:
            model = ai.Model(
                id=case.model_id or "test-model", provider=provider
            )
            if case.model_id is None or case.operation == "list":
                await provider.list_models()
            elif case.operation == "decide":
                await decisions.decide(
                    model,
                    "state",
                    {"q": decisions.PredicateQuestion(instructions="?")},
                )
            elif case.operation == "generate":
                await ai.generate(model, [ai.user_message("Hi")])
            else:
                assert case.operation == "stream"
                async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                    async for event in stream:
                        last_event = type(event).__name__
    exc = caught.value
    assert type(exc) is case.error
    assert exc.is_retryable is case.retryable
    assert exc.retry_after == case.retry_after
    status = (
        case.response if isinstance(case.response, int) else case.context_status
    )
    assert (exc.http_context and exc.http_context.status_code) == status
    assert last_event == case.last_event


async def test_anthropic_local_json_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from ai.types import messages

    async def no_request(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("request must not be sent")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    ) as client:
        provider = ai.get_provider("anthropic", api_key="k", client=client)
        model = ai.Model(id="test-model", provider=provider)
        history = [
            messages.Message(
                role="assistant",
                parts=[
                    messages.BuiltinToolCallPart(
                        tool_call_id="t",
                        tool_name="web_search",
                        tool_args="{broken",
                    ),
                    messages.BuiltinToolReturnPart(
                        tool_call_id="t", tool_name="web_search", result="x"
                    ),
                ],
            )
        ]
        with pytest.raises(json.JSONDecodeError) as caught:
            async with ai.stream(model, history) as stream:
                async for _ in stream:
                    pass
        assert type(caught.value) is json.JSONDecodeError


@pytest.mark.parametrize("operation", ["stream", "generate"])
async def test_anthropic_missing_key(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)

    async def no_request(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("request must not be sent")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_request)
    provider = ai.get_provider("anthropic")
    model = ai.Model(id="test-model", provider=provider)
    try:
        with pytest.raises(E.ProviderNotConfiguredError) as caught:
            if operation == "generate":
                await ai.generate(model, [ai.user_message("Hi")])
            else:
                async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                    async for _ in stream:
                        pass
        assert type(caught.value) is E.ProviderNotConfiguredError
        assert caught.value.provider == "anthropic"
    finally:
        await provider.aclose()


@pytest.mark.parametrize(
    "custom",
    [
        "sdk",
        "http",
        "base_url",
        "env_base_url",
        "headers",
        "extra_headers",
        "extra_other",
    ],
)
async def test_anthropic_custom_auth(
    custom: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import anthropic

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "failed"},
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as client:
        sdk_client = anthropic.AsyncAnthropic(
            api_key="key",
            http_client=cast(Any, client),
        )
        kwargs: dict[str, Any] = {}
        if custom == "sdk":
            kwargs["client"] = sdk_client
        else:
            # Route SDK-owned clients through the mock, too.
            send = client.send

            async def mock_send(
                self: Any, request: httpx.Request, **options: Any
            ) -> httpx.Response:
                return await send(request, **options)

            monkeypatch.setattr(httpx.AsyncClient, "send", mock_send)
            if custom == "http":
                kwargs["client"] = client
            if custom == "base_url":
                kwargs["base_url"] = "https://provider.test"
            if custom == "env_base_url":
                monkeypatch.setenv(
                    "ANTHROPIC_BASE_URL", "https://provider.test"
                )
            if custom == "headers":
                kwargs["headers"] = {"Authorization": "Bearer token"}
        provider = ai.get_provider("anthropic", **kwargs)
        model = ai.Model(id="test-model", provider=provider)
        params = (
            ai.InferenceRequestParams(
                extra_headers={"X-Api-Key": "key"}
                if custom == "extra_headers"
                else {"X-Foo": "value"}
            )
            if custom in {"extra_headers", "extra_other"}
            else None
        )
        expected = (
            E.ProviderBadRequestError
            if custom in {"sdk", "headers", "extra_headers"}
            else E.ProviderNotConfiguredError
        )
        with pytest.raises(expected) as caught:
            async with ai.stream(
                model, [ai.user_message("Hi")], params=params
            ) as stream:
                async for _ in stream:
                    pass
        assert type(caught.value) is expected
        if expected is E.ProviderNotConfiguredError:
            assert requests == []
        else:
            assert len(requests) == 1


async def test_anthropic_wrong_params_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_request(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("request must not be sent")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_request)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    ) as client:
        provider = ai.get_provider("anthropic", api_key="key", client=client)
        model = ai.Model(id="test-model", provider=provider)
        wrong_params: Any = {"temperature": 0}
        with pytest.raises(
            TypeError,
            match=r"^anthropic stream params must be InferenceRequestParams$",
        ) as caught:
            async with ai.stream(
                model, [ai.user_message("Hi")], params=wrong_params
            ) as stream:
                async for _ in stream:
                    pass
        assert type(caught.value) is TypeError


@pytest.mark.parametrize(
    ("provider_name", "protocol", "frame"),
    [
        ("vercel", GatewayV3Protocol(), _GATEWAY_TEXT),
        ("vercel", GatewayV4Protocol(), _GATEWAY_TEXT),
        (
            "openai",
            openai.OpenAIChatCompletionsProtocol(),
            b'data: {"id":"chat_1","object":"chat.completion.chunk","created":0,"model":"test-model","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n',
        ),
        (
            "openai",
            None,
            b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Hi","item_id":"msg_1","output_index":0,"content_index":0,"sequence_number":1}\n\n',
        ),
        (
            "anthropic",
            None,
            b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"test-model","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\nevent: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\nevent: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n',
        ),
    ],
    ids=["gateway-v3", "gateway-v4", "chat", "responses", "anthropic"],
)
@pytest.mark.parametrize(
    ("failure", "expected", "retryable"),
    [
        ("SSLV3_ALERT_BAD_RECORD_MAC", E.ProviderConnectionError, True),
        ("TLSV1_ALERT_INTERNAL_ERROR", E.ProviderConnectionError, True),
        (ssl.SSLEOFError, E.ProviderConnectionError, True),
        (ssl.SSLSyscallError, E.ProviderConnectionError, True),
        (ssl.SSLZeroReturnError, E.ProviderConnectionError, True),
        (ssl.SSLWantWriteError, E.ProviderConnectionError, True),
        (anyio.EndOfStream, E.ProviderConnectionError, True),
        (httpx.ReadError, E.ProviderConnectionError, True),
        (httpx.RemoteProtocolError, E.ProviderConnectionError, True),
        (httpx.ReadTimeout, E.ProviderTimeoutError, True),
        (ssl.SSLCertVerificationError, E.ProviderConnectionError, False),
        ("cert-cause", E.ProviderConnectionError, False),
        ("cert-context", E.ProviderConnectionError, False),
        ("WRONG_VERSION_NUMBER", E.ProviderConnectionError, False),
        (httpx.LocalProtocolError, E.ProviderConnectionError, False),
        (httpx.UnsupportedProtocol, E.ProviderConnectionError, False),
        (httpx.SSEError, E.ProviderResponseError, False),
        (httpx.DecodingError, E.ProviderResponseError, False),
    ],
)
async def test_midstream_transport_error(
    provider_name: str,
    protocol: ai.ProviderProtocol[Any] | None,
    frame: bytes,
    failure: str | type[Exception],
    expected: type[E.ProviderAPIError],
    retryable: bool,
) -> None:
    if failure in ("cert-cause", "cert-context"):
        original: Exception = httpx.ConnectError("TLS connection failed")
        cert = ssl.SSLCertVerificationError("invalid certificate")
        if failure == "cert-cause":
            original.__cause__ = cert
        else:
            original.__context__ = cert
    elif isinstance(failure, str):
        tls = ssl.SSLError(ssl.SSL_ERROR_SSL, f"[SSL: {failure}] TLS failure")
        tls.reason = failure
        original = tls
    else:
        original = failure("interrupted stream")

    class InterruptedBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield frame
            raise original

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=InterruptedBody(),
            )
        )
    ) as client:
        provider = ai.get_provider(provider_name, api_key="k", client=client)
        model = ai.Model(id="test-model", provider=provider)
        if protocol is not None:
            model = model.with_protocol(protocol)
        saw_text = False
        with pytest.raises(expected) as caught:
            async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                async for event in stream:
                    if isinstance(event, ai.types.events.TextDelta):
                        saw_text = True

    assert saw_text
    assert type(caught.value) is expected
    assert caught.value.is_retryable is retryable
    cause = caught.value.__cause__
    while cause is not None and cause is not original:
        cause = cause.__cause__
    assert cause is original


@pytest.mark.parametrize(
    ("provider_name", "protocol"),
    [
        ("vercel", GatewayV3Protocol()),
        ("vercel", GatewayV4Protocol()),
        ("openai", openai.OpenAIChatCompletionsProtocol()),
        ("openai", None),
        ("anthropic", None),
    ],
    ids=["gateway-v3", "gateway-v4", "chat", "responses", "anthropic"],
)
async def test_https_stream_read_timeout(
    provider_name: str, protocol: ai.ProviderProtocol[Any] | None
) -> None:
    pem = Path(__file__).with_name("fixtures") / "loopback-tls.pem"
    server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_tls.load_cert_chain(pem)

    async def stall(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            await writer.drain()
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(stall, "127.0.0.1", 0, ssl=server_tls)
    async with server:
        port = server.sockets[0].getsockname()[1]
        async with httpx.AsyncClient(
            verify=ssl.create_default_context(cafile=str(pem)),
            timeout=httpx.Timeout(5, read=0.2),
            trust_env=False,
        ) as client:
            provider = ai.get_provider(
                provider_name,
                api_key="test-key",
                base_url=f"https://127.0.0.1:{port}",
                client=client,
            )
            model = ai.Model(id="test-model", provider=provider)
            if protocol is not None:
                model = model.with_protocol(protocol)
            with pytest.raises(E.ProviderTimeoutError) as caught:
                async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                    async for _ in stream:
                        pass

    assert caught.value.is_retryable is True
    cause = caught.value.__cause__
    while cause is not None and not isinstance(cause, httpx.ReadTimeout):
        cause = cause.__cause__
    assert isinstance(cause, httpx.ReadTimeout)
    context = cause.__context__
    while context is not None and not isinstance(context, ssl.SSLWantReadError):
        context = context.__context__
    assert isinstance(context, ssl.SSLWantReadError)


@pytest.mark.parametrize("operation", ["decide", "list"])
@pytest.mark.parametrize(
    ("failure", "wrapper", "expected", "retryable"),
    [
        (
            ssl.SSLCertVerificationError,
            httpx.ConnectError,
            E.ProviderConnectionError,
            False,
        ),
        (
            "WRONG_VERSION_NUMBER",
            httpx.ConnectError,
            E.ProviderConnectionError,
            False,
        ),
        (ssl.SSLEOFError, httpx.ReadError, E.ProviderConnectionError, True),
        (
            "SSLV3_ALERT_BAD_RECORD_MAC",
            httpx.ReadError,
            E.ProviderConnectionError,
            True,
        ),
        (
            "TLSV1_ALERT_INTERNAL_ERROR",
            httpx.ReadError,
            E.ProviderConnectionError,
            True,
        ),
        (
            ssl.SSLCertVerificationError,
            None,
            E.ProviderConnectionError,
            False,
        ),
        (ssl.SSLEOFError, None, E.ProviderConnectionError, True),
        (anyio.EndOfStream, None, E.ProviderConnectionError, True),
        (
            ssl.SSLWantReadError,
            httpx.ReadTimeout,
            E.ProviderTimeoutError,
            True,
        ),
    ],
)
async def test_typesafe_transport_error(
    operation: str,
    failure: str | type[Exception],
    wrapper: type[httpx.TransportError] | None,
    expected: type[E.ProviderAPIError],
    retryable: bool,
) -> None:
    import typesafe_sdk

    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(failure, str):
            tls = ssl.SSLError(
                ssl.SSL_ERROR_SSL, f"[SSL: {failure}] TLS failure"
            )
            tls.reason = failure
            original: Exception = tls
        else:
            original = failure("TLS failure")
        if wrapper is None:
            raise original
        raise wrapper("request failed", request=request) from original

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as client:
        provider = typesafe.TypeSafeProvider(
            client=typesafe_sdk.AsyncTypeSafeClient(
                api_key="test-key",
                http_client=client,
                retry=typesafe_sdk.RetryPolicy(max_retries=0),
            )
        )
        with pytest.raises(expected) as caught:
            if operation == "list":
                await provider.list_models()
            else:
                await decisions.decide(
                    ai.Model(id="test-model", provider=provider),
                    "state",
                    {"q": decisions.PredicateQuestion(instructions="?")},
                )
    assert type(caught.value) is expected
    assert caught.value.is_retryable is retryable


@pytest.mark.parametrize(
    "provider_name", ["vercel", "openai", "anthropic", "typesafe"]
)
@pytest.mark.parametrize(
    ("wrapper", "cause_cls", "expected"),
    [
        (httpx.ReadTimeout, TimeoutError, E.ProviderTimeoutError),
        (httpx.ConnectError, ConnectionRefusedError, E.ProviderConnectionError),
    ],
)
async def test_transport_error_in_except_block_ignores_outer_context(
    provider_name: str,
    wrapper: type[httpx.TransportError],
    cause_cls: type[Exception],
    expected: type[E.ProviderAPIError],
) -> None:
    import typesafe_sdk

    def handler(request: httpx.Request) -> httpx.Response:
        try:
            raise cause_cls("fallback failed")
        except cause_cls as cause:
            raise wrapper("fallback failed", request=request) from cause

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as client:
        if provider_name == "typesafe":
            provider: ai.Provider[Any] = typesafe.TypeSafeProvider(
                client=typesafe_sdk.AsyncTypeSafeClient(
                    api_key="test-key",
                    http_client=client,
                    retry=typesafe_sdk.RetryPolicy(max_retries=0),
                )
            )
        else:
            provider = ai.get_provider(
                provider_name, api_key="k", client=client
            )

        try:
            raise ssl.SSLCertVerificationError("primary bad certificate")
        except ssl.SSLCertVerificationError:
            with pytest.raises(expected) as caught:
                await provider.list_models()

    assert type(caught.value) is expected
    assert caught.value.is_retryable is True
