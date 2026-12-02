"""Provider error contract through real SDKs and mock HTTP transports."""
# ruff: noqa: E501

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator
from typing import Any

import httpx2 as httpx
import pytest

import ai
from ai import errors
from ai.ops import experimental as decisions
from ai.providers import openai, typesafe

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
]

# Gateway
_GATEWAY_BODY = {"error": {"type": "rate_limit_exceeded", "message": "failed"}}
_GATEWAY_TEXT = b'data: {"type":"text-start","id":"t"}\n\ndata: {"type":"text-delta","id":"t","delta":"Hi"}\n\n'
_GATEWAY_TIMEOUT = httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Body(_GATEWAY_TEXT, httpx.ReadTimeout))
_GATEWAY = [
    Case("gateway", 429, E.ProviderRateLimitError, True, retry_after=None),
    Case("gateway", _GATEWAY_TIMEOUT, E.ProviderTimeoutError, True, retry_after=None, context_status=408, last_event="TextDelta"),
]

# TypeSafe
_TYPESAFE_BODY = {"error": {"message": "failed"}}
_TYPESAFE = [
    Case("typesafe", 401, E.ProviderAuthenticationError, False, retry_after=None, operation="list"),
    Case("typesafe", 401, E.ProviderAuthenticationError, False, retry_after=None, operation="decide"),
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
