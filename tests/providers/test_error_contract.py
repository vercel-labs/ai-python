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
    Case("responses", 404, E.ProviderNotFoundError, False, model_id=None),
    Case("responses", httpx.ConnectError, E.ProviderConnectionError, True, retry_after=None),
    Case("responses", httpx.ReadTimeout, E.ProviderTimeoutError, True, retry_after=None),
    Case("responses", 401, E.ProviderAuthenticationError, False, operation="generate"),
    Case("responses", 429, E.ProviderRateLimitError, True, retry_after=1.5, body={"error": {"message": "wait"}}, headers={"retry-after-ms": "1500"}),
]

# OpenAI Chat
_CHAT_BODY = {"error": {"message": "failed"}}
_CHAT = [Case("chat", *row) for row in _HTTP] + [
    Case("chat", 404, E.ProviderNotFoundError, False, model_id=None),
    Case("chat", httpx.ConnectError, E.ProviderConnectionError, True, retry_after=None),
    Case("chat", httpx.ReadTimeout, E.ProviderTimeoutError, True, retry_after=None),
]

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
