"""OpenAI stream failure details and terminal-event handling."""

from __future__ import annotations

import json

import httpx2 as httpx
import openai as openai_sdk
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

import ai
from ai import errors
from ai.providers import openai
from ai.telemetry import otel


@pytest.mark.parametrize("event_type", ["error", "response.failed"])
@pytest.mark.parametrize(
    ("code", "error_cls"),
    [
        ("rate_limit_exceeded", errors.ProviderRateLimitError),
        ("invalid_prompt", errors.ProviderBadRequestError),
        ("unknown", errors.ProviderInternalServerError),
    ],
)
async def test_responses_failure_details(
    event_type: str, code: str, error_cls: type[errors.ProviderAPIError]
) -> None:
    error = {"code": code, "message": "Provider explanation"}
    event = (
        {"type": event_type, **error}
        if event_type == "error"
        else {"type": event_type, "response": {"error": error}}
    )
    body = f"event: {event_type}\ndata: {json.dumps(event)}\n\n"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, text=body
            )
        )
    ) as client:
        provider = ai.get_provider("openai", api_key="k", client=client)
        with pytest.raises(error_cls) as caught:
            await ai.generate(
                ai.Model(id="test-model", provider=provider),
                [ai.user_message("Hi")],
            )
    assert caught.value.message == "Provider explanation"
    assert caught.value.code == code
    assert caught.value.provider == "openai"


async def test_chat_usage_after_finish_reason() -> None:
    chunks = [
        {
            "id": "chat_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Hi"},
                    "finish_reason": "stop",
                }
            ],
        },
        {
            "id": "chat_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 5,
                "total_tokens": 8,
            },
        },
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, text=body
            )
        )
    ) as client:
        provider = ai.get_provider(
            "openai",
            api_key="k",
            client=client,
            protocol=openai.OpenAIChatCompletionsProtocol(),
        )
        result = await ai.generate(
            ai.Model(id="test-model", provider=provider),
            [ai.user_message("Hi")],
        )
    assert result.text == "Hi"
    assert result.usage is not None
    assert result.usage.input_tokens == 3
    assert result.usage.output_tokens == 5


async def test_nested_response_error_is_raised_by_sdk() -> None:
    body = (
        'event: error\ndata: {"type":"error","error":'
        '{"code":"invalid_prompt","message":"Wrong input"}}\n\n'
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, text=body
            )
        )
    ) as client:
        sdk = openai_sdk.AsyncOpenAI(api_key="k", http_client=client)
        stream = await sdk.responses.create(
            model="test-model", input="Hi", stream=True
        )
        received = []
        with pytest.raises(openai_sdk.APIError) as sdk_error:
            async for event in stream:
                received.append(event)
        assert received == []
        assert sdk_error.value.code == "invalid_prompt"
        provider = ai.get_provider("openai", api_key="k", client=client)
        with pytest.raises(errors.ProviderInternalServerError) as caught:
            await ai.generate(
                ai.Model(id="test-model", provider=provider),
                [ai.user_message("Hi")],
            )
    assert isinstance(caught.value.__cause__, openai_sdk.APIError)
    assert caught.value.code == "invalid_prompt"
    assert caught.value.is_retryable is True


@pytest.mark.parametrize(
    "event_type", ["response.completed", "response.incomplete"]
)
@pytest.mark.parametrize(
    ("code", "error_cls"),
    [
        (None, errors.ProviderInternalServerError),
        ("rate_limit_exceeded", errors.ProviderRateLimitError),
        ("invalid_prompt", errors.ProviderBadRequestError),
    ],
)
async def test_completed_event_with_failed_status(
    event_type: str, code: str | None, error_cls: type[errors.ProviderAPIError]
) -> None:
    # The SDK accepts a terminal event whose payload has a different status.
    event = {
        "type": event_type,
        "response": {
            "status": "failed",
            "error": {"code": code, "message": "Provider explanation"},
        },
    }
    body = f"event: {event_type}\ndata: {json.dumps(event)}\n\n"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, text=body
            )
        )
    ) as client:
        provider = ai.get_provider("openai", api_key="k", client=client)
        with pytest.raises(error_cls) as caught:
            await ai.generate(
                ai.Model(id="test-model", provider=provider),
                [ai.user_message("Hi")],
            )
    assert type(caught.value) is error_cls
    assert caught.value.code == code
    assert caught.value.message == "Provider explanation"


async def test_response_failed_without_error_omits_output_content() -> None:
    marker = "SECRET-OUTPUT"
    event = {
        "type": "response.failed",
        "response": {
            "status": "failed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": marker}],
                }
            ],
        },
    }
    body = f"event: response.failed\ndata: {json.dumps(event)}\n\n"
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    adapter = otel.OtelAdapter(
        tracer_provider=tracer_provider, capture_content=False
    )
    ai.telemetry.register(adapter)
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    text=body,
                )
            )
        ) as client:
            provider = ai.get_provider("openai", api_key="k", client=client)
            with pytest.raises(errors.ProviderInternalServerError) as caught:
                await ai.generate(
                    ai.Model(id="test-model", provider=provider),
                    [ai.user_message("Hi")],
                )
    finally:
        ai.telemetry.unregister(adapter)
    assert type(caught.value) is errors.ProviderInternalServerError
    assert marker not in str(caught.value)
    spans = exporter.get_finished_spans()
    assert spans
    for span in spans:
        assert marker not in (span.status.description or "")
        for value in (span.attributes or {}).values():
            assert marker not in str(value)
