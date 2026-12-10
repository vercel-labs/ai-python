"""Tests for tool results including multipart ContentOutput in xAI Responses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import httpx2 as httpx

import ai
from ai.types import messages as messages_

PLAIN_SSE = (
    Path(__file__).parent / "fixtures" / "responses_plain_text.sse"
).read_bytes()


async def _send_tool_result(
    result: Any,
    *,
    result_kind: Literal["error", "json", "special"] = "json",
) -> Any:
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=PLAIN_SSE,
        )

    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    model = ai.Model(id="grok-4.20-0309-non-reasoning", provider=provider)
    msgs = [
        ai.user_message("Run tool"),
        messages_.Message(
            role="assistant",
            parts=[
                messages_.ToolCallPart(
                    tool_call_id="call-1",
                    tool_name="read",
                    tool_args="{}",
                    provider_metadata={"xai": {"item_id": "fc_1"}},
                )
            ],
        ),
        messages_.Message(
            role="tool",
            parts=[
                messages_.ToolResultPart(
                    tool_call_id="call-1",
                    tool_name="read",
                    result=result,
                    result_kind=result_kind,
                )
            ],
        ),
    ]
    async with ai.stream(model, msgs) as s:
        async for _ in s:
            pass
    tool_output_item = captured[0]["input"][-1]
    assert tool_output_item["type"] == "function_call_output"
    assert tool_output_item["call_id"] == "call-1"
    return tool_output_item["output"]


async def test_scalar_and_json_tool_results() -> None:
    assert await _send_tool_result("hello") == "hello"
    assert await _send_tool_result(None) == ""
    assert await _send_tool_result({"k": "v"}) == '{"k":"v"}'
    assert await _send_tool_result([1, 2]) == "[1,2]"
    assert await _send_tool_result("boom", result_kind="error") == "boom"


async def test_multipart_text_and_image_tool_result() -> None:
    fp = messages_.FilePart(
        data="iVBORw0KGgo=",
        media_type="image/png",
        provider_metadata={"xai": {"image_detail": "high"}},
    )
    output = await _send_tool_result(
        messages_.ContentOutput(
            value=[messages_.TextPart(text="Image loaded"), fp]
        ),
        result_kind="special",
    )
    assert output == [
        {"type": "input_text", "text": "Image loaded"},
        {
            "type": "input_image",
            "image_url": "data:image/png;base64,iVBORw0KGgo=",
            "detail": "high",
        },
    ]


async def test_multipart_file_parts_in_tool_result() -> None:
    pdf_inline = messages_.FilePart(
        data=b"%PDF-1.4",
        media_type="application/pdf",
        filename="doc.pdf",
    )
    pdf_id = messages_.FilePart(
        data=b"%PDF-1.4",
        media_type="application/pdf",
        provider_metadata={"xai": {"file_id": "file_abc"}},
    )
    output = await _send_tool_result(
        messages_.ContentOutput(value=[pdf_inline, pdf_id]),
        result_kind="special",
    )
    assert output[0]["type"] == "input_file"
    assert output[0]["filename"] == "doc.pdf"
    assert output[0]["file_data"].startswith("data:application/pdf;base64,")
    assert output[1] == {"type": "input_file", "file_id": "file_abc"}
