"""Stream replay tests for xAI Responses using real API captures."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pydantic

import ai
from ai.providers import xai
from ai.types import events as events_
from ai.types import messages as messages_

FIXTURES = Path(__file__).parent / "fixtures"


class _Address(pydantic.BaseModel):
    city: str
    zip_code: str | None = None


class _Person(pydantic.BaseModel):
    name: str
    nickname: str | None = None
    address: _Address


def _make_model(
    *sse_payloads: bytes,
    captured_requests: list[dict[str, Any]] | None = None,
) -> ai.Model:
    queue = list(sse_payloads)

    def _handler(request: httpx.Request) -> httpx.Response:
        if captured_requests is not None:
            captured_requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=queue.pop(0),
        )

    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    return ai.Model(id="grok-4.20-0309-non-reasoning", provider=provider)


async def test_plain_text_stream_usage_and_metadata() -> None:
    sse = (FIXTURES / "responses_plain_text.sse").read_bytes()
    model = _make_model(sse)

    seen: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("Count 1 to 5")]) as s:
        async for ev in s:
            seen.append(ev)

    assert isinstance(seen[0], events_.StreamStart)
    assert isinstance(seen[-1], events_.StreamEnd)
    assert s.text == "1, 2, 3, 4, 5"

    end = seen[-1]
    assert end.finish_reason == "stop"
    assert end.response_id == "aba4fc28-30f5-4fcb-b91a-1e27dce4db90"
    assert end.response_model == "grok-4.20-0309-non-reasoning"
    assert end.usage is not None
    assert end.usage.input_tokens == 195
    assert end.usage.output_tokens == 13
    assert end.usage.cache_read_tokens == 128
    assert end.usage.reasoning_tokens == 0
    assert end.usage.raw is not None
    assert end.usage.raw["cost_in_usd_ticks"] == 1418500
    assert end.provider_metadata == {
        "xai": {
            "service_tier": "default",
        }
    }

    text_parts = [
        p for p in s.message.parts if isinstance(p, messages_.TextPart)
    ]
    assert len(text_parts) == 1
    assert text_parts[0].provider_metadata == {
        "xai": {"item_id": "msg_aba4fc28-30f5-4fcb-b91a-1e27dce4db90"}
    }


async def test_incomplete_stream_closes_open_blocks_without_done_events() -> (
    None
):
    sse = (FIXTURES / "responses_incomplete.sse").read_bytes()
    model = _make_model(sse)

    seen: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("History of astronomy")]) as s:
        async for ev in s:
            seen.append(ev)

    assert s.text.startswith("**The History of Astronomy**")
    assert any(isinstance(e, events_.TextEnd) for e in seen)
    assert isinstance(seen[-2], events_.TextEnd)
    assert isinstance(seen[-1], events_.StreamEnd)
    assert seen[-1].finish_reason == "length"


async def test_synthetic_finish_reasons_content_filter_and_other() -> None:
    cf_sse = (
        b"event: response.incomplete\n"
        b'data: {"type":"response.incomplete","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"incomplete",'
        b'"incomplete_details":{"reason":"content_filter"},"output":[]}}\n\n'
    )
    other_sse = (
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r2",'
        b'"model":"grok-4.7","status":"cancelled","output":[]}}\n\n'
    )

    model = _make_model(cf_sse, other_sse)
    seen1: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("a")]) as s1:
        async for ev in s1:
            seen1.append(ev)
    assert isinstance(seen1[-1], events_.StreamEnd)
    assert seen1[-1].finish_reason == "content_filter"

    seen2: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("b")]) as s2:
        async for ev in s2:
            seen2.append(ev)
    assert isinstance(seen2[-1], events_.StreamEnd)
    assert seen2[-1].finish_reason == "other"
    assert s2.message.provider_metadata == {"xai": {"status": "cancelled"}}


async def test_incomplete_response_with_function_call_reports_length() -> None:
    sse = (
        b"event: response.output_item.added\n"
        b'data: {"type":"response.output_item.added","output_index":0,"item":'
        b'{"id":"fc_1","call_id":"call_1","type":"function_call",'
        b'"name":"get_weather","arguments":""}}\n\n'
        b"event: response.function_call_arguments.delta\n"
        b'data: {"type":"response.function_call_arguments.delta",'
        b'"item_id":"fc_1","output_index":0,"delta":"{\\"city\\":\\"Tok"}\n\n'
        b"event: response.incomplete\n"
        b'data: {"type":"response.incomplete","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"incomplete",'
        b'"incomplete_details":{"reason":"max_output_tokens"},"output":['
        b'{"id":"fc_1","call_id":"call_1","type":"function_call",'
        b'"name":"get_weather","arguments":"{\\"city\\":\\"Tok"}]}}\n\n'
    )
    model = _make_model(sse)
    seen: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("hi")]) as s:
        async for ev in s:
            seen.append(ev)

    assert any(isinstance(e, events_.ToolEnd) for e in seen)
    assert isinstance(seen[-1], events_.StreamEnd)
    assert seen[-1].finish_reason == "length"


async def test_reasoning_summary_encrypted_metadata_and_turn2_replay() -> None:
    reasoning_sse = (FIXTURES / "responses_reasoning.sse").read_bytes()
    plain_sse = (FIXTURES / "responses_plain_text.sse").read_bytes()
    captured: list[dict[str, Any]] = []
    model = _make_model(reasoning_sse, plain_sse, captured_requests=captured)

    seen: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("60 mph * 2.5h?")]) as s1:
        async for ev in s1:
            seen.append(ev)

    assert any(isinstance(e, events_.ReasoningDelta) for e in seen)
    reasoning_parts = [
        p for p in s1.message.parts if isinstance(p, messages_.ReasoningPart)
    ]
    assert len(reasoning_parts) == 1
    rp = reasoning_parts[0]
    assert rp.text == "Calculating distance from speed and time."
    assert rp.provider_metadata is not None
    xai_meta = rp.provider_metadata["xai"]
    assert xai_meta["item_id"] == "rs_acbb8627-314f-9fb8-aece-a0c45306f86e"
    assert isinstance(xai_meta["reasoning_encrypted_content"], str)
    assert len(xai_meta["reasoning_encrypted_content"]) > 100
    assert "encrypted_content" not in xai_meta
    assert "raw_item" not in xai_meta
    assert s1.text == "150 miles."

    # Turn 2 replays full reasoning item verbatim.
    async with ai.stream(
        model,
        [
            ai.user_message("60 mph * 2.5h?"),
            s1.message,
            ai.user_message("Double it"),
        ],
    ) as s2:
        async for _ in s2:
            pass

    turn2_input = captured[1]["input"]
    replayed_reasoning = [
        item for item in turn2_input if item.get("type") == "reasoning"
    ]
    assert len(replayed_reasoning) == 1
    assert (
        replayed_reasoning[0]["id"] == "rs_acbb8627-314f-9fb8-aece-a0c45306f86e"
    )
    assert (
        replayed_reasoning[0]["encrypted_content"]
        == xai_meta["reasoning_encrypted_content"]
    )
    assert replayed_reasoning[0]["status"] == "completed"


async def test_multiple_reasoning_items_with_empty_text() -> None:
    sse = (FIXTURES / "responses_multi_reasoning.sse").read_bytes()
    plain_sse = (FIXTURES / "responses_plain_text.sse").read_bytes()
    captured: list[dict[str, Any]] = []
    model = _make_model(sse, plain_sse, captured_requests=captured)

    seen: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("6 * 7")]) as s1:
        async for ev in s1:
            seen.append(ev)

    reasoning_parts = [
        p for p in s1.message.parts if isinstance(p, messages_.ReasoningPart)
    ]
    assert len(reasoning_parts) >= 2
    assert all(p.text == "" for p in reasoning_parts)
    assert all(
        p.provider_metadata
        and p.provider_metadata["xai"].get("reasoning_encrypted_content")
        for p in reasoning_parts
    )
    starts = [e for e in seen if isinstance(e, events_.ReasoningStart)]
    ends = [e for e in seen if isinstance(e, events_.ReasoningEnd)]
    assert len(starts) == len(ends) == len(reasoning_parts)

    async with ai.stream(
        model, [ai.user_message("6 * 7"), s1.message, ai.user_message("+ 1")]
    ) as s2:
        async for _ in s2:
            pass

    replayed = [
        item for item in captured[1]["input"] if item.get("type") == "reasoning"
    ]
    assert len(replayed) == len(reasoning_parts)
    # Multi-agent items share one id; replay omits encrypted_content so xAI
    # does not fail decryption with HTTP 400.
    assert len({item["id"] for item in replayed}) == 1
    for item in replayed:
        assert "encrypted_content" not in item
        assert item["summary"] == []
        assert item["status"] == "completed"


async def test_function_tool_single_parallel_and_followup() -> None:
    single_sse = (FIXTURES / "responses_tool_single.sse").read_bytes()
    parallel_sse = (FIXTURES / "responses_tool_parallel.sse").read_bytes()
    plain_sse = (FIXTURES / "responses_plain_text.sse").read_bytes()
    captured: list[dict[str, Any]] = []
    model = _make_model(
        single_sse, plain_sse, parallel_sse, captured_requests=captured
    )

    seen1: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("Tokyo weather?")]) as s1:
        async for ev in s1:
            seen1.append(ev)

    assert isinstance(seen1[-1], events_.StreamEnd)
    assert seen1[-1].finish_reason == "tool_call"
    calls = [
        p for p in s1.message.parts if isinstance(p, messages_.ToolCallPart)
    ]
    assert len(calls) == 1
    call = calls[0]
    assert call.tool_name == "get_weather"
    assert call.tool_call_id == "call-927cc979-94e4-4b67-9ed5-878244637a99-0"
    assert json.loads(call.tool_args) == {"city": "Tokyo", "unit": "c"}
    assert call.provider_metadata is not None
    assert (
        call.provider_metadata["xai"]["item_id"]
        == "fc_bf432873-16ec-98bd-b349-9ac0982a07cf_0"
    )
    assert "raw_item" not in call.provider_metadata["xai"]

    # Follow-up turn sends both id and call_id + function_call_output
    tool_msg = messages_.Message(
        role="tool",
        parts=[
            messages_.ToolResultPart(
                tool_call_id=call.tool_call_id,
                tool_name=call.tool_name,
                result={"temp_c": 22},
            )
        ],
    )
    async with ai.stream(
        model, [ai.user_message("Tokyo weather?"), s1.message, tool_msg]
    ) as s2:
        async for _ in s2:
            pass

    turn2_input = captured[1]["input"]
    assert turn2_input[1] == {
        "type": "function_call",
        "id": "fc_bf432873-16ec-98bd-b349-9ac0982a07cf_0",
        "call_id": "call-927cc979-94e4-4b67-9ed5-878244637a99-0",
        "name": "get_weather",
        "arguments": '{"city":"Tokyo","unit":"c"}',
        "status": "completed",
    }
    assert turn2_input[2] == {
        "type": "function_call_output",
        "call_id": "call-927cc979-94e4-4b67-9ed5-878244637a99-0",
        "output": '{"temp_c":22}',
    }

    # Parallel calls
    seen3: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("Paris & Tokyo")]) as s3:
        async for ev in s3:
            seen3.append(ev)
    assert isinstance(seen3[-1], events_.StreamEnd)
    assert seen3[-1].finish_reason == "tool_call"
    p_calls = [
        p for p in s3.message.parts if isinstance(p, messages_.ToolCallPart)
    ]
    assert [c.tool_name for c in p_calls] == ["get_weather", "get_time"]


async def test_structured_output_from_real_capture() -> None:
    sse = (FIXTURES / "responses_structured_output.sse").read_bytes()
    model = _make_model(sse)

    async with ai.stream(
        model, [ai.user_message("Alice in Boston")], output_type=_Person
    ) as s:
        async for _ in s:
            pass

    parsed = s.output
    assert isinstance(parsed, _Person)
    assert parsed.name == "Alice"
    assert parsed.nickname is None
    assert parsed.address.city == "Boston"
    assert parsed.address.zip_code is None


async def test_web_search_sources_citations_tco_and_b1_metadata() -> None:
    sse = (FIXTURES / "responses_web_search.sse").read_bytes()
    model = _make_model(sse)

    async with ai.stream(
        model, [ai.user_message("PSF website")], tools=[xai.tools.web_search()]
    ) as s:
        async for _ in s:
            pass

    bt_calls = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    bt_returns = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    reasonings = [
        p for p in s.message.parts if isinstance(p, messages_.ReasoningPart)
    ]
    texts = [p for p in s.message.parts if isinstance(p, messages_.TextPart)]

    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "web_search"
    assert bt_calls[0].provider_metadata is not None
    assert "raw_item" in bt_calls[0].provider_metadata["xai"]

    assert len(bt_returns) == 1
    assert bt_returns[0].tool_name == "web_search"
    assert bt_returns[0].is_error is False
    assert set(bt_returns[0].result.keys()) == {"action", "sources"}
    assert bt_returns[0].result["action"] == {
        "type": "search",
        "query": "Python Software Foundation official website",
    }
    assert len(bt_returns[0].result["sources"]) >= 1
    assert all(
        set(s.keys()) == {"type", "url"} and s["type"] == "url"
        for s in bt_returns[0].result["sources"]
    )
    assert bt_returns[0].provider_metadata is not None
    assert "raw_item" not in bt_returns[0].provider_metadata["xai"]
    assert "sub_tool_name" not in bt_returns[0].provider_metadata["xai"]
    assert bt_returns[0].provider_metadata["xai"]["item_id"].startswith("ws_")

    assert len(reasonings) == 1
    assert reasonings[0].text == ""
    assert reasonings[0].provider_metadata is not None
    assert reasonings[0].provider_metadata["xai"]["item_id"].startswith("tco_")

    assert len(texts) == 1
    assert texts[0].provider_metadata is not None
    annotations = texts[0].provider_metadata["xai"]["annotations"]
    assert len(annotations) == 1
    assert annotations[0]["url"] == "https://www.python.org/psf/about"
    assert annotations[0]["title"] == "1"
    assert annotations[0]["start_index"] == 190
    assert annotations[0]["end_index"] == 229


async def test_x_search_custom_tool_call_and_tco_reasoning() -> None:
    sse = (FIXTURES / "responses_x_search.sse").read_bytes()
    model = _make_model(sse)

    async with ai.stream(
        model,
        [ai.user_message("Recent @xai posts")],
        tools=[xai.tools.x_search()],
    ) as s:
        async for _ in s:
            pass

    bt_calls = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    bt_returns = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    reasonings = [
        p for p in s.message.parts if isinstance(p, messages_.ReasoningPart)
    ]

    assert len(bt_calls) == 3
    assert all(c.tool_name == "x_search" for c in bt_calls)
    assert all(
        c.provider_metadata is not None
        and "sub_tool_name" not in c.provider_metadata["xai"]
        for c in bt_calls
    )
    raw_names = [
        c.provider_metadata["xai"]["raw_item"]["name"]
        for c in bt_calls
        if c.provider_metadata
    ]
    assert raw_names == [
        "x_keyword_search",
        "x_user_search",
        "x_keyword_search",
    ]
    assert json.loads(bt_calls[0].tool_args)["query"] == "from:xai"
    assert len(bt_returns) == 3
    assert all(r.result == {} and r.is_error is False for r in bt_returns)
    assert len(reasonings) == 3


async def test_pdf_search_custom_tool_call_keeps_wire_name() -> None:
    sse = (FIXTURES / "responses_document_search.sse").read_bytes()
    model = _make_model(sse)

    async with ai.stream(model, [ai.user_message("Read PDF")]) as s:
        async for _ in s:
            pass

    bt_calls = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    bt_returns = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "pdf_search"
    assert bt_calls[0].provider_metadata is not None
    assert "sub_tool_name" not in bt_calls[0].provider_metadata["xai"]
    assert bt_calls[0].provider_metadata["xai"]["raw_item"]["name"] == (
        "pdf_search"
    )
    assert len(bt_returns) == 1
    assert bt_returns[0].tool_name == "pdf_search"
    assert bt_returns[0].result == {}
    assert bt_returns[0].is_error is False
    assert s.text == "EMERALD-9918"


async def test_code_interpreter_maps_to_code_execution() -> None:
    sse = (FIXTURES / "responses_code_interpreter.sse").read_bytes()
    model = _make_model(sse)

    async with ai.stream(
        model,
        [ai.user_message("Sum 1..100")],
        tools=[xai.tools.code_execution()],
    ) as s:
        async for _ in s:
            pass

    bt_calls = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    bt_returns = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "code_execution"
    assert json.loads(bt_calls[0].tool_args) == {
        "code": "print(sum(range(1, 101)))"
    }
    assert len(bt_returns) == 1
    assert bt_returns[0].tool_name == "code_execution"
    assert bt_returns[0].is_error is False
    assert bt_returns[0].result["code"] == "print(sum(range(1, 101)))"
    assert "5050" in bt_returns[0].result["outputs"][0]["logs"]


async def test_file_search_failed_sets_is_error_true() -> None:
    sse = (FIXTURES / "responses_file_search.sse").read_bytes()
    model = _make_model(sse)

    async with ai.stream(
        model,
        [ai.user_message("Find hello")],
        tools=[xai.tools.file_search(vector_store_ids=["vs_missing"])],
    ) as s:
        async for _ in s:
            pass

    bt_calls = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    bt_returns = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "file_search"
    assert len(bt_returns) == 1
    assert bt_returns[0].tool_name == "file_search"
    assert bt_returns[0].is_error is True
    assert bt_returns[0].result == {"queries": [], "results": []}


async def test_mcp_empty_error_is_success_and_synthetic_error_is_failure() -> (
    None
):
    sse = (FIXTURES / "responses_mcp.sse").read_bytes()
    failed_mcp_sse = (
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"mcp_err","type":"mcp_call","status":"completed","name":"read",'
        b'"server_label":"srv","arguments":"{}","output":"",'
        b'"error":"boom"}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse, failed_mcp_sse)

    async with ai.stream(
        model,
        [ai.user_message("Docs")],
        tools=[
            xai.tools.mcp(
                server_url="https://mcp.deepwiki.com/mcp",
                server_label="deepwiki",
            )
        ],
    ) as s1:
        async for _ in s1:
            pass

    bt_calls = [
        p
        for p in s1.message.parts
        if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    bt_returns = [
        p
        for p in s1.message.parts
        if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "mcp"
    assert bt_calls[0].provider_metadata is not None
    assert "sub_tool_name" not in bt_calls[0].provider_metadata["xai"]
    assert "server_label" not in bt_calls[0].provider_metadata["xai"]
    assert (
        bt_calls[0].provider_metadata["xai"]["raw_item"]["name"]
        == "read_wiki_structure"
    )
    assert (
        bt_calls[0].provider_metadata["xai"]["raw_item"]["server_label"]
        == "deepwiki"
    )
    assert len(bt_returns) == 1
    assert bt_returns[0].tool_name == "mcp"
    assert bt_returns[0].provider_metadata is not None
    assert "sub_tool_name" not in bt_returns[0].provider_metadata["xai"]
    assert "server_label" not in bt_returns[0].provider_metadata["xai"]
    assert bt_returns[0].is_error is False
    assert "Available pages" in bt_returns[0].result["output"]

    # Synthetic non-empty mcp_call.error with no registered mcp tool falls back
    # to the remote tool wire name ("read") and sets is_error=True.
    async with ai.stream(model, [ai.user_message("Docs")]) as s2:
        async for _ in s2:
            pass
    err_returns = [
        p
        for p in s2.message.parts
        if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    assert len(err_returns) == 1
    assert err_returns[0].tool_name == "read"
    assert err_returns[0].is_error is True
    assert err_returns[0].result["error"] == "boom"


async def test_image_generation_emits_file_event_and_b1_metadata() -> None:
    sse = (FIXTURES / "responses_image_generation.sse").read_bytes()
    model = _make_model(sse)

    seen: list[events_.Event] = []
    async with ai.stream(
        model,
        [ai.user_message("Blue circle")],
        tools=[xai.tools.image_generation()],
    ) as s:
        async for ev in s:
            seen.append(ev)

    file_events = [e for e in seen if isinstance(e, events_.FileEvent)]
    assert len(file_events) == 1
    assert file_events[0].media_type == "image/jpeg"
    assert file_events[0].provider_metadata is not None
    assert "raw_item" not in file_events[0].provider_metadata["xai"]
    item_id = file_events[0].provider_metadata["xai"]["item_id"]
    assert item_id.startswith("ig_")
    assert file_events[0].block_id == item_id

    bt_calls = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    bt_returns = [
        p
        for p in s.message.parts
        if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    file_parts = [
        p for p in s.message.parts if isinstance(p, messages_.FilePart)
    ]
    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "image_generation"
    assert bt_calls[0].provider_metadata is not None
    assert "raw_item" in bt_calls[0].provider_metadata["xai"]

    assert len(file_parts) == 1
    assert file_parts[0].media_type == "image/jpeg"
    assert file_parts[0].provider_metadata is not None
    assert "raw_item" not in file_parts[0].provider_metadata["xai"]

    assert len(bt_returns) == 1
    assert bt_returns[0].tool_name == "image_generation"
    assert bt_returns[0].is_error is False
    assert bt_returns[0].provider_metadata is not None
    assert "raw_item" not in bt_returns[0].provider_metadata["xai"]


async def test_synthetic_unknown_events_and_item_types_are_ignored() -> None:
    sse = (
        b"event: response.future_unknown_event\n"
        b'data: {"type":"response.future_unknown_event","foo":"bar"}\n\n'
        b"event: response.output_item.added\n"
        b'data: {"type":"response.output_item.added","output_index":0,'
        b'"item":{"id":"u1","type":"future_item"}}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,'
        b'"item":{"id":"u1","type":"future_item"}}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":1,'
        b'"item":{"id":"m1","type":"message","role":"assistant",'
        b'"content":[{"type":"output_text","text":"ok"}]}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse)
    msg = await ai.generate(model, [ai.user_message("hi")])
    assert msg.text == "ok"


async def test_pdf_browse_keeps_wire_name() -> None:
    sse = (
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"ctc_1","call_id":"as_1","type":"custom_tool_call",'
        b'"name":"pdf_browse","input":"{\\"page\\":1}",'
        b'"status":"completed"}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse)
    msg = await ai.generate(model, [ai.user_message("Read PDF")])

    bt_calls = [
        p for p in msg.parts if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    bt_returns = [
        p for p in msg.parts if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "pdf_browse"
    assert bt_calls[0].provider_metadata is not None
    assert "sub_tool_name" not in bt_calls[0].provider_metadata["xai"]
    assert bt_calls[0].provider_metadata["xai"]["raw_item"]["name"] == (
        "pdf_browse"
    )
    assert len(bt_returns) == 1
    assert bt_returns[0].tool_name == "pdf_browse"


async def test_web_search_result_action_variants_and_fallback() -> None:
    sse = (
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"ws_1","type":"web_search_call","status":"completed",'
        b'"action":{"type":"open_page","url":"https://x.ai",'
        b'"sources":[{"type":"url","url":"https://x.ai"},'
        b'{"type":"other","url":"ignored"}]}}}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":1,"item":'
        b'{"id":"ws_2","type":"web_search_call","status":"completed",'
        b'"action":{"type":"find_in_page","url":"https://x.ai",'
        b'"pattern":"grok"}}}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":2,"item":'
        b'{"id":"ws_3","type":"web_search_call","status":"completed",'
        b'"action":{"type":"search","queries":["a","b"]}}}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":3,"item":'
        b'{"id":"ws_4","type":"web_search_call","status":"completed",'
        b'"action":{"type":"unknown_action"}}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse)
    msg = await ai.generate(
        model, [ai.user_message("Search")], tools=[xai.tools.web_search()]
    )

    bt_returns = [
        p for p in msg.parts if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    assert [r.result for r in bt_returns] == [
        {
            "action": {"type": "open_page", "url": "https://x.ai"},
            "sources": [{"type": "url", "url": "https://x.ai"}],
        },
        {
            "action": {
                "type": "find_in_page",
                "url": "https://x.ai",
                "pattern": "grok",
            }
        },
        {"action": {"type": "search", "queries": ["a", "b"]}},
        {},
    ]


async def test_mcp_custom_tool_name_and_reasoning_content_fallback() -> None:
    sse = (
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"rs_1","type":"reasoning","summary":[],'
        b'"content":[{"type":"reasoning_text","text":"raw cot"}],'
        b'"encrypted_content":"enc_1"}}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":1,"item":'
        b'{"id":"mcp_1","type":"mcp_call","status":"completed","name":"lookup",'
        b'"server_label":"docs","arguments":"{}","output":"ok","error":""}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    custom_mcp = ai.Tool(
        kind="provider",
        name="docs_mcp",
        tool_config=ai.types.tools.ToolConfig(
            id="xai.mcp",
            args={
                "server_url": "https://example.com/mcp",
                "server_label": "docs",
            },
        ),
    )
    model = _make_model(sse)
    msg = await ai.generate(
        model, [ai.user_message("Check docs")], tools=[custom_mcp]
    )

    reasonings = [
        p for p in msg.parts if isinstance(p, messages_.ReasoningPart)
    ]
    assert len(reasonings) == 1
    assert reasonings[0].text == "raw cot"
    bt_calls = [
        p for p in msg.parts if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "docs_mcp"
    assert bt_calls[0].provider_metadata is not None
    assert bt_calls[0].provider_metadata["xai"]["raw_item"]["name"] == "lookup"


async def test_partial_image_and_logprobs_are_ignored() -> None:
    sse = (
        b"event: response.image_generation_call.partial_image\n"
        b'data: {"type":"response.image_generation_call.partial_image",'
        b'"item_id":"ig_1","partial_image_b64":"/9j/4AAQ"}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"m1","type":"message","role":"assistant","content":['
        b'{"type":"output_text","text":"ok","logprobs":[{"token":"ok",'
        b'"logprob":-0.1}],"annotations":[]}]}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse)
    seen: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("hi")]) as s:
        async for ev in s:
            seen.append(ev)

    assert not any(isinstance(e, events_.FileEvent) for e in seen)
    text_parts = [
        p for p in s.message.parts if isinstance(p, messages_.TextPart)
    ]
    assert len(text_parts) == 1
    assert text_parts[0].text == "ok"
    assert text_parts[0].provider_metadata == {"xai": {"item_id": "m1"}}


async def test_open_text_closes_from_final_response_output() -> None:
    sse = (
        b"event: response.output_item.added\n"
        b'data: {"type":"response.output_item.added","output_index":0,"item":'
        b'{"id":"m1","type":"message","role":"assistant","content":[]}}\n\n'
        b"event: response.incomplete\n"
        b'data: {"type":"response.incomplete","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"incomplete",'
        b'"incomplete_details":{"reason":"max_output_tokens"},"output":['
        b'{"id":"m1","type":"message","role":"assistant","content":['
        b'{"type":"output_text","text":"from final","annotations":['
        b'{"type":"url_citation","url":"https://x.ai","title":"xAI"}]}]}]}}\n\n'
    )
    model = _make_model(sse)
    msg = await ai.generate(model, [ai.user_message("hi")])

    assert msg.text == "from final"
    text_parts = [p for p in msg.parts if isinstance(p, messages_.TextPart)]
    assert len(text_parts) == 1
    assert text_parts[0].provider_metadata == {
        "xai": {
            "item_id": "m1",
            "annotations": [
                {"type": "url_citation", "url": "https://x.ai", "title": "xAI"}
            ],
        }
    }


async def test_reasoning_summary_fallback_from_done_item() -> None:
    sse = (
        b"event: response.output_item.added\n"
        b'data: {"type":"response.output_item.added","output_index":0,"item":'
        b'{"id":"rs_1","type":"reasoning","summary":[]}}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"rs_1","type":"reasoning","status":"completed",'
        b'"summary":[{"type":"summary_text","text":"From done item"}],'
        b'"encrypted_content":"enc_123"}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse)
    seen: list[events_.Event] = []
    async with ai.stream(model, [ai.user_message("hi")]) as s:
        async for ev in s:
            seen.append(ev)

    deltas = [e for e in seen if isinstance(e, events_.ReasoningDelta)]
    assert len(deltas) == 1
    assert deltas[0].chunk == "From done item"
    reasoning_parts = [
        p for p in s.message.parts if isinstance(p, messages_.ReasoningPart)
    ]
    assert len(reasoning_parts) == 1
    assert reasoning_parts[0].text == "From done item"
    assert reasoning_parts[0].provider_metadata == {
        "xai": {"item_id": "rs_1", "reasoning_encrypted_content": "enc_123"}
    }


async def test_closing_stream_mid_response_closes_http_body() -> None:
    closed: list[str] = []

    class _SlowBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b"event: response.output_item.added\ndata: "
                + json.dumps(
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {
                            "type": "message",
                            "id": "msg_1",
                            "content": [],
                        },
                    }
                ).encode()
                + b"\n\n"
            )
            i = 0
            while True:
                i += 1
                yield (
                    b"event: response.output_text.delta\ndata: "
                    + json.dumps(
                        {
                            "type": "response.output_text.delta",
                            "item_id": "msg_1",
                            "output_index": 0,
                            "delta": f"t{i} ",
                        }
                    ).encode()
                    + b"\n\n"
                )
                await asyncio.sleep(0.01)

        async def aclose(self) -> None:
            closed.append("closed")

    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=_SlowBody(),
                )
            )
        ),
    )
    model = ai.Model(id="grok-4.7", provider=provider)

    # Break inside async with ai.stream(...)
    async with ai.stream(model, [ai.user_message("hi")]) as s:
        count = 0
        async for _ in s:
            count += 1
            if count > 4:
                break
    await asyncio.sleep(0)
    assert closed == ["closed"]
    closed.clear()

    # Explicit aclose() of provider generator
    gen = provider.stream(model, [ai.user_message("hi")])
    for _ in range(4):
        await gen.__anext__()
    await gen.aclose()
    await asyncio.sleep(0)
    assert closed == ["closed"]
    closed.clear()

    # Task cancellation mid-stream
    async def _consume() -> None:
        async with ai.stream(model, [ai.user_message("hi")]) as s2:
            async for _ in s2:
                pass

    task = asyncio.create_task(_consume())
    await asyncio.sleep(0.05)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    await asyncio.sleep(0)
    assert closed == ["closed"]


async def test_multiple_mcp_tools_use_first_registered_name() -> None:
    sse = (
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"mcp_1","type":"mcp_call","status":"completed","name":"lookup",'
        b'"server_label":"b","arguments":"{}","output":"ok","error":""}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    first = xai.tools.mcp(
        server_url="https://a.example/mcp", server_label="a"
    ).model_copy(update={"name": "srv_a"})
    second = xai.tools.mcp(
        server_url="https://b.example/mcp", server_label="b"
    ).model_copy(update={"name": "srv_b"})
    model = _make_model(sse)
    msg = await ai.generate(
        model, [ai.user_message("Use MCP")], tools=[first, second]
    )

    bt_calls = [
        p for p in msg.parts if isinstance(p, messages_.BuiltinToolCallPart)
    ]
    assert len(bt_calls) == 1
    assert bt_calls[0].tool_name == "srv_a"


async def test_custom_tool_call_without_name_uses_empty_string() -> None:
    sse = (
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"ctc_1","call_id":"as_1","type":"custom_tool_call",'
        b'"input":"{}","status":"completed"}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse)
    events: list[ai.events.Event] = []
    async with ai.stream(model, [ai.user_message("hi")]) as stream:
        async for event in stream:
            events.append(event)

    starts = [e for e in events if isinstance(e, ai.events.BuiltinToolStart)]
    ends = [e for e in events if isinstance(e, ai.events.BuiltinToolEnd)]
    results = [e for e in events if isinstance(e, ai.events.BuiltinToolResult)]
    assert len(starts) == 1
    assert starts[0].tool_name == ""
    assert len(ends) == 1
    assert ends[0].tool_call.tool_name == ""
    assert len(results) == 1
    assert results[0].result.tool_name == ""


async def test_builtin_tool_start_omits_sub_tool_name() -> None:
    sse = (
        b"event: response.output_item.added\n"
        b'data: {"type":"response.output_item.added","output_index":0,"item":'
        b'{"id":"ctc_1","call_id":"as_1","type":"custom_tool_call",'
        b'"name":"x_keyword_search","input":"","status":"in_progress"}}\n\n'
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"ctc_1","call_id":"as_1","type":"custom_tool_call",'
        b'"name":"x_keyword_search","input":"{}","status":"completed"}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse)
    starts: list[ai.events.BuiltinToolStart] = []
    async with ai.stream(
        model, [ai.user_message("Search X")], tools=[xai.tools.x_search()]
    ) as stream:
        async for event in stream:
            if isinstance(event, ai.events.BuiltinToolStart):
                starts.append(event)

    assert len(starts) == 1
    assert starts[0].provider_metadata is not None
    assert "sub_tool_name" not in starts[0].provider_metadata["xai"]


async def test_web_search_result_sources_keep_only_type_and_url() -> None:
    sse = (
        b"event: response.output_item.done\n"
        b'data: {"type":"response.output_item.done","output_index":0,"item":'
        b'{"id":"ws_1","type":"web_search_call","status":"completed",'
        b'"action":{"type":"search","query":"xai","sources":['
        b'{"type":"url","url":"https://x.ai","title":"xAI","extra":1}]}}}\n\n'
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"r1",'
        b'"model":"grok-4.7","status":"completed","output":[]}}\n\n'
    )
    model = _make_model(sse)
    msg = await ai.generate(
        model, [ai.user_message("Search")], tools=[xai.tools.web_search()]
    )

    bt_returns = [
        p for p in msg.parts if isinstance(p, messages_.BuiltinToolReturnPart)
    ]
    assert len(bt_returns) == 1
    assert bt_returns[0].result == {
        "action": {"type": "search", "query": "xai"},
        "sources": [{"type": "url", "url": "https://x.ai"}],
    }
