"""Tests for xAI Responses request building and input conversion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pydantic
import pytest

import ai
from ai.providers import xai
from ai.types import messages as messages_

FIXTURES = Path(__file__).parent / "fixtures"
PLAIN_SSE = (FIXTURES / "responses_plain_text.sse").read_bytes()


class _Address(pydantic.BaseModel):
    city: str
    zip_code: str | None = None


class _Person(pydantic.BaseModel):
    name: str
    nickname: str | None = None
    address: _Address


def _capture_request(
    sse_bytes: bytes = PLAIN_SSE,
) -> tuple[ai.Model, list[httpx.Request]]:
    captured: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_bytes,
        )

    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    return ai.Model(id="grok-4.7", provider=provider), captured


async def _send(
    messages: list[messages_.Message],
    *,
    tools: list[ai.Tool] | None = None,
    output_type: type[pydantic.BaseModel] | None = None,
    params: ai.InferenceRequestParams | None = None,
) -> tuple[dict[str, Any], httpx.Request]:
    model, captured = _capture_request()
    if output_type is not None:
        async with ai.stream(
            model,
            messages,
            tools=tools,
            output_type=output_type,
            params=params,
        ) as s_typed:
            async for _ in s_typed:
                pass
    else:
        async with ai.stream(
            model,
            messages,
            tools=tools,
            params=params,
        ) as s:
            async for _ in s:
                pass
    assert len(captured) == 1
    req = captured[0]
    return json.loads(req.content), req


async def test_default_request_shape_and_encrypted_reasoning_include() -> None:
    body, req = await _send([ai.user_message("hi")])

    assert str(req.url) == "https://xai.test/v1/responses"
    assert body["model"] == "grok-4.7"
    assert body["stream"] is True
    assert body["include"] == ["reasoning.encrypted_content"]
    assert "store" not in body
    assert body["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    ]


async def test_supported_params_mapping() -> None:
    fn_tool = ai.Tool(
        kind="function",
        name="get_weather",
        spec=ai.types.tools.ToolSpec(
            description="Get weather",
            params={
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        ),
    )
    params = ai.InferenceRequestParams(
        sampling={
            ai.TemperatureSamplerParams: ai.TemperatureSamplerParams(
                temperature=0.3
            ),
            ai.TopPSamplerParams: ai.TopPSamplerParams(top_p=0.9),
            ai.TopKSamplerParams: ai.TopKSamplerParams(top_k=40),
            ai.MinPSamplerParams: ai.MinPSamplerParams(min_p=0.05),
        },
        reasoning=ai.ReasoningParams(effort="high"),
        output=ai.OutputParams(
            max_tokens=256,
            include=frozenset({"web_search_call.action.sources"}),
        ),
        tool_calling=ai.ToolCallingParams(
            tool_choice=ai.ToolRef("get_weather"),
            parallel_tool_calls=False,
        ),
        provider_service=ai.ProviderServiceParams(service_tier="priority"),
        safety_identifier="safe-user-1",
        cache=ai.CacheParams(key="cache-key-1"),
        extra_headers={"X-Custom": "yes", "X-Drop": ai.UNSET},
        extra_query={"trace": "1"},
        extra_body={
            "truncation": "auto",
            "previous_response_id": "resp-prev",
        },
    ).with_provider_params(
        xai.XAIParams(
            store=False,
            max_turns=3,
        )
    )

    body, req = await _send(
        [ai.user_message("hi")], tools=[fn_tool], params=params
    )

    assert body["temperature"] == 0.3
    assert body["top_p"] == 0.9
    assert body["top_k"] == 40
    assert body["min_p"] == 0.05
    assert "seed" not in body
    assert body["reasoning"] == {"effort": "high"}
    assert body["max_output_tokens"] == 256
    assert body["include"] == [
        "reasoning.encrypted_content",
        "web_search_call.action.sources",
    ]
    assert body["parallel_tool_calls"] is False
    assert body["tool_choice"] == {"type": "function", "name": "get_weather"}
    assert body["service_tier"] == "priority"
    assert "safety_identifier" not in body
    assert body["user"] == "safe-user-1"
    assert body["prompt_cache_key"] == "cache-key-1"
    assert body["store"] is False
    assert body["previous_response_id"] == "resp-prev"
    assert body["max_turns"] == 3
    assert body["truncation"] == "auto"
    assert req.headers["x-custom"] == "yes"
    assert "x-drop" not in req.headers
    assert str(req.url) == "https://xai.test/v1/responses?trace=1"


async def test_reasoning_effort_none_maps_to_string_none() -> None:
    body, _ = await _send(
        [ai.user_message("hi")],
        params=ai.InferenceRequestParams(
            reasoning=ai.ReasoningParams(effort=None)
        ),
    )
    assert body["reasoning"] == {"effort": "none"}


@pytest.mark.parametrize("seed", [ai.RANDOM, -1, None, ai.DEFAULT])
async def test_seed_omitted_for_non_concrete_values(seed: Any) -> None:
    body, _ = await _send(
        [ai.user_message("hi")],
        params=ai.InferenceRequestParams(
            sampling={ai.SeedSamplerParams: ai.SeedSamplerParams(seed=seed)}
        ),
    )
    assert "seed" not in body


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (ai.ToolChoiceMode.AUTO, "auto"),
        (ai.ToolChoiceMode.NONE, "none"),
        (ai.ToolChoiceMode.REQUIRED, "required"),
    ],
)
async def test_tool_choice_modes(
    mode: ai.ToolChoiceMode, expected: str
) -> None:
    body, _ = await _send(
        [ai.user_message("hi")],
        params=ai.InferenceRequestParams(
            tool_calling=ai.ToolCallingParams(tool_choice=mode)
        ),
    )
    assert body["tool_choice"] == expected


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (
            ai.InferenceRequestParams(
                sampling={ai.SeedSamplerParams: ai.SeedSamplerParams(seed=42)}
            ),
            "seed",
        ),
        (
            ai.InferenceRequestParams(
                sampling={
                    ai.RepetitionPenaltyParams: ai.RepetitionPenaltyParams(
                        frequency_penalty=0.5
                    )
                }
            ),
            "frequency_penalty",
        ),
        (
            ai.InferenceRequestParams(
                sampling={
                    ai.RepetitionPenaltyParams: ai.RepetitionPenaltyParams(
                        presence_penalty=0.5
                    )
                }
            ),
            "presence_penalty",
        ),
        (
            ai.InferenceRequestParams(
                sampling={
                    ai.RepetitionPenaltyParams: ai.RepetitionPenaltyParams(
                        repetition_penalty=1.1
                    )
                }
            ),
            "repetition_penalty",
        ),
        (
            ai.InferenceRequestParams(
                sampling={
                    ai.RepetitionPenaltyParams: ai.RepetitionPenaltyParams(
                        consideration_window=64
                    )
                }
            ),
            "consideration_window",
        ),
        (
            ai.InferenceRequestParams(
                output=ai.OutputParams(reasoning_summary="detailed")
            ),
            "reasoning_summary",
        ),
        (
            ai.InferenceRequestParams(
                output=ai.OutputParams(reasoning_summary=None)
            ),
            "reasoning_summary",
        ),
        (
            ai.InferenceRequestParams(
                output=ai.OutputParams(text_verbosity="low")
            ),
            "text_verbosity",
        ),
        (
            ai.InferenceRequestParams(
                tool_calling=ai.ToolCallingParams(
                    tool_choice=ai.ToolChoiceMode.AUTO, max_tool_calls=2
                )
            ),
            "max_tool_calls",
        ),
        (
            ai.InferenceRequestParams(
                tool_calling=ai.ToolCallingParams(
                    tool_choice=ai.ToolSelection(
                        ["get_weather"], mode=ai.ToolChoiceMode.AUTO
                    )
                )
            ),
            "ToolSelection",
        ),
        (
            ai.InferenceRequestParams(cache=ai.CacheParams(retention="24h")),
            "cache.retention",
        ),
        (
            ai.InferenceRequestParams(metadata={"k": "v"}),
            "metadata",
        ),
        (
            ai.InferenceRequestParams(
                context_management=ai.ContextManagementParams(
                    compaction=ai.TokenThreshold(100_000)
                )
            ),
            "context_management",
        ),
        (
            ai.InferenceRequestParams(extra_body={"stream": False}),
            "protocol-owned",
        ),
    ],
)
async def test_unsupported_params_raise_value_error(
    params: ai.InferenceRequestParams, match: str
) -> None:
    model, captured = _capture_request()
    with pytest.raises(ValueError, match=match):
        async with ai.stream(
            model, [ai.user_message("hi")], params=params
        ) as s:
            async for _ in s:
                pass
    assert captured == []


async def test_tags_routing_and_cache_mode_are_ignored() -> None:
    body, _ = await _send(
        [ai.user_message("hi")],
        params=ai.InferenceRequestParams(
            tags=frozenset({"prod"}),
            routing=ai.RoutingParams(routing_target=ai.GLOBAL),
            cache=ai.CacheParams(mode="ephemeral"),
        ),
    )
    assert "tags" not in body
    assert "routing" not in body
    assert "cache" not in body


async def test_forced_provider_tool_choice_raises_value_error() -> None:
    model, captured = _capture_request()
    with pytest.raises(ValueError, match="cannot force provider tool"):
        async with ai.stream(
            model,
            [ai.user_message("hi")],
            tools=[xai.tools.web_search()],
            params=ai.InferenceRequestParams(
                tool_calling=ai.ToolCallingParams(
                    tool_choice=ai.ToolRef("web_search")
                )
            ),
        ) as s:
            async for _ in s:
                pass
    assert captured == []


async def test_wrong_xai_provider_params_type_raises_type_error() -> None:
    model, captured = _capture_request()
    with pytest.raises(TypeError, match="XAIParams"):
        async with ai.stream(
            model,
            [ai.user_message("hi")],
            params=ai.InferenceRequestParams(
                provider_params={xai.XAIParams: {"store": False}}
            ),
        ) as s:
            async for _ in s:
                pass
    assert captured == []


async def test_provider_tools_wire_shapes_and_rejection() -> None:
    fn = ai.Tool(
        kind="function",
        name="get_temp",
        spec=ai.types.tools.ToolSpec(
            description="Read temperature",
            params={
                "type": "object",
                "properties": {"room": {"type": "string"}},
            },
        ),
    )
    body, _ = await _send(
        [ai.user_message("hi")],
        tools=[
            fn,
            xai.tools.web_search(
                allowed_domains=["x.ai"], enable_image_understanding=True
            ),
            xai.tools.x_search(
                allowed_x_handles=["xai"], from_date="2026-01-01"
            ),
            xai.tools.code_execution(),
            xai.tools.image_generation(action="generate"),
            xai.tools.file_search(vector_store_ids=["vs_1"], max_num_results=4),
            xai.tools.mcp(
                server_url="https://mcp.deepwiki.com/mcp",
                server_label="deepwiki",
                allowed_tools=["read_wiki_structure"],
            ),
        ],
    )

    assert body["tools"] == [
        {
            "type": "function",
            "name": "get_temp",
            "description": "Read temperature",
            "parameters": {
                "type": "object",
                "properties": {"room": {"type": "string"}},
            },
        },
        {
            "type": "web_search",
            "allowed_domains": ["x.ai"],
            "enable_image_understanding": True,
        },
        {
            "type": "x_search",
            "allowed_x_handles": ["xai"],
            "from_date": "2026-01-01",
        },
        {"type": "code_interpreter"},
        {"type": "image_generation", "action": "generate"},
        {
            "type": "file_search",
            "vector_store_ids": ["vs_1"],
            "max_num_results": 4,
        },
        {
            "type": "mcp",
            "server_url": "https://mcp.deepwiki.com/mcp",
            "server_label": "deepwiki",
            "allowed_tools": ["read_wiki_structure"],
        },
    ]

    model, captured = _capture_request()
    foreign = ai.Tool(
        kind="provider",
        name="web_search",
        tool_config=ai.types.tools.ToolConfig(id="openai.web_search"),
    )
    with pytest.raises(ValueError, match="not an xAI tool"):
        async with ai.stream(
            model, [ai.user_message("hi")], tools=[foreign]
        ) as s:
            async for _ in s:
                pass

    rejected = ai.Tool(
        kind="provider",
        name="view_image",
        tool_config=ai.types.tools.ToolConfig(id="xai.view_image"),
    )
    with pytest.raises(ValueError, match="unsupported xAI provider tool"):
        async with ai.stream(
            model, [ai.user_message("hi")], tools=[rejected]
        ) as s:
            async for _ in s:
                pass
    assert captured == []


async def test_output_type_sends_json_schema_strict() -> None:
    body, _ = await _send([ai.user_message("hi")], output_type=_Person)
    assert body["text"] == {
        "format": {
            "type": "json_schema",
            "name": "_Person",
            "schema": _Person.model_json_schema(),
            "strict": True,
        }
    }


async def test_multimodal_and_file_inputs() -> None:
    img_url = messages_.FilePart(
        data="https://example.com/pic.png",
        media_type="image/png",
        provider_metadata={"xai": {"image_detail": "low"}},
    )
    img_inline = messages_.FilePart(data=b"\x89PNG\r\n", media_type="image/png")
    file_by_id = messages_.FilePart(
        data=b"pdf-bytes",
        media_type="application/pdf",
        filename="a.pdf",
        provider_metadata={"xai": {"file_id": "file_123"}},
    )
    file_by_url = messages_.FilePart(
        data="https://example.com/doc.pdf",
        media_type="application/pdf",
    )
    file_inline = messages_.FilePart(
        data=b"%PDF-1.4",
        media_type="application/pdf",
        filename="report.pdf",
    )

    body, _ = await _send(
        [
            ai.system_message("Be concise."),
            messages_.Message(
                role="internal", parts=[messages_.TextPart(text="skip me")]
            ),
            messages_.Message(
                role="user",
                parts=[
                    messages_.TextPart(text="Inspect:"),
                    img_url,
                    img_inline,
                    file_by_id,
                    file_by_url,
                    file_inline,
                ],
            ),
        ]
    )

    assert body["input"][0] == {"role": "system", "content": "Be concise."}
    user_content = body["input"][1]["content"]
    assert user_content[0] == {"type": "input_text", "text": "Inspect:"}
    assert user_content[1] == {
        "type": "input_image",
        "image_url": "https://example.com/pic.png",
        "detail": "low",
    }
    assert user_content[2]["type"] == "input_image"
    assert user_content[2]["image_url"].startswith("data:image/png;base64,")
    assert user_content[3] == {"type": "input_file", "file_id": "file_123"}
    assert user_content[4] == {
        "type": "input_file",
        "file_url": "https://example.com/doc.pdf",
    }
    assert user_content[5]["type"] == "input_file"
    assert user_content[5]["filename"] == "report.pdf"
    assert user_content[5]["file_data"].startswith(
        "data:application/pdf;base64,"
    )


async def test_inline_text_file_parts_become_input_file() -> None:
    import base64

    raw_bytes = messages_.FilePart(
        data=b"hello bytes",
        media_type="text/plain",
        filename="notes.txt",
    )
    raw_b64 = messages_.FilePart(
        data=base64.b64encode(b"# Heading").decode("ascii"),
        media_type="text/markdown",
    )
    data_uri = messages_.FilePart(
        data="data:text/plain;base64,"
        + base64.b64encode(b"from data uri").decode("ascii"),
        media_type="text/plain",
    )
    text_url = messages_.FilePart(
        data="https://example.com/notes.txt",
        media_type="text/plain",
    )
    text_file_id = messages_.FilePart(
        data=b"",
        media_type="text/plain",
        provider_metadata={"xai": {"file_id": "file_txt_1"}},
    )

    body, _ = await _send(
        [
            messages_.Message(
                role="user",
                parts=[raw_bytes, raw_b64, data_uri, text_url, text_file_id],
            )
        ]
    )
    content = body["input"][0]["content"]
    assert content[0] == {
        "type": "input_file",
        "filename": "notes.txt",
        "file_data": "data:text/plain;base64,"
        + base64.b64encode(b"hello bytes").decode("ascii"),
    }
    assert content[1]["type"] == "input_file"
    assert content[1]["filename"].startswith("file")
    assert content[1]["file_data"] == (
        "data:text/markdown;base64,"
        + base64.b64encode(b"# Heading").decode("ascii")
    )
    assert content[2] == {
        "type": "input_file",
        "filename": "file.txt",
        "file_data": "data:text/plain;base64,"
        + base64.b64encode(b"from data uri").decode("ascii"),
    }
    assert content[3] == {
        "type": "input_file",
        "file_url": "https://example.com/notes.txt",
    }
    assert content[4] == {"type": "input_file", "file_id": "file_txt_1"}


async def test_image_wildcard_detects_magic_bytes_or_falls_back_to_jpeg() -> (
    None
):
    png_part = messages_.FilePart(
        data=b"\x89PNG\r\n\x1a\nrest",
        media_type="image/*",
    )
    unknown_part = messages_.FilePart(
        data=b"not-a-known-header",
        media_type="image/*",
    )
    body, _ = await _send(
        [messages_.Message(role="user", parts=[png_part, unknown_part])]
    )
    content = body["input"][0]["content"]
    assert content[0]["image_url"].startswith("data:image/png;base64,")
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize("detail", ["low", "high", "auto"])
async def test_image_detail_valid_values(detail: str) -> None:
    part = messages_.FilePart(
        data="https://example.com/pic.png",
        media_type="image/png",
        provider_metadata={"xai": {"image_detail": detail}},
    )
    body, _ = await _send([messages_.Message(role="user", parts=[part])])
    assert body["input"][0]["content"][0]["detail"] == detail


@pytest.mark.parametrize("bad_detail", ["medium", "", 123])
async def test_image_detail_invalid_value_raises(bad_detail: Any) -> None:
    model, captured = _capture_request()
    part = messages_.FilePart(
        data="https://example.com/pic.png",
        media_type="image/png",
        provider_metadata={"xai": {"image_detail": bad_detail}},
    )
    with pytest.raises(ValueError, match="image_detail"):
        async with ai.stream(
            model, [messages_.Message(role="user", parts=[part])]
        ) as s:
            async for _ in s:
                pass
    assert captured == []


async def test_foreign_reasoning_dropped_and_xai_reasoning_replayed() -> None:
    msgs = [
        ai.user_message("Q1"),
        messages_.Message(
            role="assistant",
            parts=[
                messages_.ReasoningPart(
                    text="anthropic thought",
                    provider_metadata={"anthropic": {"signature": "sig-1"}},
                ),
                messages_.ReasoningPart(
                    text="xai thought",
                    provider_metadata={
                        "xai": {
                            "item_id": "rs_1",
                            "reasoning_encrypted_content": "enc_abc",
                        }
                    },
                ),
                messages_.TextPart(
                    text="A1",
                    provider_metadata={"xai": {"item_id": "msg_1"}},
                ),
            ],
        ),
        ai.user_message("Q2"),
    ]
    body, _ = await _send(msgs)
    assert body["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "Q1"}]},
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "xai thought"}],
            "encrypted_content": "enc_abc",
            "status": "completed",
        },
        {"role": "assistant", "content": "A1", "id": "msg_1"},
        {"role": "user", "content": [{"type": "input_text", "text": "Q2"}]},
    ]


async def test_b1_replay_deduplicates_web_search_and_image_generation() -> None:
    """Two-turn history with web_search and image_generation replays once."""
    ws_sse = (FIXTURES / "responses_web_search.sse").read_bytes()
    ig_sse = (FIXTURES / "responses_image_generation.sse").read_bytes()

    responses_queue = [ws_sse, ig_sse, PLAIN_SSE]
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=responses_queue.pop(0),
        )

    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    model = ai.Model(id="grok-4.20-0309-non-reasoning", provider=provider)

    # Turn 1: web_search
    async with ai.stream(
        model, [ai.user_message("PSF site?")], tools=[xai.tools.web_search()]
    ) as s1:
        async for _ in s1:
            pass
    msg1 = s1.message

    # Turn 2: image_generation
    async with ai.stream(
        model,
        [ai.user_message("PSF site?"), msg1, ai.user_message("Draw icon")],
        tools=[xai.tools.image_generation()],
    ) as s2:
        async for _ in s2:
            pass
    msg2 = s2.message

    # Turn 3: replay both turns
    async with ai.stream(
        model,
        [
            ai.user_message("PSF site?"),
            msg1,
            ai.user_message("Draw icon"),
            msg2,
            ai.user_message("Thanks"),
        ],
    ) as s3:
        async for _ in s3:
            pass

    turn3_input = captured[2]["input"]
    item_ids = [
        item["id"]
        for item in turn3_input
        if isinstance(item, dict) and "id" in item
    ]
    # Every output item id from turn 1 (ws_, tco_, msg_) and turn 2 (ig_, msg_)
    # must appear exactly once, never duplicated by return/file parts.
    assert len(item_ids) == len(set(item_ids))
    assert any(i.startswith("ws_") for i in item_ids)
    assert any(i.startswith("tco_") for i in item_ids)
    assert any(i.startswith("ig_") for i in item_ids)
    assert (
        sum(1 for item in turn3_input if item.get("type") == "web_search_call")
        == 1
    )
    assert (
        sum(
            1
            for item in turn3_input
            if item.get("type") == "image_generation_call"
        )
        == 1
    )
