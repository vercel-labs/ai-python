from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import pydantic
import pytest

import ai
from ai.types import messages as messages_
from ai.types.messages import MessageBundle
from ai.ui.ai_sdk import to_messages, to_ui_messages
from ai.ui.ai_sdk.inbound_messages import _normalize_ui_messages
from ai.ui.ai_sdk.ui_messages import UIMessage, UIToolPart


class InboundWeather(pydantic.BaseModel):
    temp: int


def _ui(role: str, *parts: dict[str, Any], id: str = "m1") -> UIMessage:
    return UIMessage.model_validate(
        {"id": id, "role": role, "parts": list(parts)}
    )


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _tool(
    tool_name: str,
    tool_call_id: str,
    state: str,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "type": f"tool-{tool_name}",
        "toolCallId": tool_call_id,
        "state": state,
        **extra,
    }


def test_to_messages_user_text() -> None:
    messages, approvals = to_messages([_ui("user", _text("hello"))])
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].text == "hello"
    assert approvals == []


def test_to_messages_splits_at_tool_boundary() -> None:
    messages, _ = to_messages(
        [
            _ui(
                "assistant",
                _text("before"),
                _tool(
                    "search",
                    "tc1",
                    "output-available",
                    input={"q": "x"},
                    output={"hits": 3},
                ),
                _text("after"),
            )
        ]
    )
    assert [m.role for m in messages] == ["assistant", "tool", "assistant"]
    assert messages[1].tool_results[0].tool_call_id == "tc1"


@pytest.mark.parametrize(
    "tool_part",
    [
        _tool("search", "tc1", "input-streaming", input={"q": "par"}),
        {
            "type": "dynamic-tool",
            "toolName": "search",
            "toolCallId": "tc1",
            "state": "input-streaming",
            "input": {"q": "par"},
        },
        {
            "type": "tool-invocation",
            "toolName": "search",
            "toolInvocationId": "tc1",
            "state": "input-streaming",
            "args": {"q": "par"},
        },
    ],
)
def test_to_messages_skips_incomplete_tool_calls(
    tool_part: dict[str, Any],
) -> None:
    messages, approvals = to_messages(
        [_ui("assistant", _text("Searching"), tool_part)]
    )

    assert approvals == []
    assert len(messages) == 1
    assert messages[0].text == "Searching"
    assert messages[0].tool_calls == []


def test_to_messages_keeps_deferred_approval_tombstone() -> None:
    """Deferred approvals carry no response — leave the tombstone in history."""
    messages, _ = to_messages(
        [
            _ui(
                "assistant",
                _tool(
                    "delete",
                    "tc1",
                    "approval-requested",
                    approval={"id": "approve_tc1"},
                ),
            )
        ],
    )
    assert [m.role for m in messages] == ["assistant", "internal"]
    hook_part = messages[1].parts[0]
    assert isinstance(hook_part, messages_.HookPart)
    assert hook_part.hook_type == "ToolApproval"
    assert hook_part.status == "pending"


def test_to_messages_drops_resolved_approval_tombstone() -> None:
    """Resolved approvals come back via the side-channel."""
    messages, approvals = to_messages(
        [
            _ui(
                "assistant",
                _tool(
                    "delete",
                    "tc1",
                    "approval-responded",
                    approval={
                        "id": "approve_tc1",
                        "approved": True,
                        "reason": None,
                    },
                ),
            )
        ],
    )
    assert [m.role for m in messages] == ["assistant"]
    assert [a.hook_id for a in approvals] == ["approve_tc1"]


def test_to_messages_keeps_trailing_assistant_when_approved() -> None:
    messages, approvals = to_messages(
        [
            _ui("user", _text("delete it"), id="u1"),
            _ui(
                "assistant",
                _tool(
                    "delete",
                    "tc1",
                    "approval-responded",
                    approval={
                        "id": "approve_tc1",
                        "approved": True,
                        "reason": None,
                    },
                ),
                id="a1",
            ),
        ],
    )
    assert [m.role for m in messages] == ["user", "assistant"]
    assert [a.hook_id for a in approvals] == ["approve_tc1"]


def test_normalize_ui_messages_heals_stale_tool_state() -> None:
    ui = [
        _ui(
            "assistant",
            _tool("x", "tc1", "input-available", output={"ok": True}),
        )
    ]
    normalized = _normalize_ui_messages(ui)
    tool_part = normalized[0].parts[0]
    assert isinstance(tool_part, UIToolPart)
    assert tool_part.state == "output-available"


def test_to_messages_rejects_empty_user() -> None:
    ui = [UIMessage.model_validate({"id": "u1", "role": "user", "parts": []})]
    with pytest.raises(ValueError):
        to_messages(ui)


def test_subagent_bundle_round_trips_via_metadata() -> None:
    """A sub-agent MessageBundle survives outbound -> inbound.

    The transcript rides the UI tool part's ``output`` as a list of
    UIMessages; the ``toolResultKinds`` adapter metadata carries the
    ``"messages"`` signal to rebuild the bundle.  ``model_input`` is left
    unset here -- populating it requires the tool registry, which lives in
    :meth:`Agent.run`.
    """
    turn = "turn-1"
    bundle = MessageBundle(
        messages=(
            messages_.Message(
                role="assistant",
                parts=[messages_.TextPart(text="Mars has two moons.")],
            ),
        )
    )
    internal = [
        messages_.Message(
            id="a1",
            turn_id=turn,
            role="assistant",
            parts=[
                messages_.ToolCallPart(
                    tool_call_id="tc1",
                    tool_name="research",
                    tool_args="{}",
                )
            ],
        ),
        messages_.Message(
            id="t1",
            turn_id=turn,
            role="tool",
            parts=[
                messages_.ToolResultPart(
                    tool_call_id="tc1",
                    tool_name="research",
                    result=bundle,
                    result_kind="special",
                )
            ],
        ),
    ]

    ui = to_ui_messages(internal)
    restored, _ = to_messages(ui)

    tool_msgs = [m for m in restored if m.role == "tool"]
    assert len(tool_msgs) == 1
    result_part = tool_msgs[0].tool_results[0]
    assert result_part.result_kind == "special"
    assert isinstance(result_part.result, MessageBundle)
    assert len(result_part.result.messages) == 1
    inner = result_part.result.messages[0]
    assert inner.role == "assistant"
    assert inner.text == "Mars has two moons."
    assert not result_part.has_model_input


def test_multi_bubble_subagent_bundle_round_trips_as_list() -> None:
    """A transcript spanning multiple bubbles round-trips via a list output."""
    turn = "turn-1"
    bundle = MessageBundle(
        messages=(
            messages_.Message(
                role="assistant",
                turn_id="s1",
                parts=[messages_.TextPart(text="first")],
            ),
            messages_.Message(
                role="assistant",
                turn_id="s2",
                parts=[messages_.TextPart(text="second")],
            ),
        )
    )
    internal = [
        messages_.Message(
            id="a1",
            turn_id=turn,
            role="assistant",
            parts=[
                messages_.ToolCallPart(
                    tool_call_id="tc1", tool_name="research", tool_args="{}"
                )
            ],
        ),
        messages_.Message(
            id="t1",
            turn_id=turn,
            role="tool",
            parts=[
                messages_.ToolResultPart(
                    tool_call_id="tc1",
                    tool_name="research",
                    result=bundle,
                    result_kind="special",
                )
            ],
        ),
    ]

    restored, _ = to_messages(to_ui_messages(internal))

    result_part = next(m for m in restored if m.role == "tool").tool_results[0]
    assert isinstance(result_part.result, MessageBundle)
    assert [m.text for m in result_part.result.messages] == ["first", "second"]


def test_content_result_round_trips_via_metadata() -> None:
    """A content tool result survives outbound -> inbound as ContentOutput.

    The multipart payload rides the UI tool part's ``output``; the
    ``toolResultKinds`` adapter metadata carries the signal to rehydrate it.
    """
    fp = messages_.FilePart(data=b"img-bytes", media_type="image/png")
    turn = "turn-1"
    internal = [
        messages_.Message(
            id="a1",
            turn_id=turn,
            role="assistant",
            parts=[
                messages_.ToolCallPart(
                    tool_call_id="tc1",
                    tool_name="read",
                    tool_args="{}",
                )
            ],
        ),
        messages_.Message(
            id="t1",
            turn_id=turn,
            role="tool",
            parts=[
                messages_.ToolResultPart(
                    tool_call_id="tc1",
                    tool_name="read",
                    result=messages_.ContentOutput(
                        value=[messages_.TextPart(text="desc"), fp]
                    ),
                    result_kind="special",
                )
            ],
        ),
    ]

    ui = to_ui_messages(internal)
    restored, _ = to_messages(ui)

    tool_msgs = [m for m in restored if m.role == "tool"]
    assert len(tool_msgs) == 1
    part = tool_msgs[0].tool_results[0]
    assert part.result_kind == "special"
    assert isinstance(part.result, messages_.ContentOutput)
    text_part, file_part = part.result.value
    assert isinstance(text_part, messages_.TextPart)
    assert text_part.text == "desc"
    assert isinstance(file_part, messages_.FilePart)
    assert file_part.media_type == "image/png"


def test_to_messages_validates_agent_tool_normal_return_annotation() -> None:
    @ai.tool
    async def weather() -> InboundWeather:
        return InboundWeather(temp=1)

    messages, _ = to_messages(
        [
            _ui(
                "assistant",
                _tool(
                    "weather",
                    "tc1",
                    "output-available",
                    input={},
                    output={"temp": "72"},
                ),
                id="a1",
            )
        ],
        tools=[weather],
    )

    tool_msgs = [m for m in messages if m.role == "tool"]
    part = tool_msgs[0].tool_results[0]
    assert isinstance(part.result, InboundWeather)
    assert part.result.temp == 72


def test_to_messages_validates_tool_outputs_with_agent_tool_aggregator() -> (
    None
):
    @ai.tool(aggregator=ai.agents.LastAggregator)
    async def weather() -> AsyncGenerator[InboundWeather]:
        yield InboundWeather(temp=1)

    messages, _ = to_messages(
        [
            _ui(
                "assistant",
                _tool(
                    "weather",
                    "tc1",
                    "output-available",
                    input={},
                    output={"temp": "72"},
                ),
                id="a1",
            )
        ],
        tools=[weather],
    )

    tool_msgs = [m for m in messages if m.role == "tool"]
    part = tool_msgs[0].tool_results[0]
    assert isinstance(part.result, InboundWeather)
    assert part.result.temp == 72


def test_to_messages_validates_agent_tool_annotated_aggregator_output() -> None:
    @ai.tool
    async def weather() -> ai.StreamingStatusTool[InboundWeather]:
        yield InboundWeather(temp=1)

    messages, _ = to_messages(
        [
            _ui(
                "assistant",
                _tool(
                    "weather",
                    "tc1",
                    "output-available",
                    input={},
                    output={"temp": "72"},
                ),
                id="a1",
            )
        ],
        tools=[weather],
    )

    tool_msgs = [m for m in messages if m.role == "tool"]
    part = tool_msgs[0].tool_results[0]
    assert isinstance(part.result, InboundWeather)
    assert part.result.temp == 72


def test_to_messages_validates_agent_tool_annotated_message_aggregator() -> (
    None
):
    @ai.tool
    async def research() -> ai.SubAgentTool:
        yield ai.events.StreamStart()

    messages, _ = to_messages(
        [
            _ui(
                "assistant",
                _tool(
                    "research",
                    "tc1",
                    "output-available",
                    input={},
                    output={
                        "type": "messages",
                        "messages": [
                            {
                                "role": "assistant",
                                "parts": [{"kind": "text", "text": "ok"}],
                            }
                        ],
                    },
                ),
                id="a1",
            )
        ],
        tools=[research],
    )

    tool_msgs = [m for m in messages if m.role == "tool"]
    part = tool_msgs[0].tool_results[0]
    assert isinstance(part.result, MessageBundle)
    assert part.result.messages[0].text == "ok"


def test_to_messages_validates_agent_tool_passed_aggregator_output() -> None:
    @ai.tool(aggregator=ai.agents.MessageAggregator)
    async def research() -> AsyncGenerator[ai.events.AgentEvent]:
        yield ai.events.StreamStart()

    messages, _ = to_messages(
        [
            _ui(
                "assistant",
                _tool(
                    "research",
                    "tc1",
                    "output-available",
                    input={},
                    output={
                        "type": "messages",
                        "messages": [
                            {
                                "role": "assistant",
                                "parts": [{"kind": "text", "text": "ok"}],
                            }
                        ],
                    },
                ),
                id="a1",
            )
        ],
        tools=[research],
    )

    tool_msgs = [m for m in messages if m.role == "tool"]
    part = tool_msgs[0].tool_results[0]
    assert isinstance(part.result, MessageBundle)
    assert part.result.messages[0].text == "ok"


def test_to_messages_passthrough_keeps_wire_shape() -> None:
    """Non-UIMessage tool outputs stay in their wire form."""
    ui = [
        _ui("user", _text("hi"), id="u1"),
        _ui(
            "assistant",
            _tool(
                "ping",
                "tc1",
                "output-available",
                input={},
                output={"pong": True},
            ),
            id="a1",
        ),
    ]
    messages, _ = to_messages(ui)
    tool_msgs = [m for m in messages if m.role == "tool"]
    part = tool_msgs[0].tool_results[0]
    assert part.result == {"pong": True}


def test_to_messages_accepts_metadata_and_ui_only_parts() -> None:
    ui = [
        UIMessage.model_validate(
            {
                "id": "a1",
                "role": "assistant",
                "metadata": {"trace": "t1"},
                "parts": [
                    {"type": "custom", "kind": "openai.compaction"},
                    {
                        "type": "data-weather",
                        "id": "weather-1",
                        "data": {"status": "loading"},
                    },
                    {
                        "type": "source-url",
                        "sourceId": "src-1",
                        "url": "https://example.com",
                    },
                    {
                        "type": "reasoning-file",
                        "mediaType": "image/png",
                        "url": "data:image/png;base64,AAAA",
                    },
                    {
                        "type": "text",
                        "text": "visible",
                        "providerMetadata": {"provider": {"k": "v"}},
                    },
                ],
            }
        )
    ]

    messages, approvals = to_messages(ui)

    assert approvals == []
    assert len(messages) == 1
    assert messages[0].text == "visible"
    source, text = messages[0].parts
    assert isinstance(source, messages_.SourceUrlPart)
    assert source.id == "src-1"
    assert isinstance(text, messages_.TextPart)
    assert text.provider_metadata == {"provider": {"k": "v"}}


def test_to_messages_dynamic_provider_executed_tool_becomes_builtin() -> None:
    messages, _ = to_messages(
        [
            _ui(
                "assistant",
                {
                    "type": "dynamic-tool",
                    "toolName": "web_search",
                    "toolCallId": "tc1",
                    "state": "output-available",
                    "input": {"query": "ai"},
                    "output": [{"title": "result"}],
                    "providerExecuted": True,
                    "callProviderMetadata": {"provider": {"call": 1}},
                    "resultProviderMetadata": {"provider": {"result": 1}},
                },
            )
        ]
    )

    assert len(messages) == 1
    assert messages[0].role == "assistant"
    [call] = messages[0].builtin_tool_calls
    [result] = messages[0].builtin_tool_returns
    assert call.tool_name == "web_search"
    assert call.tool_args == '{"query": "ai"}'
    assert call.provider_metadata == {"provider": {"call": 1}}
    assert result.result == [{"title": "result"}]
    assert result.provider_metadata == {"provider": {"result": 1}}


def _message_with_sources() -> messages_.Message:
    return messages_.Message(
        id="a1",
        turn_id="turn-1",
        role="assistant",
        parts=[
            messages_.TextPart(id="p1", text="Hi"),
            messages_.SourceUrlPart(
                id="s1",
                url="https://example.com",
                title="Example",
                provider_metadata={"google": {"rank": 1}},
            ),
            messages_.SourceDocumentPart(
                id="s2",
                media_type="application/pdf",
                title="Report",
                filename="report.pdf",
            ),
        ],
    )


def test_sources_round_trip() -> None:
    message = _message_with_sources()
    ui = to_ui_messages([message], send_sources=True)
    wire = [m.model_dump(mode="json", exclude_none=True) for m in ui]

    restored, _ = to_messages([UIMessage.model_validate(m) for m in wire])

    assert restored == [message]


def test_sources_are_left_out_by_default() -> None:
    message = _message_with_sources()
    restored, _ = to_messages(to_ui_messages([message]))

    [assistant] = restored
    assert not assistant.sources
    # The part ids still line up with what the client got.
    assert [p.id for p in assistant.parts] == ["p1"]
    assert len(message.sources) == 2


@pytest.mark.parametrize("send_sources", [True, False])
def test_subagent_sources_follow_the_setting(send_sources: bool) -> None:
    bundle = MessageBundle(messages=(_message_with_sources(),))
    internal = [
        messages_.Message(
            role="assistant",
            turn_id="turn-1",
            parts=[
                messages_.ToolCallPart(
                    tool_call_id="tc1", tool_name="research", tool_args="{}"
                )
            ],
        ),
        messages_.Message(
            role="tool",
            turn_id="turn-1",
            parts=[
                messages_.ToolResultPart(
                    tool_call_id="tc1",
                    tool_name="research",
                    result=bundle,
                    result_kind="special",
                )
            ],
        ),
    ]

    restored, _ = to_messages(
        to_ui_messages(internal, send_sources=send_sources)
    )

    result = restored[1].tool_results[0].result
    assert isinstance(result, MessageBundle)
    assert len(result.messages[0].sources) == (2 if send_sources else 0)


def test_source_after_a_tool_call_stays_in_its_message() -> None:
    source = messages_.SourceUrlPart(id="s1", url="https://example.com")
    internal = [
        messages_.Message(
            id="a1",
            role="assistant",
            turn_id="turn-1",
            parts=[
                messages_.ToolCallPart(
                    id="p1", tool_call_id="tc1", tool_name="f", tool_args="{}"
                ),
                source,
            ],
        ),
        messages_.Message(
            id="t1",
            role="tool",
            turn_id="turn-1",
            parts=[
                messages_.ToolResultPart(
                    id="p2", tool_call_id="tc1", tool_name="f", result="ok"
                )
            ],
        ),
    ]

    restored, _ = to_messages(to_ui_messages(internal, send_sources=True))

    assert [(m.id, m.role) for m in restored] == [
        ("a1", "assistant"),
        ("t1", "tool"),
    ]
    assert restored[0].sources == [source]


@pytest.mark.parametrize(
    ("with_call", "after_result"),
    [
        ([], ["s1"]),
        (["s1"], []),
        (["s1"], ["s2"]),
        # A provider can repeat an id in the next step.
        (["s1"], ["s1"]),
    ],
)
def test_sources_around_a_tool_result_round_trip(
    with_call: list[str], after_result: list[str]
) -> None:
    def sources(ids: list[str]) -> list[messages_.Part]:
        return [
            messages_.SourceUrlPart(id=i, url="https://example.com")
            for i in ids
        ]

    internal = [
        messages_.Message(
            id="a1",
            role="assistant",
            turn_id="turn-1",
            parts=[
                messages_.ToolCallPart(
                    id="p1", tool_call_id="tc1", tool_name="f", tool_args="{}"
                ),
                *sources(with_call),
            ],
        ),
        messages_.Message(
            id="t1",
            role="tool",
            turn_id="turn-1",
            parts=[
                messages_.ToolResultPart(
                    id="p2",
                    tool_call_id="tc1",
                    tool_name="f",
                    result={"ok": True},
                )
            ],
        ),
        messages_.Message(
            id="a2",
            role="assistant",
            turn_id="turn-1",
            parts=[
                *sources(after_result),
                messages_.TextPart(id="p3", text="Hi"),
            ],
        ),
    ]

    restored, _ = to_messages(to_ui_messages(internal, send_sources=True))

    assert restored == internal


def test_step_start_separates_sources_without_metadata() -> None:
    def source(source_id: str) -> dict[str, Any]:
        return {
            "type": "source-url",
            "sourceId": source_id,
            "url": "https://example.com",
        }

    ui = _ui(
        "assistant",
        {"type": "step-start"},
        {
            "type": "tool-f",
            "toolCallId": "tc1",
            "state": "output-available",
            "input": {},
            "output": "ok",
        },
        source("s1"),
        {"type": "step-start"},
        source("s2"),
        {"type": "text", "text": "Hi"},
    )

    messages, _ = to_messages([ui])

    assert [(m.role, [s.id for s in m.sources]) for m in messages] == [
        ("assistant", ["s1"]),
        ("tool", []),
        ("assistant", ["s2"]),
    ]


def test_user_message_with_only_a_source_has_no_content() -> None:
    ui = _ui(
        "user",
        {"type": "source-url", "sourceId": "s1", "url": "https://example.com"},
    )
    with pytest.raises(ValueError, match="no content"):
        to_messages([ui])
