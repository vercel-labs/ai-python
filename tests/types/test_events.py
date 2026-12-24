"""Tests for ``ai.types.events``."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator
from typing import Any

import pydantic
import pytest

import ai
from ai import models
from ai.types import events, messages


def test_omitted_message_only_serializes_id() -> None:
    adapter: pydantic.TypeAdapter[events.AgentEvent] = pydantic.TypeAdapter(
        events.OmitEventMessages[events.AgentEvent]
    )
    message = messages.Message(
        id="message-1",
        role="assistant",
        parts=[messages.TextPart(text="hello")],
    )
    event = events.TextDelta(message=message, chunk="hello")

    result = adapter.dump_python(event)

    assert result["message"] == {"id": "message-1"}


def test_omit_event_messages_annotation_omits_message() -> None:
    adapter: pydantic.TypeAdapter[events.AgentEvent] = pydantic.TypeAdapter(
        events.OmitEventMessages[events.AgentEvent]
    )
    event = events.TextDelta(chunk="hello")

    assert adapter.dump_python(event)["message"] == {"id": "<unset>"}
    assert b'"message":{"id":"<unset>"}' in adapter.dump_json(event)


async def test_message_hydrator_round_trips_replayed_message() -> None:
    original = messages.Message(
        id="message-1",
        role="assistant",
        parts=[
            messages.ReasoningPart(
                id="reasoning-1",
                text="thinking",
                provider_metadata={"provider": {"signature": "sig"}},
            ),
            messages.TextPart(id="text-1", text="hello world"),
            messages.ToolCallPart(
                id="tool-1",
                tool_call_id="tool-1",
                tool_name="weather",
                tool_args='{"city":"SF"}',
            ),
            messages.BuiltinToolCallPart(
                id="builtin-1",
                tool_call_id="builtin-1",
                tool_name="web_search",
                tool_args='{"query":"weather"}',
            ),
            messages.BuiltinToolReturnPart(
                id="builtin-result-1",
                tool_call_id="builtin-1",
                tool_name="web_search",
                result={"temperature": 65},
            ),
            messages.FilePart(
                id="file-1",
                data="https://example.com/chart.png",
                media_type="image/png",
                filename="chart.png",
            ),
        ],
        provider_metadata={"provider": {"response_id": "response-1"}},
    )
    originals = [
        original,
        messages.Message(
            id="message-2",
            role="assistant",
            parts=[messages.TextPart(id="text-2", text="goodbye")],
        ),
    ]
    compact: pydantic.TypeAdapter[events.Event] = pydantic.TypeAdapter(
        events.OmitEventMessages[events.Event]
    )
    regular: pydantic.TypeAdapter[events.Event] = pydantic.TypeAdapter(
        events.Event
    )
    hydrator = events.MessageHydrator()

    for message in originals:
        async with models.Stream.replay_message(message) as stream:
            async for event in stream:
                dumped = compact.dump_json(event)
                validated = regular.validate_json(dumped)
                assert validated.message.id == message.id
                assert validated.message.parts == []
                hydrator.feed(validated)

    assert hydrator.message == originals[-1]
    assert hydrator.messages == originals
    assert hydrator.messages_by_id == {
        message.id: message for message in originals
    }


def test_message_hydrator_messages_empty_until_fed() -> None:
    hydrator = events.MessageHydrator()

    assert hydrator.messages == []
    assert hydrator.messages_by_id == {}

    hydrator.feed(events.TextStart(block_id="text"))

    assert hydrator.messages == [hydrator.message]
    assert hydrator.messages_by_id == {hydrator.message.id: hydrator.message}


def test_message_hydrator_seeded_messages_wait_for_events() -> None:
    seed = messages.Message(id="seed", role="assistant", parts=[])
    hydrator = events.MessageHydrator(seed)

    assert hydrator.messages == []
    assert hydrator.messages_by_id == {}

    hydrator.feed(events.StreamStart(message=seed))

    assert hydrator.messages == [seed]
    assert hydrator.messages_by_id == {"seed": seed}


def test_message_hydrator_reconstructs_omitted_messages() -> None:
    compact: pydantic.TypeAdapter[events.Event] = pydantic.TypeAdapter(
        events.OmitEventMessages[events.Event]
    )
    regular: pydantic.TypeAdapter[events.Event] = pydantic.TypeAdapter(
        events.Event
    )
    message = messages.Message(id="message-1", role="assistant", parts=[])
    source: list[events.Event] = [
        events.StreamStart(message=message),
        events.TextStart(message=message, block_id="text-1"),
        events.TextDelta(message=message, block_id="text-1", chunk="hello"),
        events.TextDelta(message=message, block_id="text-1", chunk=" world"),
        events.TextEnd(message=message, block_id="text-1"),
        events.StreamEnd(
            message=message,
            provider_metadata={"provider": {"id": "1"}},
        ),
    ]
    hydrator = events.MessageHydrator()

    hydrated = [
        hydrator.feed(regular.validate_json(compact.dump_json(event)))
        for event in source
    ]

    assert hydrator.message.id == "message-1"
    assert hydrator.message.text == "hello world"
    assert hydrator.message.provider_metadata == {"provider": {"id": "1"}}
    assert all(
        isinstance(event, events.ModelEvent)
        and event.message is hydrator.message
        for event in hydrated
    )
    assert hydrator.ended


def test_message_hydrator_selects_message_without_stream_start() -> None:
    message = messages.Message(id="message", role="assistant", parts=[])
    hydrator = events.MessageHydrator()

    hydrator.feed(events.TextStart(message=message, block_id="text"))
    hydrated = hydrator.feed(
        events.TextDelta(message=message, block_id="text", chunk="hello")
    )

    assert hydrated.message is hydrator.message
    assert hydrator.message.id == "message"
    assert hydrator.message.text == "hello"


def test_message_hydrator_rejects_mismatched_seed_id() -> None:
    hydrator = events.MessageHydrator(
        messages.Message(id="seed", role="assistant", parts=[])
    )

    with pytest.raises(ValueError, match=r"seed.*'seed'.*'stream'"):
        hydrator.feed(
            events.StreamStart(
                message=messages.Message(
                    id="stream", role="assistant", parts=[]
                )
            )
        )


def test_message_hydrator_accepts_matching_seed_id() -> None:
    seed = messages.Message(id="message", role="assistant", parts=[])
    hydrator = events.MessageHydrator(seed)

    hydrated = hydrator.feed(events.StreamStart(message=seed))

    assert isinstance(hydrated, events.StreamStart)
    assert hydrated.message is seed


def test_message_hydrator_tracks_multiple_messages() -> None:
    hydrator = events.MessageHydrator()
    tool_message = messages.Message(id="tool-message", role="tool", parts=[])
    hook_message = messages.Message(
        id="hook-message", role="internal", parts=[]
    )
    assistant_1 = messages.Message(id="assistant-1", role="assistant", parts=[])
    assistant_2 = messages.Message(id="assistant-2", role="assistant", parts=[])
    source: list[events.AgentEvent] = [
        events.StreamStart(message=assistant_1),
        events.TextStart(message=assistant_1, block_id="text-1"),
        events.TextDelta(message=assistant_1, block_id="text-1", chunk="first"),
        events.StreamEnd(message=assistant_1),
        events.ToolCallResult(message=tool_message, results=[]),
        events.PendingHookEvent(
            message=hook_message,
            hook=messages.HookPart(
                hook_id="hook", hook_type="test", status="pending"
            ),
        ),
        events.StreamStart(message=assistant_2),
        events.TextStart(message=assistant_2, block_id="text-2"),
        events.TextDelta(
            message=assistant_2, block_id="text-2", chunk="second"
        ),
        events.StreamEnd(message=assistant_2),
    ]

    hydrated = [hydrator.feed(event) for event in source]

    assert [message.id for message in hydrator.messages] == [
        "assistant-1",
        "tool-message",
        "hook-message",
        "assistant-2",
    ]
    assert list(hydrator.messages_by_id) == [
        "assistant-1",
        "tool-message",
        "hook-message",
        "assistant-2",
    ]
    assert hydrator.messages_by_id["assistant-1"].text == "first"
    assert hydrator.message is hydrator.messages_by_id["assistant-2"]
    assert hydrator.message.text == "second"
    assert hydrated[4] is source[4]
    assert hydrated[5] is source[5]


def test_non_model_events_keep_message() -> None:
    adapter: pydantic.TypeAdapter[events.AgentEvent] = pydantic.TypeAdapter(
        events.OmitEventMessages[events.AgentEvent]
    )
    tool_message = messages.Message(id="tool-message", role="tool", parts=[])
    hook_message = messages.Message(
        id="hook-message", role="internal", parts=[]
    )
    source: list[events.AgentEvent] = [
        events.ToolCallResult(message=tool_message, results=[]),
        events.PendingHookEvent(
            message=hook_message,
            hook=messages.HookPart(
                hook_id="hook", hook_type="test", status="pending"
            ),
        ),
    ]

    dumped = [adapter.dump_python(event) for event in source]

    assert [item["message"]["id"] for item in dumped] == [
        "tool-message",
        "hook-message",
    ]


def test_omitted_model_event_validates_with_dummy_message() -> None:
    compact: pydantic.TypeAdapter[events.AgentEvent] = pydantic.TypeAdapter(
        events.OmitEventMessages[events.AgentEvent]
    )
    regular: pydantic.TypeAdapter[events.AgentEvent] = pydantic.TypeAdapter(
        events.AgentEvent
    )

    event = events.TextDelta(chunk="hello")
    restored = regular.validate_python(compact.dump_python(event))

    assert isinstance(restored, events.TextDelta)
    assert restored.message.id == event.message.id
    assert restored.message.parts == []


@pytest.mark.parametrize("dump", [False, True])
def test_hook_event_validation_dispatches_on_status(dump: bool) -> None:
    message = messages.Message(id="hook-message", role="internal", parts=[])
    hook: messages.HookPart[Any] = messages.HookPart(
        hook_id="hook", hook_type="test", status="resolved"
    )
    data = {"message": message, "hook": hook.model_dump() if dump else hook}

    restored = events.HookEvent.model_validate(data)

    assert isinstance(restored, events.ResolvedHookEvent)


def test_retry_round_trips_through_agent_event_union() -> None:
    adapter: pydantic.TypeAdapter[events.AgentEvent] = pydantic.TypeAdapter(
        events.AgentEvent
    )

    restored = adapter.validate_python({"kind": "retry"})

    assert isinstance(restored, events.Retry)
    assert adapter.dump_python(events.Retry(), mode="json") == {"kind": "retry"}


def test_message_hydrator_retry_discards_response_and_tool_results() -> None:
    hydrator = events.MessageHydrator()
    done = messages.Message(id="assistant-1", role="assistant", parts=[])
    retried = messages.Message(id="assistant-2", role="assistant", parts=[])
    tool_call = messages.ToolCallPart(
        tool_call_id="tc1", tool_name="search", tool_args='{"q":"full"}'
    )
    tool_message = messages.Message(
        id="tool-1",
        role="tool",
        parts=[
            messages.ToolResultPart(
                tool_call_id="tc1", tool_name="search", result="stale"
            )
        ],
    )

    for event in (
        events.StreamStart(message=done),
        events.TextStart(message=done, block_id="t1"),
        events.TextDelta(message=done, block_id="t1", chunk="done"),
        events.StreamEnd(message=done, finish_reason="stop"),
        events.StreamStart(message=retried),
        events.ToolStart(
            message=retried, tool_call_id="tc1", tool_name="search"
        ),
        events.ToolDelta(
            message=retried, tool_call_id="tc1", chunk='{"q":"par'
        ),
        events.StreamEnd(message=retried, finish_reason="tool_call"),
        events.ToolCallResult(message=tool_message, results=[]),
    ):
        hydrator.feed(event)
    assert [m.id for m in hydrator.messages] == [
        "assistant-1",
        "assistant-2",
        "tool-1",
    ]
    assert hydrator.ended

    retry = hydrator.feed(events.Retry())

    assert isinstance(retry, events.Retry)
    assert [m.id for m in hydrator.messages] == ["assistant-1"]
    assert list(hydrator.messages_by_id) == ["assistant-1"]
    assert hydrator.message.parts == []
    assert not hydrator.ended
    assert hydrator.finish_reason is None

    # The retried attempt reuses the message and tool call ids: neither
    # may pick up state from the discarded attempt.
    for event in (
        events.StreamStart(message=retried),
        events.ToolStart(
            message=retried, tool_call_id="tc1", tool_name="search"
        ),
        events.ToolDelta(
            message=retried, tool_call_id="tc1", chunk='{"q":"full"}'
        ),
    ):
        hydrator.feed(event)
    end = hydrator.feed(
        events.ToolEnd(message=retried, tool_call_id="tc1", tool_call=tool_call)
    )
    hydrator.feed(events.StreamEnd(message=retried, finish_reason="tool_call"))

    assert hydrator.ended
    assert end.tool_call.tool_args == '{"q":"full"}'
    assert [m.id for m in hydrator.messages] == ["assistant-1", "assistant-2"]
    assert hydrator.message is hydrator.messages_by_id["assistant-2"]
    assert hydrator.message.tool_calls[0].tool_args == '{"q":"full"}'


@pytest.mark.parametrize("retried_id", ["tc2", "tc1"])
def test_message_hydrator_drops_late_result_for_retried_tool_call(
    retried_id: str,
) -> None:
    hydrator = events.MessageHydrator()
    dropped = messages.Message(id="assistant-1", role="assistant", parts=[])
    retried = messages.Message(id="assistant-2", role="assistant", parts=[])

    def call(message: messages.Message, id: str) -> list[events.Event]:
        part = messages.ToolCallPart(
            tool_call_id=id, tool_name="search", tool_args="{}"
        )
        return [
            events.StreamStart(message=message),
            events.ToolStart(
                message=message, tool_call_id=id, tool_name="search"
            ),
            events.ToolEnd(message=message, tool_call_id=id, tool_call=part),
        ]

    def result(id: str) -> events.ToolCallResult:
        part = messages.ToolResultPart(
            tool_call_id=id, tool_name="search", result=id
        )
        return events.ToolCallResult(
            message=messages.Message(
                id=f"tool-{id}", role="tool", parts=[part]
            ),
            results=[part],
        )

    for event in call(dropped, "tc1"):
        hydrator.feed(event)
    hydrator.feed(events.Retry())
    for event in call(retried, retried_id):
        hydrator.feed(event)
    hydrator.feed(result("tc1"))
    hydrator.feed(result(retried_id))

    # A result for tc1 only survives if the retried response also called it.
    assert [m.id for m in hydrator.messages] == [
        "assistant-2",
        f"tool-{retried_id}",
    ]


def test_message_hydrator_retry_before_any_stream_is_noop() -> None:
    hydrator = events.MessageHydrator()
    retry = hydrator.feed(events.Retry())

    assert isinstance(retry, events.Retry)
    assert hydrator.messages == []


class TestReplayMessageEvents:
    async def test_reasoning_signature_survives_replay(self) -> None:
        """A signed reasoning part replayed through the Stream aggregator
        must keep its provider_metadata -- otherwise a rebuilt turn can't
        be replayed to the provider."""
        original = messages.Message(
            role="assistant",
            parts=[
                messages.ReasoningPart(
                    text="thinking hard",
                    provider_metadata={"anthropic": {"signature": "ErMJsig=="}},
                ),
                messages.TextPart(text="the answer is 42"),
            ],
        )

        async with models.Stream(
            events._replay_message_events(original)
        ) as stream:
            async for _ in stream:
                pass

        reasoning = [
            p
            for p in stream.message.parts
            if isinstance(p, messages.ReasoningPart)
        ]
        assert len(reasoning) == 1
        assert reasoning[0].text == "thinking hard"
        assert reasoning[0].provider_metadata == {
            "anthropic": {"signature": "ErMJsig=="}
        }

    async def test_reasoning_signature_on_end_event(self) -> None:
        """The signature rides on the ReasoningEnd event, mirroring how the
        real streaming adapters emit it."""
        msg = messages.Message(
            role="assistant",
            parts=[
                messages.ReasoningPart(
                    text="hmm",
                    provider_metadata={"anthropic": {"signature": "sig"}},
                )
            ],
        )

        reasoning_ends = [
            e
            async for e in events._replay_message_events(msg)
            if isinstance(e, events.ReasoningEnd)
        ]
        assert len(reasoning_ends) == 1
        assert reasoning_ends[0].provider_metadata == {
            "anthropic": {"signature": "sig"}
        }

    async def test_provider_metadata_survives_replay(self) -> None:
        """provider_metadata on every part, and the message itself, round-
        trips through the aggregator -- not just reasoning signatures."""
        original = messages.Message(
            role="assistant",
            parts=[
                messages.TextPart(text="hi", provider_metadata={"p": {"t": 1}}),
                messages.ToolCallPart(
                    tool_call_id="tc-1",
                    tool_name="weather",
                    tool_args="{}",
                    provider_metadata={"p": {"tc": 2}},
                ),
            ],
            provider_metadata={"p": {"msg": 3}},
        )

        async with models.Stream(
            events._replay_message_events(original)
        ) as stream:
            async for _ in stream:
                pass

        rebuilt = stream.message
        assert rebuilt.provider_metadata == {"p": {"msg": 3}}
        text = next(
            p for p in rebuilt.parts if isinstance(p, messages.TextPart)
        )
        assert text.provider_metadata == {"p": {"t": 1}}
        tool = next(
            p for p in rebuilt.parts if isinstance(p, messages.ToolCallPart)
        )
        assert tool.provider_metadata == {"p": {"tc": 2}}


@pytest.mark.parametrize(
    "data",
    [
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe",
        b"\xfb\xff",
        b"hello",
        b"",
    ],
)
def test_file_event_with_bytes_serializes_like_file_part(data: bytes) -> None:
    event = events.FileEvent(media_type="image/png", data=data)

    dumped = event.model_dump(mode="json")
    assert dumped["data"] == base64.b64encode(data).decode("ascii")
    assert (
        dumped["data"]
        == messages.FilePart(media_type="image/png", data=data).model_dump(
            mode="json"
        )["data"]
    )
    assert event.model_dump()["data"] == data

    restored = events.FileEvent.model_validate_json(event.model_dump_json())
    assert restored.data == base64.b64encode(data).decode("ascii")
    assert base64.b64decode(restored.data, validate=True) == data


@pytest.mark.parametrize(
    "data",
    [
        "https://example.com/image.png",
        "data:image/png;base64,+/8=",
        "+/8=",
    ],
)
def test_file_event_preserves_string_data(data: str) -> None:
    event = events.FileEvent(media_type="image/png", data=data)

    assert event.model_dump(mode="json")["data"] == data
    assert (
        events.FileEvent.model_validate_json(event.model_dump_json()).data
        == data
    )


async def test_replayed_message_with_bytes_gives_json_safe_events() -> None:
    data = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe"
    message = ai.assistant_message("image:", ai.file_part(data))

    async with ai.Stream.replay_message(message) as stream:
        async for event in stream:
            event.model_dump_json()


async def test_drop_discarded_drops_leftover_tool_output() -> None:
    def hook(tool_call_id: str) -> events.HookEvent:
        part: messages.HookPart[Any] = messages.HookPart(
            hook_id=f"h-{tool_call_id}",
            hook_type="ToolApproval",
            status="pending",
            tool_call_id=tool_call_id,
        )
        return events.HookEvent.for_hook(
            messages.Message(role="internal", parts=[part]), part
        )

    def result(tool_call_id: str) -> events.ToolCallResult:
        part = messages.ToolResultPart(
            tool_call_id=tool_call_id, tool_name="search", result="r"
        )
        return events.ToolCallResult(
            message=messages.Message(role="tool", parts=[part]),
            results=[part],
        )

    def partial(tool_call_id: str) -> events.PartialToolCallResult:
        return events.PartialToolCallResult(
            tool_call_id=tool_call_id, value="p"
        )

    stream = [
        events.StreamStart(),
        events.ToolStart(tool_call_id="tc1", tool_name="search"),
        events.ToolStart(tool_call_id="tc2", tool_name="search"),
        events.Retry(),
        events.StreamStart(),
        events.ToolStart(tool_call_id="tc2", tool_name="search"),
    ]
    # tc1 was discarded; tc2 came back in the retried response.
    dropped = [result("tc1"), partial("tc1"), hook("tc1")]
    kept = [result("tc2"), partial("tc2"), hook("tc2")]

    async def source() -> AsyncGenerator[events.BaseEvent]:
        for event in [*stream, *dropped, *kept]:
            yield event

    out = [e async for e in events.drop_discarded(source())]
    assert out == [*stream, *kept]


async def test_sources_are_added_to_the_message_and_replayed() -> None:
    url = messages.SourceUrlPart(id="s1", url="https://example.com")
    document = messages.SourceDocumentPart(
        id="s2", media_type="application/pdf", title="Report"
    )
    hydrator = events.MessageHydrator()
    for event in (
        events.TextStart(block_id="t1"),
        events.TextDelta(block_id="t1", chunk="Hi"),
        events.SourceEvent(source=url),
        events.TextEnd(block_id="t1"),
        events.SourceEvent(source=document),
        events.StreamEnd(),
    ):
        hydrator.feed(event)

    assert hydrator.message.text == "Hi"
    assert hydrator.message.sources == [url, document]
    restored = messages.Message.model_validate_json(
        hydrator.message.model_dump_json()
    )
    assert restored.sources == [url, document]

    async with ai.Stream.replay_message(hydrator.message) as stream:
        replayed = [
            event.source
            async for event in stream
            if isinstance(event, events.SourceEvent)
        ]
    assert replayed == [url, document]


def test_source_event_round_trips_through_json() -> None:
    event = events.SourceEvent(
        source=messages.SourceDocumentPart(
            id="s1", media_type="application/pdf", title="Report"
        )
    )
    restored = events.SourceEvent.model_validate_json(event.model_dump_json())
    assert restored.source == event.source
