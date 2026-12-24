"""Live event stream conversion for the AI SDK UI protocol."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import pydantic

from ...types import events as events_
from ...types import media
from ...types import messages as messages_
from ...types.messages import MessageBundle
from . import approvals, outbound_messages, ui_events
from .tool_utils import normalize_tool_input

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterable


def _tool_error_text(part: messages_.ToolResultPart) -> str:
    """Best-effort error text extraction from a failed tool result."""
    result = part.result
    if isinstance(result, str) and result:
        return result
    if isinstance(result, dict):
        for key in ("error", "message", "detail"):
            value = result.get(key)
            if isinstance(value, str) and value:
                return value
    return "Tool execution failed"


def _to_wire_output(snapshot: Any, *, send_sources: bool) -> Any:
    """Convert an aggregator snapshot to its UI wire representation.

    For ``MessageBundle`` (sub-agent transcripts) this follows the AI SDK
    sub-agent convention -- a single ``UIMessage`` for the common one-bubble
    case, a JSON list only when the transcript spans multiple bubbles -- and
    is paired with a ``toolResultKinds`` ``"messages"`` hint so the inbound
    side can rebuild the bundle.  Other snapshot types pass through unchanged.

    Returns ``None`` if the bundle has no messages yet (e.g. a streaming
    sub-agent that has produced nothing); callers should skip emitting in
    that case.
    """
    if isinstance(snapshot, MessageBundle):
        return outbound_messages.bundle_to_wire_output(
            snapshot, send_sources=send_sources
        )
    return snapshot


_FINISH_REASON_TO_UI: dict[str, ui_events.FinishReason] = {
    "stop": "stop",
    "length": "length",
    "content_filter": "content-filter",
    "tool_call": "tool-calls",
    "error": "error",
    "other": "other",
}


def _finish_reason_to_ui(finish_reason: str | None) -> ui_events.FinishReason:
    """Map an internal finish reason onto the AI SDK UI wire value.

    Internal events use the OpenTelemetry ``gen_ai`` vocabulary
    (``content_filter``, ``tool_call``) while the UI protocol uses kebab-case
    (``content-filter``, ``tool-calls``).  Unknown values become ``other``
    and a missing reason defaults to ``stop``.
    """
    if finish_reason is None:
        return "stop"
    return _FINISH_REASON_TO_UI.get(finish_reason, "other")


class _StreamState:
    """Single-pass state across one ``to_stream()`` call."""

    def __init__(self, *, send_sources: bool) -> None:
        self.send_sources = send_sources
        self.emitted_start: bool = False
        self.in_step: bool = False
        self.step_ended: bool = False
        self.finish_reason: str | None = None

        self.started_tool_inputs: set[str] = set()
        self.tool_names: dict[str, str] = {}
        self.input_available_emitted: set[str] = set()
        self.emitted_tool_results: set[str] = set()
        self.emitted_approval_requests: set[str] = set()

        self.open_text_ids: set[str] = set()
        self.open_reasoning_ids: set[str] = set()
        self.source_messages: dict[str, messages_.Message] = {}

        # Per-tool-call aggregators for streaming generator tools.  Each
        # PartialToolCallResult feeds its value into the aggregator and
        # the snapshot goes out as a preliminary tool output.
        self.partial_aggregators: dict[
            str, events_.Aggregator[Any, Any, Any]
        ] = {}

    # -- boundary helpers ----------------------------------------------------

    def _track_source_message(self, message: messages_.Message | None) -> None:
        if message is None or message.id == "<unset>":
            return
        self.source_messages[message.id] = message

    def _latest_assistant_metadata(self) -> Any | None:
        messages = [
            msg
            for msg in self.source_messages.values()
            if msg.role != "system" and msg.parts
        ]
        ui_messages = outbound_messages.to_ui_messages(
            messages, send_sources=self.send_sources
        )
        for message in reversed(ui_messages):
            if message.role == "assistant":
                return message.metadata
        return None

    def _close_open_blocks(self) -> list[ui_events.UIMessageStreamEvent]:
        events: list[ui_events.UIMessageStreamEvent] = []
        for rid in self.open_reasoning_ids:
            events.append(ui_events.UIReasoningEndEvent(id=rid))
        self.open_reasoning_ids.clear()
        for tid in self.open_text_ids:
            events.append(ui_events.UITextEndEvent(id=tid))
        self.open_text_ids.clear()
        return events

    def _ensure_started(
        self,
        message_id: str | None = None,
    ) -> list[ui_events.UIMessageStreamEvent]:
        """Lazily emit UIStartEvent / UIStartStepEvent on the first event."""
        events: list[ui_events.UIMessageStreamEvent] = []

        if not self.emitted_start:
            events.append(ui_events.UIStartEvent(message_id=message_id))
            self.emitted_start = True

        if not self.in_step:
            events.append(ui_events.UIStartStepEvent())
            self.in_step = True

        return events

    # -- phase: streaming events --------------------------------------------

    def on_event(
        self, event: events_.Event
    ) -> list[ui_events.UIMessageStreamEvent]:
        out: list[ui_events.UIMessageStreamEvent] = []
        self._track_source_message(event.message)

        # Lazily open the UI message on the first streaming event.
        if not self.emitted_start:
            message = event.message
            message_id = None
            if message.role == "assistant":
                if message.turn_id is not None:
                    message_id = message.turn_id
                elif message.id != "<unset>":
                    message_id = message.id
            out.extend(self._ensure_started(message_id))

        match event:
            case events_.StreamEnd():
                self.finish_reason = event.finish_reason
                self.step_ended = True

            case events_.StreamStart():
                # If we have seen an earlier StreamEnd, then we want
                # to close out the current step on a StreamStart and
                # start a new one.  This makes it easy to find the
                # start of each assistant turn.
                if self.step_ended:
                    self.step_ended = False
                    out.append(ui_events.UIFinishStepEvent())
                    out.append(ui_events.UIStartStepEvent())

            case events_.TextStart(block_id=pid):
                self.open_text_ids.add(pid)
                out.append(
                    ui_events.UITextStartEvent(
                        id=pid,
                        provider_metadata=event.provider_metadata,
                    )
                )

            case events_.TextDelta(block_id=pid, chunk=chunk):
                if pid not in self.open_text_ids:
                    self.open_text_ids.add(pid)
                    out.append(
                        ui_events.UITextStartEvent(
                            id=pid,
                            provider_metadata=event.provider_metadata,
                        )
                    )
                out.append(
                    ui_events.UITextDeltaEvent(
                        id=pid,
                        delta=chunk,
                        provider_metadata=event.provider_metadata,
                    )
                )

            case events_.TextEnd(block_id=pid):
                if pid in self.open_text_ids:
                    self.open_text_ids.discard(pid)
                    out.append(
                        ui_events.UITextEndEvent(
                            id=pid,
                            provider_metadata=event.provider_metadata,
                        )
                    )

            case events_.ReasoningStart(block_id=pid):
                self.open_reasoning_ids.add(pid)
                out.append(
                    ui_events.UIReasoningStartEvent(
                        id=pid,
                        provider_metadata=event.provider_metadata,
                    )
                )

            case events_.ReasoningDelta(block_id=pid, chunk=chunk):
                if pid not in self.open_reasoning_ids:
                    self.open_reasoning_ids.add(pid)
                    out.append(
                        ui_events.UIReasoningStartEvent(
                            id=pid,
                            provider_metadata=event.provider_metadata,
                        )
                    )
                out.append(
                    ui_events.UIReasoningDeltaEvent(
                        id=pid,
                        delta=chunk,
                        provider_metadata=event.provider_metadata,
                    )
                )

            case events_.ReasoningEnd(block_id=pid):
                if pid in self.open_reasoning_ids:
                    self.open_reasoning_ids.discard(pid)
                    out.append(
                        ui_events.UIReasoningEndEvent(
                            id=pid,
                            provider_metadata=event.provider_metadata,
                        )
                    )

            case events_.ToolStart(tool_call_id=tcid, tool_name=name):
                self.tool_names[tcid] = name
                if tcid in self.started_tool_inputs:
                    return out
                self.started_tool_inputs.add(tcid)
                out.append(
                    ui_events.UIToolInputStartEvent(
                        tool_call_id=tcid,
                        tool_name=name,
                        provider_metadata=event.provider_metadata,
                    )
                )

            case events_.ToolDelta(tool_call_id=tcid, chunk=chunk):
                if tcid not in self.started_tool_inputs:
                    self.started_tool_inputs.add(tcid)
                    out.append(
                        ui_events.UIToolInputStartEvent(
                            tool_call_id=tcid,
                            tool_name=self.tool_names.get(tcid, ""),
                            provider_metadata=event.provider_metadata,
                        )
                    )
                out.append(
                    ui_events.UIToolInputDeltaEvent(
                        tool_call_id=tcid,
                        input_text_delta=chunk,
                    )
                )

            case events_.ToolEnd():
                pass

            case events_.BuiltinToolStart(tool_call_id=tcid, tool_name=name):
                self.tool_names[tcid] = name
                if tcid in self.started_tool_inputs:
                    return out
                self.started_tool_inputs.add(tcid)
                out.append(
                    ui_events.UIToolInputStartEvent(
                        tool_call_id=tcid,
                        tool_name=name,
                        provider_executed=True,
                        provider_metadata=event.provider_metadata,
                        dynamic=True,
                    )
                )

            case events_.BuiltinToolDelta(tool_call_id=tcid, chunk=chunk):
                if tcid not in self.started_tool_inputs:
                    self.started_tool_inputs.add(tcid)
                    out.append(
                        ui_events.UIToolInputStartEvent(
                            tool_call_id=tcid,
                            tool_name=self.tool_names.get(tcid, ""),
                            provider_executed=True,
                            provider_metadata=event.provider_metadata,
                            dynamic=True,
                        )
                    )
                out.append(
                    ui_events.UIToolInputDeltaEvent(
                        tool_call_id=tcid,
                        input_text_delta=chunk,
                    )
                )

            case events_.BuiltinToolEnd(tool_call_id=tcid, tool_call=tc):
                if tcid not in self.input_available_emitted:
                    self.input_available_emitted.add(tcid)
                    out.append(
                        ui_events.UIToolInputAvailableEvent(
                            tool_call_id=tcid,
                            tool_name=tc.tool_name,
                            input=normalize_tool_input(tc.tool_args),
                            provider_executed=True,
                            provider_metadata=tc.provider_metadata
                            or event.provider_metadata,
                            dynamic=True,
                        )
                    )

            case events_.BuiltinToolResult(tool_call_id=tcid, result=result):
                if tcid in self.emitted_tool_results:
                    return out
                self.emitted_tool_results.add(tcid)
                if result.is_error:
                    out.append(
                        ui_events.UIToolOutputErrorEvent(
                            tool_call_id=tcid,
                            error_text=str(result.result),
                            provider_executed=True,
                            provider_metadata=result.provider_metadata
                            or event.provider_metadata,
                            dynamic=True,
                        )
                    )
                else:
                    out.append(
                        ui_events.UIToolOutputAvailableEvent(
                            tool_call_id=tcid,
                            output=result.result,
                            provider_executed=True,
                            provider_metadata=result.provider_metadata
                            or event.provider_metadata,
                            dynamic=True,
                        )
                    )

            case events_.FileEvent(
                media_type=media_type,
                data=data,
            ):
                out.append(
                    ui_events.UIFileEvent(
                        url=media.data_to_data_url(data, media_type),
                        media_type=media_type,
                        provider_metadata=event.provider_metadata,
                    )
                )

            case events_.SourceEvent(source=source) if self.send_sources:
                metadata = event.provider_metadata or source.provider_metadata
                if isinstance(source, messages_.SourceUrlPart):
                    out.append(
                        ui_events.UISourceUrlEvent(
                            source_id=source.id,
                            url=source.url,
                            title=source.title,
                            provider_metadata=metadata,
                        )
                    )
                else:
                    out.append(
                        ui_events.UISourceDocumentEvent(
                            source_id=source.id,
                            media_type=source.media_type,
                            title=source.title,
                            filename=source.filename,
                            provider_metadata=metadata,
                        )
                    )

        return out

    # -- phase: retry --------------------------------------------------------

    def on_retry(self) -> list[ui_events.UIMessageStreamEvent]:
        """Handle a ``Retry`` -- drop the current step on the client."""
        if not self.in_step:
            return []
        # The client discards every part since start-step, so forget
        # the ids we have seen: the retried attempt may reuse them.
        self.step_ended = False
        self.started_tool_inputs.clear()
        self.tool_names.clear()
        self.input_available_emitted.clear()
        self.emitted_tool_results.clear()
        self.emitted_approval_requests.clear()
        self.open_text_ids.clear()
        self.open_reasoning_ids.clear()
        self.partial_aggregators.clear()
        return [ui_events.UIResetStepEvent()]

    # -- phase: tool results ------------------------------------------------

    def on_tool_result(
        self, event: events_.ToolCallResult
    ) -> list[ui_events.UIMessageStreamEvent]:
        """Handle a ``ToolCallResult`` — emit tool input/output events."""
        msg = event.message
        out: list[ui_events.UIMessageStreamEvent] = []

        self._track_source_message(msg)
        out.extend(self._ensure_started(msg.turn_id))

        # Emit ToolInputAvailable for each tool call that triggered
        # these results (from the assistant message's ToolCallParts).
        for part in msg.parts:
            if isinstance(part, messages_.ToolCallPart):
                if part.tool_call_id in self.input_available_emitted:
                    continue
                self.input_available_emitted.add(part.tool_call_id)
                if part.tool_call_id not in self.started_tool_inputs:
                    self.started_tool_inputs.add(part.tool_call_id)
                    out.append(
                        ui_events.UIToolInputStartEvent(
                            tool_call_id=part.tool_call_id,
                            tool_name=part.tool_name,
                            provider_metadata=part.provider_metadata,
                        )
                    )
                out.append(
                    ui_events.UIToolInputAvailableEvent(
                        tool_call_id=part.tool_call_id,
                        tool_name=part.tool_name,
                        input=normalize_tool_input(part.tool_args),
                        provider_metadata=part.provider_metadata,
                    )
                )

        # Emit tool results.
        for part in event.results:
            if part.tool_call_id in self.emitted_tool_results:
                continue
            # Hook deferral placeholders are internal bookkeeping: the
            # corresponding pending HookPart drives the UI state.
            if part.is_hook_deferred:
                continue
            self.emitted_tool_results.add(part.tool_call_id)
            if part.is_error:
                out.append(
                    ui_events.UIToolOutputErrorEvent(
                        tool_call_id=part.tool_call_id,
                        error_text=_tool_error_text(part),
                        provider_metadata=part.provider_metadata,
                    )
                )
            else:
                result = part.result
                if isinstance(result, messages_.ContentOutput):
                    wire_output: Any = [
                        item.model_dump(mode="json") for item in result.value
                    ]
                else:
                    wire_output = _to_wire_output(
                        result, send_sources=self.send_sources
                    )
                if wire_output is None:
                    # Aggregator produced no anchor (e.g. sub-agent
                    # tool that yielded nothing).  Skip the final
                    # output emit; preliminaries already covered the
                    # streaming view if any.
                    continue
                out.append(
                    ui_events.UIToolOutputAvailableEvent(
                        tool_call_id=part.tool_call_id,
                        output=wire_output,
                        provider_metadata=part.provider_metadata,
                    )
                )

        return out

    def on_partial_tool_result(
        self, event: events_.PartialToolCallResult
    ) -> list[ui_events.UIMessageStreamEvent]:
        """Feed the value and emit a preliminary output.

        Each PartialToolCallResult carries one yielded value plus the
        aggregator factory the tool was declared with.  We instantiate
        the aggregator once per ``tool_call_id`` and use its snapshot
        as the ``output`` of a preliminary ``UIToolOutputAvailableEvent``.
        The AI SDK supersedes preliminary outputs with the final
        ``ToolCallResult`` when it arrives.
        """
        out: list[ui_events.UIMessageStreamEvent] = []

        tcid = event.tool_call_id
        factory = event.aggregator_factory
        if tcid is None or factory is None:
            return out

        out.extend(self._ensure_started())

        agg = self.partial_aggregators.get(tcid)
        if agg is None:
            agg = factory()
            self.partial_aggregators[tcid] = agg
        agg.feed(event.value)

        wire_output = _to_wire_output(
            agg.snapshot(), send_sources=self.send_sources
        )
        if wire_output is None:
            # Sub-agent bundle without an assistant anchor yet — wait
            # for more events before emitting.
            return out

        out.append(
            ui_events.UIToolOutputAvailableEvent(
                tool_call_id=tcid,
                output=wire_output,
                preliminary=True,
            )
        )
        return out

    # -- phase: hooks -------------------------------------------------------

    def on_hook(
        self, event: events_.HookEvent
    ) -> list[ui_events.UIMessageStreamEvent]:
        """Handle a ``HookEvent`` — emit approval events."""
        hook_part = event.hook
        out: list[ui_events.UIMessageStreamEvent] = []

        self._track_source_message(event.message)
        # Ensure the UI message is started.
        out.extend(self._ensure_started(event.message.turn_id))

        tc_id = approvals.tool_call_id_for(hook_part)
        if tc_id is None:
            return out

        is_automatic = hook_part.metadata.get("isAutomatic")
        is_automatic = is_automatic if isinstance(is_automatic, bool) else None
        match hook_part.status:
            case "pending":
                if tc_id in self.emitted_approval_requests:
                    return out
                self.emitted_approval_requests.add(tc_id)
                out.append(
                    ui_events.UIToolApprovalRequestEvent(
                        approval_id=hook_part.hook_id,
                        tool_call_id=tc_id,
                        is_automatic=is_automatic,
                    )
                )
            case "resolved":
                resolution: dict[str, Any] = hook_part.resolution or {}
                provider_executed = hook_part.metadata.get("providerExecuted")
                provider_executed = (
                    provider_executed
                    if isinstance(provider_executed, bool)
                    else None
                )
                provider_metadata = hook_part.metadata.get(
                    "callProviderMetadata"
                )
                provider_metadata = (
                    provider_metadata
                    if isinstance(provider_metadata, dict)
                    else None
                )
                out.append(
                    ui_events.UIToolApprovalResponseEvent(
                        approval_id=hook_part.hook_id,
                        approved=bool(resolution.get("granted")),
                        reason=resolution.get("reason"),
                        provider_executed=provider_executed,
                        provider_metadata=provider_metadata,
                    )
                )
                if not resolution.get("granted"):
                    out.append(
                        ui_events.UIToolOutputDeniedEvent(tool_call_id=tc_id)
                    )
            case "cancelled":
                out.append(
                    ui_events.UIToolOutputErrorEvent(
                        tool_call_id=tc_id,
                        error_text="Hook cancelled",
                    )
                )

        return out

    # -- phase: stream finish ------------------------------------------------

    def finish(self) -> list[ui_events.UIMessageStreamEvent]:
        events = self._close_open_blocks()
        if self.in_step:
            events.append(ui_events.UIFinishStepEvent())
            self.in_step = False
        if self.emitted_start:
            events.append(
                ui_events.UIFinishEvent(
                    finish_reason=_finish_reason_to_ui(self.finish_reason),
                    message_metadata=self._latest_assistant_metadata(),
                )
            )
        return events


def _to_camel_case(snake_str: str) -> str:
    components = snake_str.split("_")
    return components[0] + "".join(x.title() for x in components[1:])


def _json_default(obj: Any) -> Any:
    if isinstance(obj, pydantic.BaseModel):
        return obj.model_dump(mode="json", by_alias=True)
    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )


def serialize_event(event: ui_events.UIMessageStreamEvent) -> str:
    """Serialize a stream event to JSON with camelCase keys."""
    d = dataclasses.asdict(event)
    if isinstance(event, ui_events.UIDataEvent):
        d["type"] = event.type
        del d["data_type"]
    camel_dict = {_to_camel_case(k): v for k, v in d.items() if v is not None}
    return json.dumps(camel_dict, default=_json_default)


def format_sse(event: ui_events.UIMessageStreamEvent) -> str:
    """Format a stream event as an SSE data line."""
    return f"data: {serialize_event(event)}\n\n"


def format_done_sse() -> str:
    """Format the AI SDK UI stream termination marker."""
    return "data: [DONE]\n\n"


async def to_stream(
    events: AsyncIterable[events_.AgentEvent],
    *,
    send_sources: bool = False,
) -> AsyncGenerator[ui_events.UIMessageStreamEvent]:
    """Walk internal events once, emitting AI SDK UI stream events.

    Sources can name internal documents, so the client gets them only if
    ``send_sources`` is true.
    """
    state = _StreamState(send_sources=send_sources)
    # The client drops a discarded step's tool parts on reset-step, so
    # any later output for those tool calls would make it error out.
    retry_filter = events_._RetryFilter()

    async for event in events:
        if not retry_filter.feed(event):
            continue
        match event:
            case events_.ToolCallResult():
                for ui_event in state.on_tool_result(event):
                    yield ui_event
            case events_.PartialToolCallResult():
                for ui_event in state.on_partial_tool_result(event):
                    yield ui_event
            case events_.HookEvent():
                for ui_event in state.on_hook(event):
                    yield ui_event
            case events_.RunBlocked():
                # No AI SDK UI equivalent; hook parts already carry the
                # deferred-approval state the UI renders.
                pass
            case events_.Retry():
                for ui_event in state.on_retry():
                    yield ui_event
            case _:
                for ui_event in state.on_event(event):
                    yield ui_event

    for ui_event in state.finish():
        yield ui_event


async def to_sse(
    events: AsyncIterable[events_.AgentEvent],
    *,
    send_sources: bool = False,
) -> AsyncGenerator[str]:
    """Convert an internal event stream into SSE strings.

    If ``events`` raises, the client gets an ``error`` event with a fixed
    text and the ``[DONE]`` marker, then the exception continues to the
    caller. Cancellation and generator close add no event.

    ``send_sources`` is the same as for :func:`to_stream`.
    """
    try:
        async for event in to_stream(events, send_sources=send_sources):
            yield format_sse(event)
    except Exception:
        # A fixed text, so that no server detail reaches the client.
        yield format_sse(
            ui_events.UIErrorEvent(error_text="An error occurred.")
        )
        yield format_done_sse()
        raise
    yield format_done_sse()
