"""Telemetry API: spans, sinks, and adapters.

:class:`Span` is a record of work. It carries ids, timestamps, parent id, and
work-specific data::

    async with ai.telemetry.span("retrieval") as sp:
        sp.set_attrs(query=q)
        docs = await search(q)
        sp.set_attrs(count=len(docs))

Nesting is automatic: the current span is tracked using a context var.

In cases where the high-level API doesn't work (e.g. durable execution),
selectively using low-level API may be a better fit.

1. make a span using `create_span`
2. set `.started_at`, `ended_at`, and necessary data fields
3. push updates to the sink one or more times

:meth:`Span.push` delivers a snapshot of the span to the current *sink*.
The default sink is the adapter registry, meaning on push all registered
adapters will get the updated version of the span::

    sp = create_span("turn")                 # identity only, reports nothing
    sp.set_attrs(session=sid)
    sp.stamp_start()                         # writes started_at
    await sp.push()                          # visible to sinks/adapters
    ...                                      # possibly elsewhere, later:
    await sp.stamp_end().push()              # complete

Because ``Span`` is a pydantic model it crosses process boundaries like
any other data (``model_dump`` / ``model_validate``); you can restore it
and set it as current using :func:`use_span` or pass to a child span explicity.

An adapter processes spans and decides what to do with them::

    class MyAdapter:
        async def on_span_start(self, span): ...
        async def on_span_end(self, span): ...
        async def on_span_event(self, span, event): ...

    ai.telemetry.register(MyAdapter())

Adapters dispatch on the type of ``span.data``.  An adapter that crashes
is logged and skipped, it never kills the run.

:func:`adapter` builds an adapter from an async generator function or
class, using the pytest fixture-style trick.

A :class:`Sink` is what sits *before* the adapters and routes span snapshots.
It exists, again, because of the durable execution case: the user can control
whether spans in the current context get sent to telemetry adapters, collected
into a list to be pushed later, or discarded.

:func:`use_sink` sets the current sink.

If telemetry is off, i.e. no adapters registered and no sink used, the module
doesn't use random or read the clock.

A :class:`SpanEvent` is a named, timestamped milestone inside a span's
lifetime (``first_token``, ``hook_resolved``, ...): append it to
``span.events`` and push.

Span timestamps come from the ambient clock (:func:`now_ns`);
:func:`use_time` overrides it per-context, e.g. with a deterministic
clock inside a durable workflow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import anyspan
import pydantic
from anyspan import (
    FIRST_TOKEN,
    HOOK_CANCELLED,
    HOOK_DEFERRED,
    HOOK_RESOLVED,
    RESPONSE_COMPLETE,
    AdapterCallable,
    AdapterMixin,
    AdapterProtocol,
    CustomSpanData,
    DictSink,
    Sink,
    Span,
    SpanData,
    SpanError,
    SpanEvent,
    adapter,
    create_span,
    current_span,
    is_enabled,
    now_ns,
    push_all,
    register,
    span,
    unregister,
    use_sink,
    use_span,
    use_time,
)

# ``typing.TypeVar`` lacks the ``default=`` kwarg on Python <3.13.
# Use the typing_extensions backport so this works on 3.12 too.
from typing_extensions import TypeVar

from ..types import messages as messages_  # noqa: TC001
from ..types import usage as usage_  # noqa: TC001

if TYPE_CHECKING:
    from ..models.core import params as params_

    # 1. RunSpanData and friends are pydantic models. RunSpanData.params is
    #    typed as InferenceRequestParams.
    # 2. InferenceRequestParams.sampling (and other fields) have
    #    a ModelProviderDefault annotation.
    # 3. ModelProviderDefault is a plain setinel class that causes pydantic to
    #    freak out when building a schema.

    # also, importing without a guard would cause a circular import
    # in models/core/api.py
    _InferenceParams = params_.InferenceRequestParams
else:
    _InferenceParams = Any


class RunSpanData(pydantic.BaseModel):
    """One ``Agent.run``: the whole loop.

    ``blocked``/``final_message``/``usage`` are set at span end:
    ``blocked`` is True when the run ended suspended on an unresolved
    hook (see ``AgentStream.blocked``), ``final_message`` is the last
    assistant message produced, if any, ``usage`` is the sum of usage
    across the messages the run produced.
    """

    kind: Literal["run"] = "run"
    agent: str
    model: str
    messages: list[messages_.Message]
    provider: str | None = None
    tool_names: list[str] | None = None
    output_type: str | None = None
    params: _InferenceParams | None = None
    blocked: bool = False
    final_message: messages_.Message | None = None
    usage: usage_.Usage | None = None


class LoopTurnSpanData(pydantic.BaseModel):
    """One turn of the default agent loop.

    Carries no fields — it exists so adapters can group a turn's model
    and tool spans.  Turn order is given by ``started_at``/``parent_id``.
    """

    kind: Literal["loop_turn"] = "loop_turn"


class AiStreamSpanData(pydantic.BaseModel):
    """One streaming LLM call."""

    kind: Literal["ai_stream"] = "ai_stream"
    model: str
    messages: list[messages_.Message]
    params: _InferenceParams | None = None
    provider: str | None = None
    tool_names: list[str] | None = None
    output_type: str | None = None
    message: messages_.Message | None = None
    usage: usage_.Usage | None = None
    finish_reason: str | None = None
    response_id: str | None = None
    response_model: str | None = None


class AiGenerateSpanData(pydantic.BaseModel):
    """One buffered (non-streaming) LLM call.

    ``message``/``usage`` and the response identity fields are set at
    span end.
    """

    kind: Literal["ai_generate"] = "ai_generate"
    model: str
    messages: list[messages_.Message]
    params: _InferenceParams | None = None
    provider: str | None = None
    tool_names: list[str] | None = None
    output_type: str | None = None
    message: messages_.Message | None = None
    usage: usage_.Usage | None = None
    finish_reason: str | None = None
    response_id: str | None = None
    response_model: str | None = None


class DecideSpanData(pydantic.BaseModel):
    """One typed decision operation."""

    kind: Literal["decide"] = "decide"
    model: str
    provider: str | None = None
    question_count: int
    usage: usage_.Usage | None = None
    answer_count: int | None = None
    warnings: list[dict[str, Any]] | None = None


class EmbedSpanData(pydantic.BaseModel):
    """One embedding operation."""

    kind: Literal["embed"] = "embed"
    model: str
    provider: str | None = None
    input_count: int
    usage: usage_.Usage | None = None
    output_count: int | None = None
    dimensions: int | None = None
    warnings: list[dict[str, Any]] | None = None


class GenerateAudioSpanData(pydantic.BaseModel):
    """One audio generation operation."""

    kind: Literal["generate_audio"] = "generate_audio"
    model: str
    provider: str | None = None
    usage: usage_.Usage | None = None
    output_count: int | None = None
    warnings: list[dict[str, Any]] | None = None


class GenerateImageSpanData(pydantic.BaseModel):
    """One image generation operation."""

    kind: Literal["generate_image"] = "generate_image"
    model: str
    provider: str | None = None
    usage: usage_.Usage | None = None
    output_count: int | None = None
    warnings: list[dict[str, Any]] | None = None


class GenerateVideoSpanData(pydantic.BaseModel):
    """One video generation operation."""

    kind: Literal["generate_video"] = "generate_video"
    model: str
    provider: str | None = None
    usage: usage_.Usage | None = None
    output_count: int | None = None
    warnings: list[dict[str, Any]] | None = None


class RerankSpanData(pydantic.BaseModel):
    """One reranking operation."""

    kind: Literal["rerank"] = "rerank"
    model: str
    provider: str | None = None
    input_count: int
    top_n: int | None = None
    usage: usage_.Usage | None = None
    output_count: int | None = None
    warnings: list[dict[str, Any]] | None = None


class TranscribeSpanData(pydantic.BaseModel):
    """One transcription operation."""

    kind: Literal["transcribe"] = "transcribe"
    model: str
    provider: str | None = None
    usage: usage_.Usage | None = None
    duration_seconds: float | None = None
    warnings: list[dict[str, Any]] | None = None


class ToolExecutionSpanData(pydantic.BaseModel):
    """One tool execution, from dispatch to result.

    ``model_input`` is the value the LLM sees on its next turn, set
    only when it differs from ``result`` (aggregator-backed tools).
    ``tool_description`` is the tool's model-facing description,
    stamped at dispatch.
    """

    kind: Literal["tool_execution"] = "tool_execution"
    tool_name: str
    tool_call_id: str
    tool_description: str | None = None
    args: dict[str, Any] | None = None
    result: Any = None
    model_input: Any = None
    is_error: bool = False


class HookSpanData(pydantic.BaseModel):
    """One hook suspension, from deferred until resolved or cancelled.

    ``tool_call_id`` links the hook to the tool call it suspends, if
    any (e.g. approval gating).  ``resolution`` carries the resolution
    data when the hook resolves.
    """

    kind: Literal["hook"] = "hook"
    label: str
    hook_type: str
    metadata: dict[str, Any]
    tool_call_id: str | None = None
    status: Literal["pending", "resolved", "cancelled"] = "pending"
    resolution: dict[str, Any] | None = None


DataT_co = TypeVar("DataT_co", bound=SpanData, default=SpanData, covariant=True)
DataT = TypeVar("DataT", bound=SpanData)


anyspan.register_span_data(
    RunSpanData,
    LoopTurnSpanData,
    AiStreamSpanData,
    AiGenerateSpanData,
    DecideSpanData,
    EmbedSpanData,
    GenerateAudioSpanData,
    GenerateImageSpanData,
    GenerateVideoSpanData,
    RerankSpanData,
    TranscribeSpanData,
    ToolExecutionSpanData,
    HookSpanData,
)

__all__ = [
    "FIRST_TOKEN",
    "HOOK_CANCELLED",
    "HOOK_DEFERRED",
    "HOOK_RESOLVED",
    "RESPONSE_COMPLETE",
    "AdapterCallable",
    "AdapterMixin",
    "AdapterProtocol",
    "AiGenerateSpanData",
    "AiStreamSpanData",
    "CustomSpanData",
    "DataT",
    "DataT_co",
    "DecideSpanData",
    "DictSink",
    "EmbedSpanData",
    "GenerateAudioSpanData",
    "GenerateImageSpanData",
    "GenerateVideoSpanData",
    "HookSpanData",
    "LoopTurnSpanData",
    "RerankSpanData",
    "RunSpanData",
    "Sink",
    "Span",
    "SpanData",
    "SpanError",
    "SpanEvent",
    "ToolExecutionSpanData",
    "TranscribeSpanData",
    "adapter",
    "create_span",
    "current_span",
    "is_enabled",
    "now_ns",
    "push_all",
    "register",
    "span",
    "unregister",
    "use_sink",
    "use_span",
    "use_time",
]
