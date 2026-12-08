"""OpenTelemetry adapter.

::

    import ai
    from ai.telemetry import otel

    ai.telemetry.register(otel.OtelAdapter())

The adapter uses the global tracer provider by default. To set up a
tracer provider and OTLP export, see the OpenTelemetry docs:
https://opentelemetry.io/docs/languages/python/exporters/#otlp

Follows the ``gen_ai`` semantic conventions.

There's a certain amount of jank in this adapter, because we want it to work in
the durable execution case, which conflicts with the OTel spec.

Messages are emitted in the semconv shape for maximum downstream compatibility.
Capturing message content is opt-in.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

from .. import errors, telemetry

try:
    import opentelemetry.context
    import opentelemetry.trace
    from anyspan import otel as anyspan_otel
except ImportError as exc:  # pragma: no cover
    raise errors.InstallationError(
        "could not import `opentelemetry`, which is required for the otel "
        'telemetry adapter, you can install it with `pip install "ai[otel]"` '
        'or `uv add "ai[otel]"`'
    ) from exc

if TYPE_CHECKING:
    from ..types import messages as messages_
    from ..types import usage as usage_


# standard flag for capturing message content
CAPTURE_CONTENT_ENV = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"


def _should_capture_content() -> bool:
    value = os.environ.get(CAPTURE_CONTENT_ENV, "")
    return value.strip().lower() in ("true", "span_only", "span_and_event")


def _semconv_name(sp: telemetry.Span) -> str:
    match sp.data:
        case (
            (telemetry.AiStreamSpanData() | telemetry.AiGenerateSpanData()) as d
        ):
            return f"chat {d.model}"
        case telemetry.DecideSpanData() as d:
            return f"decide {d.model}"
        case telemetry.EmbedSpanData() as d:
            return f"embeddings {d.model}"
        case (
            (
                telemetry.GenerateAudioSpanData()
                | telemetry.GenerateImageSpanData()
                | telemetry.GenerateVideoSpanData()
            ) as d
        ):
            return f"generate_content {d.model}"
        case telemetry.RerankSpanData() as d:
            return f"rerank {d.model}"
        case telemetry.TranscribeSpanData() as d:
            return f"transcribe {d.model}"
        case telemetry.ToolExecutionSpanData() as d:
            return f"execute_tool {d.tool_name}"
        case telemetry.RunSpanData() as d:
            return f"invoke_agent {d.agent}"
        case _:
            return sp.name


def _semconv_kind(sp: telemetry.Span) -> opentelemetry.trace.SpanKind:
    # Inference spans SHOULD be CLIENT per semconv; agent and tool
    # spans run in-process and stay INTERNAL.
    match sp.data:
        case (
            telemetry.AiStreamSpanData()
            | telemetry.AiGenerateSpanData()
            | telemetry.DecideSpanData()
            | telemetry.EmbedSpanData()
            | telemetry.GenerateAudioSpanData()
            | telemetry.GenerateImageSpanData()
            | telemetry.GenerateVideoSpanData()
            | telemetry.RerankSpanData()
            | telemetry.TranscribeSpanData()
        ):
            return opentelemetry.trace.SpanKind.CLIENT
        case _:
            return opentelemetry.trace.SpanKind.INTERNAL


def _maybe_json_loads(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _semconv_part(part: dict[str, Any]) -> dict[str, Any]:
    """Convert part to gen_ai semconv shape.

    https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/non-normative/models.py
    """
    match part["kind"]:
        case "text":
            return {"type": "text", "content": part["text"]}
        case "reasoning":
            return {"type": "reasoning", "content": part["text"]}
        case "tool_call":
            return {
                "type": "tool_call",
                "id": part["tool_call_id"],
                "name": part["tool_name"],
                "arguments": _maybe_json_loads(part["tool_args"]),
            }
        case "tool_result":
            return {
                "type": "tool_call_response",
                "id": part["tool_call_id"],
                "response": part["result"],
            }
        case "builtin_tool_call":
            return {
                "type": "server_tool_call",
                "id": part["tool_call_id"],
                "name": part["tool_name"],
                "server_tool_call": {
                    "type": part["tool_name"],
                    "arguments": _maybe_json_loads(part["tool_args"]),
                },
            }
        case "builtin_tool_return":
            return {
                "type": "server_tool_call_response",
                "id": part["tool_call_id"],
                "server_tool_call_response": {
                    "type": part["tool_name"],
                    "response": part["result"],
                },
            }
        case "file":
            media_type = part["media_type"]
            modality = media_type.split("/")[0]
            if modality not in ("image", "video", "audio"):
                modality = "document"
            # data is a str after the JSON dump: a URL or base-64
            # content.
            if part["data"].startswith(("http://", "https://")):
                return {
                    "type": "uri",
                    "modality": modality,
                    "mime_type": media_type,
                    "uri": part["data"],
                }
            return {
                "type": "blob",
                "modality": modality,
                "mime_type": media_type,
                "content": part["data"],
            }
        case kind:
            return {"type": kind}


def _semconv_parts(
    message: messages_.Message,
) -> tuple[str, list[dict[str, Any]]]:
    dumped = message.model_dump(mode="json", fallback=str)
    return dumped["role"], [_semconv_part(p) for p in dumped["parts"]]


def _semconv_content_attributes(
    messages: list[messages_.Message],
    output: messages_.Message | None,
    *,
    error: bool,
    finish_reason: str | None = None,
) -> dict[str, str]:
    """Extract and convert message content attributes."""
    system_parts: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for message in messages:
        role, parts = _semconv_parts(message)
        if role == "system":
            # these live in gen_ai.system_instructions
            system_parts += parts
        else:
            inputs.append({"role": role, "parts": parts})
    attrs = {"gen_ai.input.messages": json.dumps(inputs)}
    if system_parts:
        attrs["gen_ai.system_instructions"] = json.dumps(system_parts)
    if output is not None:
        role, parts = _semconv_parts(output)
        if finish_reason is not None:
            finish = finish_reason
        elif error:
            finish = "error"
        elif any(p["type"] == "tool_call" for p in parts):
            finish = "tool_call"
        else:
            finish = "stop"
        attrs["gen_ai.output.messages"] = json.dumps(
            [{"role": role, "parts": parts, "finish_reason": finish}]
        )
    return attrs


def _hack_get_field(obj: Any, name: str) -> Any:
    # this is caused by the params import hack in span.py
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


_SEMCONV_SAMPLER_FIELDS = (
    "temperature",
    "top_k",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "seed",
)


def _semconv_request_attributes(params: Any) -> dict[str, Any]:
    """Extract and convert request attributes from inference params."""
    attrs: dict[str, Any] = {}
    sampling = _hack_get_field(params, "sampling")
    if isinstance(sampling, dict):
        for sampler in sampling.values():
            for name in _SEMCONV_SAMPLER_FIELDS:
                value = _hack_get_field(sampler, name)
                if isinstance(value, int | float) and not isinstance(
                    value, bool
                ):
                    attrs[f"gen_ai.request.{name}"] = value
    max_tokens = _hack_get_field(
        _hack_get_field(params, "output"), "max_tokens"
    )
    if isinstance(max_tokens, int):
        attrs["gen_ai.request.max_tokens"] = max_tokens
    effort = _hack_get_field(_hack_get_field(params, "reasoning"), "effort")
    if isinstance(effort, str):
        attrs["gen_ai.request.reasoning.level"] = effort
    return attrs


def _semconv_usage_attributes(usage: usage_.Usage) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "gen_ai.usage.input_tokens": usage.input_tokens,
        "gen_ai.usage.output_tokens": usage.output_tokens,
    }
    if usage.reasoning_tokens is not None:
        attrs["gen_ai.usage.reasoning.output_tokens"] = usage.reasoning_tokens
    if usage.cache_read_tokens is not None:
        attrs["gen_ai.usage.cache_read.input_tokens"] = usage.cache_read_tokens
    if usage.cache_write_tokens is not None:
        attrs["gen_ai.usage.cache_creation.input_tokens"] = (
            usage.cache_write_tokens
        )
    return attrs


def _time_to_first_chunk(sp: telemetry.Span) -> float | None:
    if sp.started_at is None:
        return None
    for event in sp.events:
        if event.name == telemetry.FIRST_TOKEN:
            return (event.time_ns - sp.started_at) / 1e9
    return None


def _semconv_tool_definitions(names: list[str]) -> str:
    return json.dumps([{"type": "function", "name": n} for n in names])


def _attributes(sp: telemetry.Span, *, capture_content: bool) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    match sp.data:
        case (
            (telemetry.AiStreamSpanData() | telemetry.AiGenerateSpanData()) as d
        ):
            attrs["gen_ai.operation.name"] = "chat"
            if d.provider is not None:
                attrs["gen_ai.provider.name"] = d.provider
            attrs["gen_ai.request.model"] = d.model
            streamed = isinstance(d, telemetry.AiStreamSpanData)
            attrs["gen_ai.request.stream"] = streamed
            if d.output_type is not None:
                # Structured output was requested; the semconv value is
                # the output kind, not the Python type name.
                attrs["gen_ai.output.type"] = "json"
            attrs |= _semconv_request_attributes(d.params)
            if streamed:
                ttfc = _time_to_first_chunk(sp)
                if ttfc is not None:
                    attrs["gen_ai.response.time_to_first_chunk"] = ttfc
            if d.finish_reason is not None:
                attrs["gen_ai.response.finish_reasons"] = [d.finish_reason]
            if d.response_id is not None:
                attrs["gen_ai.response.id"] = d.response_id
            if d.response_model is not None:
                attrs["gen_ai.response.model"] = d.response_model
            if d.usage is not None:
                attrs |= _semconv_usage_attributes(d.usage)
            if capture_content:
                if d.tool_names:
                    attrs["gen_ai.tool.definitions"] = (
                        _semconv_tool_definitions(d.tool_names)
                    )
                attrs |= _semconv_content_attributes(
                    d.messages,
                    d.message,
                    error=sp.error is not None,
                    finish_reason=d.finish_reason,
                )
        case telemetry.DecideSpanData() as d:
            attrs["gen_ai.operation.name"] = "decide"
            if d.provider is not None:
                attrs["gen_ai.provider.name"] = d.provider
            attrs["gen_ai.request.model"] = d.model
            if d.usage is not None:
                attrs |= _semconv_usage_attributes(d.usage)
        case telemetry.EmbedSpanData() as d:
            attrs["gen_ai.operation.name"] = "embeddings"
            if d.provider is not None:
                attrs["gen_ai.provider.name"] = d.provider
            attrs["gen_ai.request.model"] = d.model
            if d.dimensions is not None:
                attrs["gen_ai.embeddings.dimension.count"] = d.dimensions
            if d.usage is not None:
                attrs |= _semconv_usage_attributes(d.usage)
        case (
            (
                telemetry.GenerateAudioSpanData()
                | telemetry.GenerateImageSpanData()
                | telemetry.GenerateVideoSpanData()
            ) as d
        ):
            attrs["gen_ai.operation.name"] = "generate_content"
            if d.provider is not None:
                attrs["gen_ai.provider.name"] = d.provider
            attrs["gen_ai.request.model"] = d.model
            if d.usage is not None:
                attrs |= _semconv_usage_attributes(d.usage)
        case telemetry.RerankSpanData() as d:
            attrs["gen_ai.operation.name"] = "rerank"
            if d.provider is not None:
                attrs["gen_ai.provider.name"] = d.provider
            attrs["gen_ai.request.model"] = d.model
            if d.usage is not None:
                attrs |= _semconv_usage_attributes(d.usage)
        case telemetry.TranscribeSpanData() as d:
            attrs["gen_ai.operation.name"] = "transcribe"
            if d.provider is not None:
                attrs["gen_ai.provider.name"] = d.provider
            attrs["gen_ai.request.model"] = d.model
            if d.usage is not None:
                attrs |= _semconv_usage_attributes(d.usage)
        case telemetry.ToolExecutionSpanData() as d:
            attrs["gen_ai.operation.name"] = "execute_tool"
            attrs["gen_ai.tool.name"] = d.tool_name
            attrs["gen_ai.tool.type"] = "function"
            attrs["gen_ai.tool.call.id"] = d.tool_call_id
            if d.tool_description is not None:
                attrs["gen_ai.tool.description"] = d.tool_description
            if d.is_error:
                # The exception type is not captured when the error is
                # only a model-facing result (see NEW_DATA_CAPTURE.md);
                # ``_OTHER`` is semconv's fallback class.  Overwritten
                # with the real type when the span carries an error.
                attrs["error.type"] = "_OTHER"
            if capture_content:
                if d.args is not None:
                    attrs["gen_ai.tool.call.arguments"] = json.dumps(
                        d.args, default=str
                    )
                if d.result is not None:
                    attrs["gen_ai.tool.call.result"] = json.dumps(
                        d.result, default=str
                    )
        case telemetry.RunSpanData() as d:
            attrs["gen_ai.operation.name"] = "invoke_agent"
            attrs["gen_ai.agent.name"] = d.agent
            if d.provider is not None:
                attrs["gen_ai.provider.name"] = d.provider
            attrs["gen_ai.request.model"] = d.model
            if d.output_type is not None:
                # Structured output was requested; the semconv value is
                # the output kind, not the Python type name.
                attrs["gen_ai.output.type"] = "json"
            attrs |= _semconv_request_attributes(d.params)
            if d.usage is not None:
                attrs |= _semconv_usage_attributes(d.usage)
            if capture_content:
                if d.tool_names:
                    attrs["gen_ai.tool.definitions"] = (
                        _semconv_tool_definitions(d.tool_names)
                    )
                attrs |= _semconv_content_attributes(
                    d.messages, d.final_message, error=sp.error is not None
                )
        case telemetry.HookSpanData() as d:
            attrs["ai.hook.label"] = d.label
            attrs["ai.hook.type"] = d.hook_type
            attrs["ai.hook.status"] = d.status
    return attrs


class OtelAdapter(anyspan_otel.OtelAdapter):
    """Maps framework spans onto otel spans."""

    tracer_name = "ai"

    def __init__(
        self,
        *,
        tracer_provider: opentelemetry.trace.TracerProvider | None = None,
        capture_content: bool | None = None,
    ) -> None:
        super().__init__(tracer_provider=tracer_provider)
        self._is_capturing_content = (
            _should_capture_content()
            if capture_content is None
            else capture_content
        )

    def span_name(self, span: telemetry.Span, /) -> str:
        """Return the exported otel span name.  Override to customize."""
        return _semconv_name(span)

    def span_attrs(self, span: telemetry.Span, /) -> dict[str, Any]:
        """Return the attributes set at span end.  Override to enrich.

        ::

            class MyAdapter(otel.OtelAdapter):
                def span_attrs(self, span):
                    return super().span_attrs(span) | {"k": "v"}
        """
        return super().span_attrs(span) | _attributes(
            span, capture_content=self._is_capturing_content
        )

    def span_kind(
        self, span: telemetry.Span, /
    ) -> opentelemetry.trace.SpanKind:
        """Return the exported span kind."""
        return _semconv_kind(span)

    # Temporary until anyspan includes the explicit live-parent fix from #378.
    def _parent_context(
        self, span: telemetry.Span
    ) -> opentelemetry.context.Context | None:
        # sometimes we need to set a parent span that isn't currently live.
        if span.parent_id is None:
            # no parent was specified
            return None
        if parent := self._live.get(span.parent_id):
            current = telemetry.current_span()
            if current is not None and current.id == span.parent_id:
                # parent is live and current, proceed as normal
                # keep ambient otel context, including raw spans under parent
                return None
            # the parent is live but not current
            return opentelemetry.trace.set_span_in_context(parent)

        return super()._parent_context(span)
