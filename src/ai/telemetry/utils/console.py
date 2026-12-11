"""Console adapter: prints spans to a terminal as they happen.

Register it like any adapter::

    from ai.telemetry.utils import console
    ai.telemetry.register(console.ConsoleAdapter())

Prints one ``▸`` line when a span starts (so long runs are visible
live) and, when a trace's root span ends, the whole tree with
durations.
"""

from __future__ import annotations

from anyspan.utils import console

from ... import telemetry


def _short(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


class ConsoleAdapter(console.ConsoleAdapter):
    """Print spans to ``out`` (default: stdout)."""

    def label(self, span: telemetry.Span) -> str:
        """Return the AI SDK label or the anyspan label."""
        match span.data:
            case telemetry.AiStreamSpanData() as d:
                tokens = (
                    f"  in:{d.usage.input_tokens} "
                    f"out:{d.usage.output_tokens} tok"
                    if d.usage is not None
                    else ""
                )
                return f"chat {d.model}{tokens}"
            case telemetry.AiGenerateSpanData() as d:
                tokens = (
                    f"  in:{d.usage.input_tokens} "
                    f"out:{d.usage.output_tokens} tok"
                    if d.usage is not None
                    else ""
                )
                return f"generate {d.model}{tokens}"
            case telemetry.DecideSpanData() as d:
                return f"decide {d.model}"
            case telemetry.EmbedSpanData() as d:
                tokens = (
                    f"  in:{d.usage.input_tokens} "
                    f"out:{d.usage.output_tokens} tok"
                    if d.usage is not None
                    else ""
                )
                return f"embed {d.model}{tokens}"
            case telemetry.GenerateAudioSpanData() as d:
                return f"generate_audio {d.model}"
            case telemetry.GenerateImageSpanData() as d:
                return f"generate_image {d.model}"
            case telemetry.GenerateVideoSpanData() as d:
                return f"generate_video {d.model}"
            case telemetry.RerankSpanData() as d:
                return f"rerank {d.model}"
            case telemetry.TranscribeSpanData() as d:
                return f"transcribe {d.model}"
            case telemetry.ToolExecutionSpanData() as d:
                args = ", ".join(
                    f"{k}={v!r}" for k, v in (d.args or {}).items()
                )
                return f"tool {d.tool_name}({_short(args)})"
            case telemetry.HookSpanData() as d:
                return f"hook {d.label} {d.hook_type} [{d.status}]"
            case telemetry.RunSpanData() as d:
                return f"run {d.agent} ({d.model})"
            case _:
                return super().label(span)
