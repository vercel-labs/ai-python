import base64
import contextlib
import contextvars
import functools
import random
import weakref
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Annotated, Any, Literal, Protocol, Self, cast, overload

import pydantic

from . import media
from . import usage as usage_

type RandomSource = random.Random | Callable[[], random.Random]
"""A ``Random``, or a zero-arg factory that produces one."""


@functools.cache
def _default_random() -> random.Random:
    # Built lazily, not at import time: Vercel's workflow library is
    # unhappy with a Random constructed while the module is imported.
    #
    # We use a fresh construction and not just random.getrandbits() because
    # we don't want to rely on a fixed seed having been set.
    return random.Random()


_id_random: contextvars.ContextVar[random.Random | None] = (
    contextvars.ContextVar("id_random", default=None)
)


def generate_id(prefix: str | None = None) -> str:
    """Generate a short id for messages and parts.

    Every message/part id flows through here, drawn from a ``Random``: a
    lazily-created module-global one by default, or whatever was installed
    for the current context with :func:`use_random` -- e.g. a
    deterministic, replay-safe generator inside a durable workflow.
    """
    rng = _id_random.get() or _default_random()
    raw = f"{rng.getrandbits(48):012x}"
    return f"{prefix}_{raw}" if prefix else raw


def _resolve_random(source: RandomSource) -> random.Random:
    return source if isinstance(source, random.Random) else source()


@contextlib.asynccontextmanager
async def use_random(source: RandomSource) -> AsyncIterator[None]:
    """Draw message/part ids from ``source`` within this context.

    ``source`` is a ``Random`` or a zero-arg factory returning one. A
    factory is resolved on entry, so a generator only valid inside a
    workflow (e.g. ``workflow.random``) can be passed and built lazily
    there. The override is scoped to the calling task and tasks spawned
    from it, and restored on exit::

        async with ai.messages.use_random(rng):
            ...  # ids built here are drawn from rng

    This can also be used as a decorator on async functions::

        @ai.messages.use_random(workflow.random)
        async def run(...):
            ...
    """
    token = _id_random.set(_resolve_random(source))
    try:
        yield
    finally:
        _id_random.reset(token)


class TextPart(pydantic.BaseModel):
    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    text: str
    provider_metadata: dict[str, Any] | None = None

    kind: Literal["text"] = "text"


class FilePart(pydantic.BaseModel):
    """File, image, or audio content part.

    Covers images (``image/*``), documents (``application/pdf``, ``text/*``),
    and audio (``audio/*``).  The ``media_type`` field tells provider
    converters how to format this part for each API.

    ``data`` accepts:

    * **str** -- a URL (``http(s)://...`` or ``data:...``) *or* raw
      base-64 text.
    * **bytes** -- raw binary data (will be base-64 encoded when serialized
      to JSON for providers that need it).

    ``provider_metadata`` holds provider-specific data in both directions;
    an adapter writes its key on a part that it returns and reads its key
    from a part in a request.
    """

    model_config = pydantic.ConfigDict(frozen=True)

    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    data: str | bytes
    media_type: str  # IANA media type, e.g. "image/png", "audio/wav"
    filename: str | None = None
    kind: Literal["file"] = "file"
    provider_metadata: dict[str, Any] | None = None

    @pydantic.field_serializer("data", when_used="json")
    @classmethod
    def _serialize_data(cls, v: str | bytes, _info: Any) -> str:
        """Encode ``bytes`` as standard base-64 for JSON serialization.

        Pydantic's built-in ``ser_json_bytes`` uses URL-safe base-64
        (``-`` and ``_``) which LLM provider APIs reject.  This
        serializer uses standard base-64 (``+`` and ``/``) instead.
        ``str`` values (URLs, existing base-64) pass through unchanged.
        """
        if isinstance(v, bytes):
            return base64.b64encode(v).decode("ascii")
        return v

    @classmethod
    def from_url(cls, url: str, *, media_type: str | None = None) -> Self:
        """Create from a URL, inferring ``media_type`` from the URL if omitted.

        Inference handles ``data:`` URLs (the media type is embedded in the
        prefix) and ``http(s)://`` URLs (via :func:`mimetypes.guess_type`).
        Raises :class:`ValueError` if inference fails and no explicit
        ``media_type`` is provided.
        """
        if media_type is None:
            media_type = media.infer_media_type(url)
        return cls(data=url, media_type=media_type)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        media_type: str | None = None,
        filename: str | None = None,
    ) -> Self:
        """Create from raw bytes, detecting ``media_type`` via magic bytes.

        Attempts image detection first, then audio, then video.  Raises
        :class:`ValueError` if no ``media_type`` is provided and
        detection fails.
        """
        if media_type is None:
            media_type = (
                media.detect_image_media_type(data)
                or media.detect_audio_media_type(data)
                or media.detect_video_media_type(data)
            )
        if media_type is None:
            raise ValueError(
                "Cannot detect media_type from bytes. "
                "Provide media_type explicitly."
            )
        return cls(data=data, media_type=media_type, filename=filename)


# ---------------------------------------------------------------------------
# Multipart tool result -- a tool may return a mix of text and file/image
# parts so the model sees actual media.  Stored on ``ToolResultPart.result``
# with ``result_kind="special"``; providers expand it into their multimodal
# wire format.
# ---------------------------------------------------------------------------


ContentPart = Annotated[
    TextPart | FilePart,
    pydantic.Field(discriminator="kind"),
]


class ContentOutput(pydantic.BaseModel):
    """Multipart tool result -- mix of text and file/image parts."""

    type: Literal["content"] = "content"
    value: list[ContentPart]

    model_config = pydantic.ConfigDict(frozen=True)


class MessageBundle(pydantic.BaseModel):
    type: Literal["messages"] = "messages"
    messages: tuple["Message", ...]


SpecialToolResult = ContentOutput | MessageBundle

_SPECIAL_TOOL_RESULT_ADAPTER: pydantic.TypeAdapter[SpecialToolResult] = (
    pydantic.TypeAdapter(
        Annotated[
            SpecialToolResult,
            pydantic.Field(discriminator="type"),
        ]
    )
)


class _ModelInputUnset:
    def __reduce__(self) -> str:
        return "MODEL_INPUT_UNSET"


MODEL_INPUT_UNSET: Any = _ModelInputUnset()


def _exclude_if_model_input_unset(v: Any) -> bool:
    return isinstance(v, _ModelInputUnset)


def _exclude_if_none(v: Any) -> bool:
    # pydantic-core's SchemaSerializer doesn't GC-traverse ``exclude_if``
    # callables, so a closure stored there directly forms an uncollectable
    # cycle back through this module; wrap it in weakref.proxy at the call
    # site to keep the serializer's reference weak.
    return v is None


def _exclude_if_falsy(v: Any) -> bool:
    return not v


def _exclude_if_not_special(v: object) -> bool:
    return v != "special"


# Coarse tag for the shape of ``ToolResultPart.result``.
# ``"special"`` means a :class:`SpecialToolResult`; ``"error"`` flags
# an error result; ``"json"`` (the default) is any plain value.
# Providers decide text-vs-json at the wire boundary (a ``str`` is
# sent raw, everything else is JSON-encoded).
ResultKind = Literal["error", "json", "special"]
ModelInputKind = Literal["json", "special"]


class ToolResultValidatorTool(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def return_type(self) -> Any: ...


def tool_context(
    tools: Sequence[ToolResultValidatorTool],
) -> dict[str, dict[str, ToolResultValidatorTool]]:
    return {"ai.tools": {tool.name: tool for tool in tools}}


class ToolResultPart(pydantic.BaseModel):
    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    tool_call_id: str
    tool_name: str
    is_hook_deferred: bool = False
    provider_metadata: dict[str, Any] | None = None

    # The "real" result of the tool call.  Stays ``Any``: a plain value
    # (str, dict, BaseModel, ...), a :class:`ContentOutput` for multipart
    # results, or an aggregator snapshot.  ``result_kind`` tags its shape.
    result: Any = None
    result_kind: ResultKind = "json"

    # Value the LLM sees on its next turn.  For most tools this is
    # identical to ``result``; for aggregator-backed tools (sub-agents,
    # streaming-text) it's derived from the aggregator's
    # ``get_model_input``.  ``model_input_kind`` tags its shape
    # independently from ``result_kind``.  It's populated
    # by tool execution and and regenerated by ``Agent.run`` (which
    # has the tool registry) if it wasn't preserved through
    # serialization.
    #
    # NOTE: This might get removed from the serialized interface
    # again, though.
    model_input: Any = pydantic.Field(
        default_factory=lambda: MODEL_INPUT_UNSET,
        exclude_if=cast(
            "Callable[[Any], bool]",
            weakref.proxy(_exclude_if_model_input_unset),
        ),
        repr=False,
    )
    model_input_kind: ModelInputKind = pydantic.Field(
        default="json",
        exclude_if=cast(
            "Callable[[Any], bool]",
            weakref.proxy(_exclude_if_not_special),
        ),
    )

    kind: Literal["tool_result"] = "tool_result"
    model_config = pydantic.ConfigDict(frozen=True)

    @pydantic.model_validator(mode="before")
    @classmethod
    def _restore_special_results(
        cls, data: Any, info: pydantic.ValidationInfo
    ) -> Any:
        """Rebuild typed special values after a JSON round-trip.

        ``result`` and ``model_input`` are ``Any``, so pydantic restores a
        serialized ``ContentOutput`` / ``MessageBundle`` as a plain dict.
        Their independent kind tags identify values that need coercion.
        """
        if not isinstance(data, dict):
            return data

        data = {**data}
        model_input = data.get("model_input", MODEL_INPUT_UNSET)
        if "model_input_kind" not in data and isinstance(
            model_input, SpecialToolResult
        ):
            data["model_input_kind"] = "special"
        if data.get("result_kind") == "special" and isinstance(
            data.get("result"), dict
        ):
            data["result"] = _SPECIAL_TOOL_RESULT_ADAPTER.validate_python(
                data["result"], context=info.context
            )
        if data.get("model_input_kind") == "special" and isinstance(
            data.get("model_input"), dict
        ):
            data["model_input"] = _SPECIAL_TOOL_RESULT_ADAPTER.validate_python(
                data["model_input"], context=info.context
            )
        return data

    @pydantic.model_validator(mode="after")
    def _validate_tool_result(self, info: pydantic.ValidationInfo) -> Self:
        if self.is_error or self.result_kind == "special":
            return self

        if info.context is None:
            return self

        context = cast(
            "dict[str, dict[str, ToolResultValidatorTool]]", info.context
        )
        tools_by_name = context.get("ai.tools", {})
        tool = tools_by_name.get(self.tool_name)
        if tool is None or tool.return_type is None:
            return self

        result = pydantic.TypeAdapter(tool.return_type).validate_python(
            self.result, context=info.context
        )
        if result is not self.result:
            object.__setattr__(self, "result", result)
        return self

    @staticmethod
    def kind_for(result: Any) -> ResultKind:
        """Derive ``result_kind`` for a non-error result value.

        A :data:`SpecialToolResult` is ``"special"``; anything else is
        ``"json"``.  Error results are tagged ``"error"`` by the
        caller, independent of the value.
        """
        return "special" if isinstance(result, SpecialToolResult) else "json"

    @property
    def is_error(self) -> bool:
        """Whether this result represents an error to the model."""
        return self.result_kind == "error"

    def get_model_input(self) -> Any:
        """Return the value the LLM should see, falling back to ``result``."""
        if isinstance(self.model_input, _ModelInputUnset):
            return self.result
        return self.model_input

    def set_model_input(self, value: Any) -> None:
        """Set the model-facing value (overrides the ``result`` fallback)."""
        object.__setattr__(self, "model_input", value)
        object.__setattr__(self, "model_input_kind", self.kind_for(value))

    @property
    def has_model_input(self) -> bool:
        """Whether ``set_model_input`` has been called on this part."""
        return not isinstance(self.model_input, _ModelInputUnset)


class ToolCallPart(pydantic.BaseModel):
    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    tool_call_id: str
    tool_name: str
    tool_args: str
    provider_metadata: dict[str, Any] | None = None

    # Runtime cache used by replay-from-deferred-hook flows: when a prior
    # run completed this tool call but a sibling tool call was suspended
    # on a hook, we fold the completed result onto the ``ToolCallPart``
    # so re-execution short-circuits to the cached value instead of
    # running the tool body again.
    cached_result: ToolResultPart | None = pydantic.Field(
        default=None,
        exclude_if=cast(
            "Callable[[Any], bool]", weakref.proxy(_exclude_if_none)
        ),
        repr=False,
    )

    kind: Literal["tool_call"] = "tool_call"


DUMMY_TOOL_CALL = ToolCallPart(
    id="<invalid>", tool_call_id="", tool_name="", tool_args=""
)


class BuiltinToolCallPart(pydantic.BaseModel):
    """A tool call the provider executed itself (e.g. web_search).

    Distinct from :class:`ToolCallPart` — these are not callable by the
    host. Adapters emit them when a model uses a built-in tool.
    """

    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    tool_call_id: str
    tool_name: str
    tool_args: str = ""
    provider_metadata: dict[str, Any] | None = None

    kind: Literal["builtin_tool_call"] = "builtin_tool_call"


class BuiltinToolReturnPart(pydantic.BaseModel):
    """The provider's result for a :class:`BuiltinToolCallPart`."""

    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    tool_call_id: str
    tool_name: str
    result: Any = None
    is_error: bool = False
    provider_metadata: dict[str, Any] | None = None

    kind: Literal["builtin_tool_return"] = "builtin_tool_return"
    model_config = pydantic.ConfigDict(frozen=True)


class ReasoningPart(pydantic.BaseModel):
    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    text: str
    provider_metadata: dict[str, Any] | None = None

    kind: Literal["reasoning"] = "reasoning"


class SourceUrlPart(pydantic.BaseModel):
    """A web page the model used to generate its response."""

    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    url: str
    title: str | None = None
    provider_metadata: dict[str, Any] | None = None

    kind: Literal["source_url"] = "source_url"
    model_config = pydantic.ConfigDict(frozen=True)


class SourceDocumentPart(pydantic.BaseModel):
    """A document the model used to generate its response."""

    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    media_type: str
    title: str
    filename: str | None = None
    provider_metadata: dict[str, Any] | None = None

    kind: Literal["source_document"] = "source_document"
    model_config = pydantic.ConfigDict(frozen=True)


SourcePart = SourceUrlPart | SourceDocumentPart
"""A source the model cited. Response-only: providers never get it back."""


class HookPart[T](pydantic.BaseModel):
    id: str = pydantic.Field(default_factory=lambda: generate_id("part"))
    hook_id: str
    hook_type: str
    status: Literal["pending", "resolved", "cancelled"]
    metadata: dict[str, Any] = pydantic.Field(default_factory=dict)
    resolution: T | None = None
    tool_call_id: str | None = None
    """The tool call this hook suspends, if any.

    Set via ``ai.hook(..., tool_call_id=...)``; approval gating sets it
    automatically.  Lets consumers attribute a hook to its tool call
    (e.g. run-blocked tracking, UI rendering) without parsing labels.
    """

    kind: Literal["hook"] = "hook"
    model_config = pydantic.ConfigDict(frozen=True)


Part = Annotated[
    TextPart
    | ToolCallPart
    | ToolResultPart
    | BuiltinToolCallPart
    | BuiltinToolReturnPart
    | ReasoningPart
    | HookPart[Any]
    | FilePart
    | SourceUrlPart
    | SourceDocumentPart,
    pydantic.Field(discriminator="kind"),
]


MessageRole = Literal["user", "assistant", "system", "tool", "internal"]
"""Allowed values for :attr:`Message.role`."""


class Message(pydantic.BaseModel):
    role: MessageRole
    parts: list[Part]
    id: str = pydantic.Field(default_factory=lambda: generate_id("msg"))
    turn_id: str | None = None
    usage: usage_.Usage | None = None
    provider_metadata: dict[str, Any] | None = None

    # Set on the seeded message that ``models.stream`` returns when
    # short-circuiting an existing assistant turn (resume-after-approval
    # flows).  ``Context.add`` skips replay-flagged messages so the loop
    # can call ``context.add(stream.message)`` unconditionally without
    # producing a duplicate turn.
    replay: bool = pydantic.Field(
        default=False,
        exclude_if=cast(
            "Callable[[Any], bool]", weakref.proxy(_exclude_if_falsy)
        ),
        repr=False,
    )

    @property
    def text(self) -> str:
        """Concatenated text parts."""
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))

    @property
    def reasoning(self) -> str:
        """Concatenated reasoning parts."""
        return "".join(
            p.text for p in self.parts if isinstance(p, ReasoningPart)
        )

    @property
    def tool_calls(self) -> list[ToolCallPart]:
        return [p for p in self.parts if isinstance(p, ToolCallPart)]

    @property
    def tool_results(self) -> list[ToolResultPart]:
        return [p for p in self.parts if isinstance(p, ToolResultPart)]

    @property
    def builtin_tool_calls(self) -> list[BuiltinToolCallPart]:
        return [p for p in self.parts if isinstance(p, BuiltinToolCallPart)]

    @property
    def builtin_tool_returns(self) -> list[BuiltinToolReturnPart]:
        return [p for p in self.parts if isinstance(p, BuiltinToolReturnPart)]

    @property
    def files(self) -> list[FilePart]:
        return [p for p in self.parts if isinstance(p, FilePart)]

    @property
    def sources(self) -> list[SourcePart]:
        return [p for p in self.parts if isinstance(p, SourcePart)]

    @property
    def images(self) -> list[FilePart]:
        return [p for p in self.files if p.media_type.startswith("image/")]

    @property
    def videos(self) -> list[FilePart]:
        return [p for p in self.files if p.media_type.startswith("video/")]

    @property
    def audio(self) -> list[FilePart]:
        return [p for p in self.files if p.media_type.startswith("audio/")]

    @overload
    def get_output(self, output_type: None = None) -> str: ...
    @overload
    def get_output[T: pydantic.BaseModel](self, output_type: type[T]) -> T: ...
    def get_output(
        self, output_type: type[pydantic.BaseModel] | None = None
    ) -> Any:
        """Return the final output of this assistant turn.

        With no ``output_type``, returns the concatenated text content.
        With a Pydantic model class, validates the text as JSON against
        it and returns the parsed instance.

        Raises :class:`ValueError` unless the message is a *final*
        assistant message: role ``"assistant"`` with no pending tool calls.
        """
        if self.role != "assistant" or self.tool_calls:
            raise ValueError(
                "get_output() requires a final assistant message "
                "(role='assistant' with no tool calls); "
                f"got role={self.role!r} with "
                f"{len(self.tool_calls)} tool call(s)"
            )
        if output_type is None:
            return self.text
        return output_type.model_validate_json(self.text)


# ``MessageBundle`` forward-references ``Message``, which is defined later in
# this module, so its schema (and the adapter built from it) is incomplete at
# class-creation time.  Rebuild both once ``Message`` exists so importers never
# see a half-built model.
MessageBundle.model_rebuild()
_SPECIAL_TOOL_RESULT_ADAPTER.rebuild(force=True)
