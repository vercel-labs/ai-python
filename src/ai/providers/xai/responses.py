"""xAI Responses API language-model streaming."""

from __future__ import annotations

import collections
import dataclasses
import json
import mimetypes
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ... import types
from ...models.core import params as params_
from .. import history_utils
from . import errors
from . import params as xai_params

if TYPE_CHECKING:
    import pydantic

    from ...models.core import model as model_
    from . import client as client_

_XAI_METADATA_KEY = "xai"
_ENCRYPTED_CONTENT_INCLUDE = "reasoning.encrypted_content"
_PROTECTED_PARAMS = frozenset({"model", "input", "stream"})
_IMAGE_DETAILS = frozenset({"low", "high", "auto"})

_PROVIDER_TOOL_WIRE_TYPES: dict[str, str] = {
    "xai.web_search": "web_search",
    "xai.x_search": "x_search",
    "xai.code_execution": "code_interpreter",
    "xai.image_generation": "image_generation",
    "xai.file_search": "file_search",
    "xai.mcp": "mcp",
}

_SUB_TOOL_FAMILIES: dict[str, str] = {
    "web_search": "web_search",
    "web_search_with_snippets": "web_search",
    "browse_page": "web_search",
    "x_search": "x_search",
    "x_keyword_search": "x_search",
    "x_user_search": "x_search",
    "x_semantic_search": "x_search",
    "x_thread_fetch": "x_search",
    "code_execution": "code_execution",
    "code_interpreter": "code_execution",
}

_FINISH_REASONS: dict[str, str] = {
    "completed": "stop",
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}


@dataclasses.dataclass
class _TextState:
    block_id: str
    annotations: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    delta_emitted: bool = False
    closed: bool = False


@dataclasses.dataclass
class _ReasoningState:
    block_id: str
    delta_emitted: bool = False
    closed: bool = False


@dataclasses.dataclass
class _FunctionState:
    tool_call_id: str
    tool_name: str
    item_id: str | None = None
    delta_emitted: bool = False
    closed: bool = False


@dataclasses.dataclass
class _BuiltinState:
    item_type: str
    tool_call_id: str
    tool_name: str
    item_id: str | None = None
    code_buffer: str = ""
    delta_emitted: bool = False
    closed: bool = False


@dataclasses.dataclass(frozen=True)
class _BuiltinSpec:
    default_family: str
    args: Callable[[Mapping[str, Any], _BuiltinState], str]
    result: Callable[[Mapping[str, Any], _BuiltinState], tuple[Any, bool]]


def _json_dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


def _not_default(value: object) -> bool:
    return not isinstance(value, params_.ModelProviderDefault)


def _xai_metadata(part: Any) -> dict[str, Any]:
    metadata = getattr(part, "provider_metadata", None)
    if not isinstance(metadata, Mapping):
        return {}
    xai_meta = metadata.get(_XAI_METADATA_KEY)
    if not isinstance(xai_meta, Mapping):
        return {}
    return dict(xai_meta)


def _meta(**fields: Any) -> dict[str, Any] | None:
    clean = {k: v for k, v in fields.items() if v is not None}
    return {_XAI_METADATA_KEY: clean} if clean else None


def _file_part_to_xai(part: types.messages.FilePart) -> dict[str, Any]:
    media_type = (
        (types.media.detect_image_media_type(part.data) or "image/jpeg")
        if part.media_type == "image/*"
        else part.media_type
    )
    xai_meta = _xai_metadata(part)

    if media_type.startswith("image/"):
        image_entry: dict[str, Any] = {
            "type": "input_image",
            "image_url": types.media.data_to_data_url(part.data, media_type),
        }
        detail = xai_meta.get("image_detail")
        if detail is not None:
            if not isinstance(detail, str) or detail not in _IMAGE_DETAILS:
                raise ValueError(
                    "xAI image_detail must be 'low', 'high', or 'auto', "
                    f"got {detail!r}"
                )
            image_entry["detail"] = detail
        return image_entry

    file_id = xai_meta.get("file_id")
    if isinstance(file_id, str) and file_id:
        return {"type": "input_file", "file_id": file_id}

    if isinstance(part.data, str) and types.media.is_downloadable_url(
        part.data
    ):
        return {"type": "input_file", "file_url": part.data}

    filename = (
        part.filename
        or ("document.pdf" if media_type == "application/pdf" else None)
        or f"file{mimetypes.guess_extension(media_type) or ''}"
    )
    return {
        "type": "input_file",
        "filename": filename,
        "file_data": types.media.data_to_data_url(part.data, media_type),
    }


def _tool_result_to_xai(value: Any) -> str | list[dict[str, Any]]:
    if isinstance(value, types.messages.ContentOutput):
        parts: list[dict[str, Any]] = []
        for item in value.value:
            if isinstance(item, types.messages.FilePart):
                parts.append(_file_part_to_xai(item))
            else:
                parts.append({"type": "input_text", "text": item.text})
        return parts
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return _json_dumps(value)


def _messages_to_xai(
    messages: list[types.messages.Message],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []

    for msg in history_utils.repair(messages):
        match msg.role:
            case "system":
                text = "".join(
                    p.text
                    for p in msg.parts
                    if isinstance(p, types.messages.TextPart)
                )
                if text:
                    result.append({"role": "system", "content": text})

            case "user":
                content: list[dict[str, Any]] = []
                for part in msg.parts:
                    match part:
                        case types.messages.TextPart(text=text):
                            content.append({"type": "input_text", "text": text})
                        case types.messages.FilePart():
                            content.append(_file_part_to_xai(part))
                result.append({"role": "user", "content": content})

            case "assistant":
                # xAI rejects item_reference (HTTP 422), so every assistant
                # item is replayed inline. Only BuiltinToolCallPart carries
                # raw_item for provider-executed tools; BuiltinToolReturnPart
                # and assistant FilePart are skipped to avoid duplicates.
                # Streamed multi-agent responses emit multiple reasoning items
                # with the same id; xAI returns HTTP 400 trying to decrypt
                # their encrypted_content on replay, so shared-id reasoning
                # items are replayed with id/summary/status only.
                reasoning_id_counts = collections.Counter(
                    item_id
                    for part in msg.parts
                    if isinstance(part, types.messages.ReasoningPart)
                    and isinstance(
                        item_id := _xai_metadata(part).get("item_id"), str
                    )
                    and item_id
                )
                for part in msg.parts:
                    match part:
                        case types.messages.TextPart(text=text):
                            item_id = _xai_metadata(part).get("item_id")
                            entry: dict[str, Any] = {
                                "role": "assistant",
                                "content": text,
                            }
                            if isinstance(item_id, str) and item_id:
                                entry["id"] = item_id
                            result.append(entry)

                        case types.messages.ReasoningPart(text=text):
                            xai_meta = _xai_metadata(part)
                            raw_id = xai_meta.get("item_id")
                            item_id = (
                                raw_id
                                if isinstance(raw_id, str) and raw_id
                                else None
                            )
                            raw_enc = xai_meta.get(
                                "reasoning_encrypted_content"
                            )
                            encrypted = (
                                raw_enc
                                if isinstance(raw_enc, str) and raw_enc
                                else None
                            )
                            if item_id is None and encrypted is None:
                                continue
                            reasoning_item: dict[str, Any] = {
                                "type": "reasoning",
                                "summary": (
                                    [{"type": "summary_text", "text": text}]
                                    if text
                                    else []
                                ),
                                "status": "completed",
                            }
                            if item_id is not None:
                                reasoning_item["id"] = item_id
                            if encrypted is not None and not (
                                item_id is not None
                                and reasoning_id_counts[item_id] > 1
                            ):
                                reasoning_item["encrypted_content"] = encrypted
                            result.append(reasoning_item)

                        case types.messages.ToolCallPart():
                            item_id = _xai_metadata(part).get("item_id")
                            fc_item: dict[str, Any] = {
                                "type": "function_call",
                                "call_id": part.tool_call_id,
                                "name": part.tool_name,
                                "arguments": part.tool_args,
                                "status": "completed",
                            }
                            if isinstance(item_id, str) and item_id:
                                fc_item["id"] = item_id
                            result.append(fc_item)

                        case types.messages.BuiltinToolCallPart():
                            raw_item = _xai_metadata(part).get("raw_item")
                            if isinstance(raw_item, Mapping):
                                result.append(dict(raw_item))

                        case (
                            types.messages.BuiltinToolReturnPart()
                            | types.messages.FilePart()
                        ):
                            pass

            case "tool":
                for part in msg.parts:
                    if isinstance(part, types.messages.ToolResultPart):
                        result.append(
                            {
                                "type": "function_call_output",
                                "call_id": part.tool_call_id,
                                "output": _tool_result_to_xai(
                                    part.get_model_input()
                                ),
                            }
                        )

    return result


def _tools_to_xai(
    tools: Sequence[types.tools.Tool],
) -> tuple[list[dict[str, Any]], dict[str, str], set[str]]:
    wire_tools: list[dict[str, Any]] = []
    registered_families: dict[str, str] = {}
    provider_tool_names: set[str] = set()

    for tool in tools:
        if tool.kind == "function":
            spec = tool.spec
            if spec is None:
                raise TypeError(f"function tool {tool.name!r} has no spec")
            wire_tools.append(
                {
                    "type": "function",
                    "name": tool.name,
                    "description": spec.description or "",
                    "parameters": spec.params,
                }
            )
            continue

        cfg = tool.tool_config
        tool_id = cfg.id if cfg is not None else None
        if cfg is None or tool_id is None or not tool_id.startswith("xai."):
            raise ValueError(
                f"provider tool {tool.name!r} is not an xAI tool: {tool_id!r}"
            )
        wire_type = _PROVIDER_TOOL_WIRE_TYPES.get(tool_id)
        if wire_type is None:
            raise ValueError(f"unsupported xAI provider tool {tool_id!r}")
        wire_tools.append({"type": wire_type, **cfg.args})
        family = tool_id.removeprefix("xai.")
        registered_families.setdefault(family, tool.name)
        provider_tool_names.add(tool.name)

    return wire_tools, registered_families, provider_tool_names


def _build_request(
    model_id: str,
    messages: list[types.messages.Message],
    *,
    tools: Sequence[types.tools.Tool] | None,
    output_type: type[pydantic.BaseModel] | None,
    params: params_.InferenceRequestParams | None,
) -> tuple[
    dict[str, Any],
    dict[str, str] | None,
    dict[str, Any] | None,
    dict[str, str],
]:
    if params is not None and not isinstance(
        params, params_.InferenceRequestParams
    ):
        raise TypeError("xai stream params must be InferenceRequestParams")

    wire_tools, registered_families, provider_tool_names = _tools_to_xai(
        tools or ()
    )

    body: dict[str, Any] = {}
    include_items: set[str] = {_ENCRYPTED_CONTENT_INCLUDE}
    extra_headers: dict[str, str] | None = None
    extra_query: dict[str, Any] | None = None

    if params is not None:
        if not isinstance(params.sampling, params_.ModelProviderDefault):
            for sampler in params.sampling.values():
                match sampler:
                    case params_.TemperatureSamplerParams(temperature=temp):
                        if _not_default(temp):
                            body["temperature"] = temp
                    case params_.TopPSamplerParams(top_p=top_p):
                        if _not_default(top_p) and top_p is not None:
                            body["top_p"] = top_p
                    case params_.TopKSamplerParams(top_k=top_k):
                        if _not_default(top_k) and top_k is not None:
                            body["top_k"] = top_k
                    case params_.MinPSamplerParams(min_p=min_p):
                        if _not_default(min_p) and min_p is not None:
                            body["min_p"] = min_p
                    case params_.SeedSamplerParams(seed=seed):
                        if _not_default(seed):
                            if isinstance(seed, bool) or (
                                seed is not None
                                and not isinstance(
                                    seed, int | params_.RandomSeed
                                )
                            ):
                                raise TypeError(
                                    "seed must be an int, RANDOM, "
                                    "DEFAULT, or None"
                                )
                            if isinstance(seed, int) and seed != -1:
                                raise ValueError("xAI does not support seed")
                    case params_.RepetitionPenaltyParams() as rep:
                        for field in (
                            "frequency_penalty",
                            "presence_penalty",
                            "repetition_penalty",
                            "consideration_window",
                        ):
                            val = getattr(rep, field)
                            if _not_default(val) and val is not None:
                                raise ValueError(
                                    f"xAI does not support {field}"
                                )

        if not isinstance(params.reasoning, params_.ModelProviderDefault):
            effort = params.reasoning.effort
            if _not_default(effort):
                body["reasoning"] = {
                    "effort": "none" if effort is None else effort
                }

        if params.output is not None:
            output = params.output
            if output.max_tokens is not None:
                body["max_output_tokens"] = output.max_tokens
            if output.include is not None:
                include_items.update(output.include)
            if _not_default(output.reasoning_summary):
                raise ValueError("xAI does not support reasoning_summary")
            if (
                _not_default(output.text_verbosity)
                and output.text_verbosity is not None
            ):
                raise ValueError("xAI does not support text_verbosity")

        if params.tool_calling is not None:
            tc = params.tool_calling
            if (
                _not_default(tc.max_tool_calls)
                and tc.max_tool_calls is not None
            ):
                raise ValueError(
                    "xAI does not support max_tool_calls; "
                    "use XAIParams(max_turns=...)"
                )
            if _not_default(tc.parallel_tool_calls):
                body["parallel_tool_calls"] = tc.parallel_tool_calls
            tool_choice = tc.tool_choice
            if isinstance(tool_choice, params_.ToolChoiceMode):
                body["tool_choice"] = tool_choice.value
            elif isinstance(tool_choice, params_.ToolRef):
                name = str(tool_choice)
                if name in provider_tool_names:
                    raise ValueError(f"xAI cannot force provider tool {name!r}")
                body["tool_choice"] = {"type": "function", "name": name}
            else:
                raise ValueError("xAI does not support ToolSelection")

        if params.provider_service is not None:
            if _not_default(params.provider_service.service_tier):
                body["service_tier"] = params.provider_service.service_tier

        if params.safety_identifier is not None:
            body["user"] = params.safety_identifier

        if params.cache is not None:
            if params.cache.key is not None:
                body["prompt_cache_key"] = params.cache.key
            if _not_default(params.cache.retention):
                raise ValueError("xAI does not support cache.retention")

        if params.metadata is not None:
            raise ValueError("xAI does not support metadata")
        if params.context_management is not None:
            raise ValueError("xAI does not support context_management")

        if params.provider_params is not None:
            if not isinstance(params.provider_params, Mapping):
                raise TypeError("xai provider_params must be a mapping")
            xai_value = params.provider_params.get(xai_params.XAIParams)
            if xai_value is not None and not isinstance(
                xai_value, xai_params.XAIParams
            ):
                raise TypeError(
                    "xai provider_params[XAIParams] must be XAIParams"
                )
            if xai_value is not None:
                if xai_value.store is not None:
                    body["store"] = xai_value.store
                if xai_value.max_turns is not None:
                    body["max_turns"] = xai_value.max_turns

        if params.extra_headers is not None:
            extra_headers = {
                k: v
                for k, v in params.extra_headers.items()
                if not isinstance(v, params_.Unset)
            }
        if params.extra_query is not None:
            extra_query = dict(params.extra_query)
        if params.extra_body is not None:
            protected = sorted(_PROTECTED_PARAMS & params.extra_body.keys())
            if protected:
                raise ValueError(
                    "xai params cannot override protocol-owned fields: "
                    + ", ".join(protected)
                )
            extra = dict(params.extra_body)
            extra_include = extra.pop("include", None)
            if isinstance(extra_include, Sequence) and not isinstance(
                extra_include, str | bytes
            ):
                include_items.update(
                    entry for entry in extra_include if isinstance(entry, str)
                )
            body.update(extra)

    body["model"] = model_id
    body["input"] = _messages_to_xai(messages)
    body["stream"] = True
    body["include"] = sorted(include_items)

    if wire_tools:
        body["tools"] = wire_tools

    if output_type is not None:
        text_config = dict(body.get("text") or {})
        text_config["format"] = {
            "type": "json_schema",
            "name": output_type.__name__,
            "schema": output_type.model_json_schema(),
            "strict": True,
        }
        body["text"] = text_config

    return body, extra_headers, extra_query, registered_families


def _web_search_args(item: Mapping[str, Any], _state: _BuiltinState) -> str:
    action = item.get("action")
    if isinstance(action, Mapping):
        clean = {k: v for k, v in action.items() if k != "sources"}
        if clean:
            return _json_dumps(clean)
    return "{}"


def _web_search_result(
    item: Mapping[str, Any], _state: _BuiltinState
) -> tuple[Any, bool]:
    is_error = item.get("status") == "failed"
    action = item.get("action")
    if not isinstance(action, Mapping):
        return {}, is_error
    action_type = action.get("type")
    mapped_action: dict[str, Any]
    if action_type == "search":
        mapped_action = {"type": "search"}
        if isinstance(action.get("query"), str):
            mapped_action["query"] = action["query"]
        queries = action.get("queries")
        if isinstance(queries, list) and all(
            isinstance(q, str) for q in queries
        ):
            mapped_action["queries"] = list(queries)
    elif action_type == "open_page":
        mapped_action = {"type": "open_page"}
        if isinstance(action.get("url"), str):
            mapped_action["url"] = action["url"]
    elif action_type == "find_in_page":
        mapped_action = {"type": "find_in_page"}
        if isinstance(action.get("url"), str):
            mapped_action["url"] = action["url"]
        if isinstance(action.get("pattern"), str):
            mapped_action["pattern"] = action["pattern"]
    else:
        return {}, is_error
    raw_sources = action.get("sources")
    sources = (
        [
            {"type": "url", "url": src["url"]}
            for src in raw_sources
            if isinstance(src, Mapping)
            and src.get("type") == "url"
            and isinstance(src.get("url"), str)
        ]
        if isinstance(raw_sources, list)
        else []
    )
    payload: dict[str, Any] = {"action": mapped_action}
    if sources:
        payload["sources"] = sources
    return payload, is_error


def _custom_tool_args(item: Mapping[str, Any], _state: _BuiltinState) -> str:
    raw_input = item.get("input")
    if isinstance(raw_input, str) and raw_input:
        return raw_input
    return "{}"


def _empty_result(
    item: Mapping[str, Any], _state: _BuiltinState
) -> tuple[Any, bool]:
    return {}, item.get("status") == "failed"


def _code_interpreter_args(
    item: Mapping[str, Any], state: _BuiltinState
) -> str:
    code = item.get("code")
    text = code if isinstance(code, str) and code else state.code_buffer
    return _json_dumps({"code": text}) if text else "{}"


def _code_interpreter_result(
    item: Mapping[str, Any], state: _BuiltinState
) -> tuple[Any, bool]:
    is_error = item.get("status") == "failed"
    code = item.get("code")
    text = code if isinstance(code, str) and code else state.code_buffer
    payload: dict[str, Any] = {}
    if text:
        payload["code"] = text
    if "outputs" in item:
        payload["outputs"] = item["outputs"]
    return payload, is_error


def _file_search_args(item: Mapping[str, Any], _state: _BuiltinState) -> str:
    queries = item.get("queries")
    return _json_dumps({"queries": queries}) if queries else "{}"


def _file_search_result(
    item: Mapping[str, Any], _state: _BuiltinState
) -> tuple[Any, bool]:
    is_error = item.get("status") == "failed"
    payload: dict[str, Any] = {}
    if "queries" in item:
        payload["queries"] = item["queries"]
    if "results" in item:
        payload["results"] = item["results"]
    return payload, is_error


def _mcp_args(item: Mapping[str, Any], _state: _BuiltinState) -> str:
    arguments = item.get("arguments")
    if isinstance(arguments, str) and arguments:
        return arguments
    return "{}"


def _mcp_result(
    item: Mapping[str, Any], _state: _BuiltinState
) -> tuple[Any, bool]:
    # Live xAI returns error="" (empty string) on successful MCP calls.
    err = item.get("error")
    has_error = isinstance(err, str) and bool(err)
    is_error = item.get("status") == "failed" or has_error
    payload: dict[str, Any] = {}
    for key in ("server_label", "name", "output"):
        if key in item and item[key] is not None:
            payload[key] = item[key]
    if has_error:
        payload["error"] = err
    return payload, is_error


def _image_generation_args(
    item: Mapping[str, Any], _state: _BuiltinState
) -> str:
    prompt = item.get("prompt")
    if isinstance(prompt, str) and prompt:
        return _json_dumps({"prompt": prompt})
    return "{}"


def _image_generation_result(
    item: Mapping[str, Any], _state: _BuiltinState
) -> tuple[Any, bool]:
    b64 = item.get("result")
    if isinstance(b64, str) and b64:
        payload: dict[str, Any] = {"result": b64}
        prompt = item.get("prompt")
        if isinstance(prompt, str) and prompt:
            payload["prompt"] = prompt
        return payload, item.get("status") == "failed"
    return {}, True


_BUILTIN_SPECS: dict[str, _BuiltinSpec] = {
    "web_search_call": _BuiltinSpec(
        "web_search", _web_search_args, _web_search_result
    ),
    "x_search_call": _BuiltinSpec("x_search", _mcp_args, _empty_result),
    "custom_tool_call": _BuiltinSpec(
        "custom_tool", _custom_tool_args, _empty_result
    ),
    "code_interpreter_call": _BuiltinSpec(
        "code_execution", _code_interpreter_args, _code_interpreter_result
    ),
    "code_execution_call": _BuiltinSpec(
        "code_execution", _code_interpreter_args, _code_interpreter_result
    ),
    "file_search_call": _BuiltinSpec(
        "file_search", _file_search_args, _file_search_result
    ),
    "mcp_call": _BuiltinSpec("mcp", _mcp_args, _mcp_result),
    "image_generation_call": _BuiltinSpec(
        "image_generation", _image_generation_args, _image_generation_result
    ),
}


def _resolve_builtin_name(
    item_type: str,
    item: Mapping[str, Any],
    registered_families: Mapping[str, str],
) -> str:
    raw_name = item.get("name")
    sub_name = raw_name if isinstance(raw_name, str) and raw_name else None
    if item_type == "custom_tool_call":
        family = _SUB_TOOL_FAMILIES.get(sub_name or "", sub_name or "")
        return registered_families.get(family, family)
    if item_type == "mcp_call":
        return registered_families.get("mcp") or sub_name or "mcp"
    spec = _BUILTIN_SPECS[item_type]
    return registered_families.get(spec.default_family, spec.default_family)


def _extract_url_citation(ann: Mapping[str, Any]) -> dict[str, Any] | None:
    if ann.get("type") != "url_citation":
        return None
    citation: dict[str, Any] = {"type": "url_citation"}
    for key in ("url", "title", "start_index", "end_index"):
        if key in ann and ann[key] is not None:
            citation[key] = ann[key]
    return citation


def _extract_message_extras(
    item: Mapping[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    texts: list[str] = []
    annotations: list[dict[str, Any]] = []
    content = item.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, Mapping):
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
            part_annotations = part.get("annotations")
            if isinstance(part_annotations, list):
                for ann in part_annotations:
                    if isinstance(ann, Mapping):
                        citation = _extract_url_citation(ann)
                        if citation is not None:
                            annotations.append(citation)
    return "".join(texts), annotations


def _usage_from_response(
    response: Mapping[str, Any],
) -> types.usage.Usage | None:
    usage = response.get("usage")
    if not isinstance(usage, Mapping):
        return None
    input_details = usage.get("input_tokens_details")
    output_details = usage.get("output_tokens_details")
    if not isinstance(input_details, Mapping):
        input_details = {}
    if not isinstance(output_details, Mapping):
        output_details = {}
    return types.usage.Usage(
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        reasoning_tokens=output_details.get("reasoning_tokens"),
        cache_read_tokens=input_details.get("cached_tokens"),
        raw=dict(usage),
    )


def _finish_reason_from_response(
    response: Mapping[str, Any],
    *,
    has_function_call: bool,
) -> tuple[str | None, str | None]:
    status = response.get("status")
    if status == "incomplete":
        details = response.get("incomplete_details")
        incomplete_reason = (
            details.get("reason") if isinstance(details, Mapping) else None
        )
        raw_reason = (
            incomplete_reason
            if isinstance(incomplete_reason, str) and incomplete_reason
            else status
        )
        mapped = _FINISH_REASONS.get(raw_reason, "other")
        return mapped, (raw_reason if mapped == "other" else None)
    if status == "completed":
        output = response.get("output")
        if has_function_call or (
            isinstance(output, list)
            and any(
                isinstance(item, Mapping)
                and item.get("type") == "function_call"
                for item in output
            )
        ):
            return "tool_call", None
        return "stop", None
    if isinstance(status, str) and status:
        mapped = _FINISH_REASONS.get(status, "other")
        return mapped, (status if mapped == "other" else None)
    return None, None


async def stream(
    client: client_.XAIClient,
    model: model_.Model,
    messages: list[types.messages.Message],
    *,
    tools: Sequence[types.tools.Tool] | None = None,
    output_type: type[pydantic.BaseModel] | None = None,
    params: params_.InferenceRequestParams | None = None,
    provider: str,
) -> AsyncGenerator[types.events.Event]:
    """Stream a language-model response from the xAI Responses API."""
    body, extra_headers, extra_query, registered_families = _build_request(
        model.id,
        messages,
        tools=tools,
        output_type=output_type,
        params=params,
    )

    text_by_item: dict[str, _TextState] = {}
    text_by_index: dict[int, _TextState] = {}
    reasoning_by_item: dict[str, _ReasoningState] = {}
    reasoning_by_index: dict[int, _ReasoningState] = {}
    func_by_item: dict[str, _FunctionState] = {}
    func_by_index: dict[int, _FunctionState] = {}
    builtin_by_item: dict[str, _BuiltinState] = {}
    builtin_by_index: dict[int, _BuiltinState] = {}
    open_order: list[
        _TextState | _ReasoningState | _FunctionState | _BuiltinState
    ] = []

    has_function_call = False
    final_response: Mapping[str, Any] | None = None

    def _index_of(data: Mapping[str, Any]) -> int | None:
        idx = data.get("output_index")
        return (
            idx if isinstance(idx, int) and not isinstance(idx, bool) else None
        )

    def _lookup[S](
        by_item: dict[str, S],
        by_index: dict[int, S],
        data: Mapping[str, Any],
        item_id: str | None = None,
    ) -> S | None:
        key = item_id or data.get("item_id")
        if isinstance(key, str) and key in by_item:
            return by_item[key]
        idx = _index_of(data)
        if idx is not None and idx in by_index:
            return by_index[idx]
        return None

    def _close_text(
        state: _TextState,
        item: Mapping[str, Any] | None,
    ) -> list[types.events.Event]:
        if state.closed:
            return []
        state.closed = True
        out: list[types.events.Event] = []
        annotations = state.annotations
        if item is not None:
            fallback_text, item_annotations = _extract_message_extras(item)
            if not state.delta_emitted and fallback_text:
                state.delta_emitted = True
                out.append(
                    types.events.TextDelta(
                        block_id=state.block_id,
                        chunk=fallback_text,
                    )
                )
            if item_annotations:
                annotations = item_annotations
        out.append(
            types.events.TextEnd(
                block_id=state.block_id,
                provider_metadata=_meta(
                    item_id=state.block_id,
                    annotations=annotations or None,
                ),
            )
        )
        return out

    def _close_reasoning(
        state: _ReasoningState,
        item: Mapping[str, Any] | None,
    ) -> list[types.events.Event]:
        if state.closed:
            return []
        state.closed = True
        out: list[types.events.Event] = []
        encrypted_content: str | None = None
        if item is not None:
            enc = item.get("encrypted_content")
            if isinstance(enc, str) and enc:
                encrypted_content = enc
            if not state.delta_emitted:
                raw_blocks = item.get("summary") or item.get("content")
                if isinstance(raw_blocks, list):
                    summary_text = "\n\n".join(
                        s["text"]
                        for s in raw_blocks
                        if isinstance(s, Mapping)
                        and isinstance(s.get("text"), str)
                        and s["text"]
                    )
                    if summary_text:
                        state.delta_emitted = True
                        out.append(
                            types.events.ReasoningDelta(
                                block_id=state.block_id,
                                chunk=summary_text,
                            )
                        )
        out.append(
            types.events.ReasoningEnd(
                block_id=state.block_id,
                provider_metadata=_meta(
                    item_id=state.block_id,
                    reasoning_encrypted_content=encrypted_content,
                ),
            )
        )
        return out

    def _close_function(
        state: _FunctionState,
        item: Mapping[str, Any] | None,
    ) -> list[types.events.Event]:
        if state.closed:
            return []
        state.closed = True
        out: list[types.events.Event] = []
        if item is not None:
            arguments = item.get("arguments")
            if (
                not state.delta_emitted
                and isinstance(arguments, str)
                and arguments
            ):
                state.delta_emitted = True
                out.append(
                    types.events.ToolDelta(
                        tool_call_id=state.tool_call_id,
                        chunk=arguments,
                    )
                )
        out.append(
            types.events.ToolEnd(
                tool_call_id=state.tool_call_id,
                tool_call=types.messages.DUMMY_TOOL_CALL,
                provider_metadata=_meta(item_id=state.item_id),
            )
        )
        return out

    def _close_builtin(
        state: _BuiltinState,
        item: Mapping[str, Any] | None,
    ) -> list[types.events.Event]:
        if state.closed:
            return []
        state.closed = True
        out: list[types.events.Event] = []
        spec = _BUILTIN_SPECS[state.item_type]
        effective_item: Mapping[str, Any] = item if item is not None else {}

        args_str = spec.args(effective_item, state)
        if not state.delta_emitted and args_str:
            state.delta_emitted = True
            out.append(
                types.events.BuiltinToolDelta(
                    tool_call_id=state.tool_call_id,
                    chunk=args_str,
                )
            )

        call_meta = _meta(
            item_id=state.item_id,
            raw_item=dict(item) if item is not None else None,
        )
        light_meta = _meta(item_id=state.item_id)
        out.append(
            types.events.BuiltinToolEnd(
                tool_call_id=state.tool_call_id,
                tool_call=types.messages.BuiltinToolCallPart(
                    tool_call_id=state.tool_call_id,
                    tool_name=state.tool_name,
                    tool_args=args_str,
                    provider_metadata=call_meta,
                ),
                provider_metadata=call_meta,
            )
        )

        if state.item_type == "image_generation_call":
            b64 = effective_item.get("result")
            if isinstance(b64, str) and b64:
                out.append(
                    types.events.FileEvent(
                        block_id=state.item_id or state.tool_call_id,
                        media_type=(
                            types.media.detect_image_media_type(b64)
                            or "image/png"
                        ),
                        data=b64,
                        provider_metadata=_meta(item_id=state.item_id),
                    )
                )

        result_payload, is_error = spec.result(effective_item, state)
        out.append(
            types.events.BuiltinToolResult(
                tool_call_id=state.tool_call_id,
                result=types.messages.BuiltinToolReturnPart(
                    tool_call_id=state.tool_call_id,
                    tool_name=state.tool_name,
                    result=result_payload,
                    is_error=is_error,
                    provider_metadata=light_meta,
                ),
                provider_metadata=light_meta,
            )
        )
        return out

    def _open_text(
        block_id: str, idx: int | None
    ) -> tuple[_TextState, types.events.TextStart]:
        state = _TextState(block_id=block_id)
        text_by_item[block_id] = state
        if idx is not None:
            text_by_index[idx] = state
        open_order.append(state)
        return state, types.events.TextStart(
            block_id=block_id,
            provider_metadata=_meta(item_id=block_id),
        )

    def _open_reasoning(
        block_id: str, idx: int | None
    ) -> tuple[_ReasoningState, types.events.ReasoningStart]:
        state = _ReasoningState(block_id=block_id)
        reasoning_by_item[block_id] = state
        if idx is not None:
            reasoning_by_index[idx] = state
        open_order.append(state)
        return state, types.events.ReasoningStart(
            block_id=block_id,
            provider_metadata=_meta(item_id=block_id),
        )

    def _open_function(
        item: Mapping[str, Any], item_id: str | None, idx: int | None
    ) -> tuple[_FunctionState, types.events.ToolStart]:
        call_id = item.get("call_id")
        tool_call_id = (
            call_id
            if isinstance(call_id, str) and call_id
            else (item_id or f"fc:{idx}")
        )
        tool_name = str(item.get("name") or "")
        state = _FunctionState(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            item_id=item_id,
        )
        if item_id is not None:
            func_by_item[item_id] = state
        if idx is not None:
            func_by_index[idx] = state
        open_order.append(state)
        return state, types.events.ToolStart(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            provider_metadata=_meta(item_id=item_id),
        )

    def _open_builtin(
        item_type: str,
        item: Mapping[str, Any],
        item_id: str | None,
        idx: int | None,
    ) -> tuple[_BuiltinState, types.events.BuiltinToolStart]:
        call_id = item.get("call_id")
        tool_call_id = (
            call_id
            if isinstance(call_id, str) and call_id
            else (item_id or f"bt:{idx}")
        )
        tool_name = _resolve_builtin_name(item_type, item, registered_families)
        state = _BuiltinState(
            item_type=item_type,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            item_id=item_id,
        )
        if item_id is not None:
            builtin_by_item[item_id] = state
        if idx is not None:
            builtin_by_index[idx] = state
        open_order.append(state)
        return state, types.events.BuiltinToolStart(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            provider_metadata=_meta(item_id=item_id),
        )

    async with client.stream_events(
        "/responses",
        json=body,
        params=extra_query,
        headers=extra_headers,
        model_id=model.id,
    ) as sse_events:
        yield types.events.StreamStart()

        async for data in sse_events:
            event_type = data.get("type")
            response = data.get("response")
            is_failed = (
                isinstance(response, Mapping)
                and response.get("status") == "failed"
            )

            if event_type in {"error", "response.failed"} or is_failed:
                raise errors.map_stream_error(
                    data, provider=provider, model_id=model.id
                )

            if event_type in {"response.completed", "response.incomplete"}:
                if isinstance(response, Mapping):
                    final_response = response
                continue

            if event_type == "response.output_item.added":
                item = data.get("item")
                if not isinstance(item, Mapping):
                    continue
                item_type = item.get("type")
                idx = _index_of(data)
                raw_id = item.get("id")
                item_id = raw_id if isinstance(raw_id, str) and raw_id else None

                if item_type == "message":
                    _, start_ev = _open_text(item_id or f"msg:{idx}", idx)
                    yield start_ev
                elif item_type == "reasoning":
                    _, r_start = _open_reasoning(
                        item_id or f"reasoning:{idx}", idx
                    )
                    yield r_start
                elif item_type == "function_call":
                    has_function_call = True
                    _, f_start = _open_function(item, item_id, idx)
                    yield f_start
                elif isinstance(item_type, str) and item_type in _BUILTIN_SPECS:
                    _, b_start = _open_builtin(item_type, item, item_id, idx)
                    yield b_start
                continue

            if event_type == "response.output_text.delta":
                t_state = _lookup(text_by_item, text_by_index, data)
                if t_state is None:
                    raw_id = data.get("item_id")
                    idx = _index_of(data)
                    t_state, t_start = _open_text(
                        raw_id
                        if isinstance(raw_id, str) and raw_id
                        else f"msg:{idx}",
                        idx,
                    )
                    yield t_start
                delta = data.get("delta")
                if isinstance(delta, str) and delta:
                    t_state.delta_emitted = True
                    yield types.events.TextDelta(
                        block_id=t_state.block_id, chunk=delta
                    )
                continue

            if event_type == "response.output_text.annotation.added":
                t_state = _lookup(text_by_item, text_by_index, data)
                ann = data.get("annotation")
                if t_state is not None and isinstance(ann, Mapping):
                    citation = _extract_url_citation(ann)
                    if citation is not None:
                        t_state.annotations.append(citation)
                continue

            if event_type == "response.reasoning_summary_part.added":
                r_state = _lookup(reasoning_by_item, reasoning_by_index, data)
                if r_state is None:
                    raw_id = data.get("item_id")
                    idx = _index_of(data)
                    _, r_start = _open_reasoning(
                        raw_id
                        if isinstance(raw_id, str) and raw_id
                        else f"reasoning:{idx}",
                        idx,
                    )
                    yield r_start
                continue

            if event_type in {
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            }:
                r_state = _lookup(reasoning_by_item, reasoning_by_index, data)
                if r_state is None:
                    raw_id = data.get("item_id")
                    idx = _index_of(data)
                    r_state, r_start = _open_reasoning(
                        raw_id
                        if isinstance(raw_id, str) and raw_id
                        else f"reasoning:{idx}",
                        idx,
                    )
                    yield r_start
                delta = data.get("delta")
                if isinstance(delta, str) and delta:
                    r_state.delta_emitted = True
                    yield types.events.ReasoningDelta(
                        block_id=r_state.block_id, chunk=delta
                    )
                continue

            if event_type == "response.function_call_arguments.delta":
                fn_state = _lookup(func_by_item, func_by_index, data)
                delta = data.get("delta")
                if fn_state is not None and isinstance(delta, str) and delta:
                    fn_state.delta_emitted = True
                    yield types.events.ToolDelta(
                        tool_call_id=fn_state.tool_call_id, chunk=delta
                    )
                continue

            if event_type == "response.function_call_arguments.done":
                fn_state = _lookup(func_by_item, func_by_index, data)
                arguments = data.get("arguments")
                if (
                    fn_state is not None
                    and not fn_state.delta_emitted
                    and isinstance(arguments, str)
                    and arguments
                ):
                    fn_state.delta_emitted = True
                    yield types.events.ToolDelta(
                        tool_call_id=fn_state.tool_call_id, chunk=arguments
                    )
                continue

            if event_type in {
                "response.custom_tool_call_input.delta",
                "response.mcp_call_arguments.delta",
            }:
                bt_state = _lookup(builtin_by_item, builtin_by_index, data)
                delta = data.get("delta")
                if bt_state is not None and isinstance(delta, str) and delta:
                    bt_state.delta_emitted = True
                    yield types.events.BuiltinToolDelta(
                        tool_call_id=bt_state.tool_call_id, chunk=delta
                    )
                continue

            if event_type in {
                "response.custom_tool_call_input.done",
                "response.mcp_call_arguments.done",
            }:
                bt_state = _lookup(builtin_by_item, builtin_by_index, data)
                chunk = data.get("input") or data.get("arguments")
                if (
                    bt_state is not None
                    and not bt_state.delta_emitted
                    and isinstance(chunk, str)
                    and chunk
                ):
                    bt_state.delta_emitted = True
                    yield types.events.BuiltinToolDelta(
                        tool_call_id=bt_state.tool_call_id, chunk=chunk
                    )
                continue

            if event_type == "response.code_interpreter_call_code.delta":
                bt_state = _lookup(builtin_by_item, builtin_by_index, data)
                delta = data.get("delta")
                if bt_state is not None and isinstance(delta, str):
                    bt_state.code_buffer += delta
                continue

            if event_type == "response.code_interpreter_call_code.done":
                bt_state = _lookup(builtin_by_item, builtin_by_index, data)
                code = data.get("code")
                if bt_state is not None and isinstance(code, str):
                    bt_state.code_buffer = code
                continue

            if event_type == "response.output_item.done":
                item = data.get("item")
                if not isinstance(item, Mapping):
                    continue
                item_type = item.get("type")
                idx = _index_of(data)
                raw_id = item.get("id")
                item_id = raw_id if isinstance(raw_id, str) and raw_id else None

                if item_type == "message":
                    t_state = _lookup(
                        text_by_item, text_by_index, data, item_id=item_id
                    )
                    if t_state is None:
                        t_state, t_start = _open_text(
                            item_id or f"msg:{idx}", idx
                        )
                        yield t_start
                    for ev in _close_text(t_state, item):
                        yield ev
                elif item_type == "reasoning":
                    r_state = _lookup(
                        reasoning_by_item,
                        reasoning_by_index,
                        data,
                        item_id=item_id,
                    )
                    if r_state is None:
                        r_state, r_start = _open_reasoning(
                            item_id or f"reasoning:{idx}", idx
                        )
                        yield r_start
                    for ev in _close_reasoning(r_state, item):
                        yield ev
                elif item_type == "function_call":
                    has_function_call = True
                    fn_state = _lookup(
                        func_by_item, func_by_index, data, item_id=item_id
                    )
                    if fn_state is None:
                        fn_state, f_start = _open_function(item, item_id, idx)
                        yield f_start
                    for ev in _close_function(fn_state, item):
                        yield ev
                elif isinstance(item_type, str) and item_type in _BUILTIN_SPECS:
                    bt_state = _lookup(
                        builtin_by_item,
                        builtin_by_index,
                        data,
                        item_id=item_id,
                    )
                    if bt_state is None:
                        bt_state, b_start = _open_builtin(
                            item_type, item, item_id, idx
                        )
                        yield b_start
                    for ev in _close_builtin(bt_state, item):
                        yield ev
                continue

        # Close any blocks left open (e.g., on response.incomplete where xAI
        # skips the .done events, or when a stream terminates abruptly).
        final_items_by_id: dict[str, Mapping[str, Any]] = {}
        if final_response is not None and isinstance(
            final_response.get("output"), list
        ):
            for out_item in final_response["output"]:
                if isinstance(out_item, Mapping) and isinstance(
                    out_item.get("id"), str
                ):
                    final_items_by_id[out_item["id"]] = out_item

        for state in open_order:
            if state.closed:
                continue
            if isinstance(state, _TextState):
                for ev in _close_text(
                    state, final_items_by_id.get(state.block_id)
                ):
                    yield ev
            elif isinstance(state, _ReasoningState):
                for ev in _close_reasoning(
                    state, final_items_by_id.get(state.block_id)
                ):
                    yield ev
            elif final_response is not None and isinstance(
                state, _FunctionState
            ):
                final_item = (
                    final_items_by_id.get(state.item_id)
                    if state.item_id is not None
                    else None
                )
                for ev in _close_function(state, final_item):
                    yield ev
            elif final_response is not None and isinstance(
                state, _BuiltinState
            ):
                final_item = (
                    final_items_by_id.get(state.item_id)
                    if state.item_id is not None
                    else None
                )
                for ev in _close_builtin(state, final_item):
                    yield ev

        if final_response is None:
            return

        finish_reason, raw_status = _finish_reason_from_response(
            final_response, has_function_call=has_function_call
        )
        service_tier = final_response.get("service_tier")
        rid = final_response.get("id")
        rmodel = final_response.get("model")
        yield types.events.StreamEnd(
            usage=_usage_from_response(final_response),
            finish_reason=finish_reason,
            provider_metadata=_meta(
                service_tier=(
                    service_tier
                    if isinstance(service_tier, str) and service_tier
                    else None
                ),
                status=raw_status,
            ),
            response_id=rid if isinstance(rid, str) else None,
            response_model=rmodel if isinstance(rmodel, str) else None,
        )


__all__ = ["stream"]
