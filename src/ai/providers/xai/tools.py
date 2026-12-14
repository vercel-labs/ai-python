"""xAI provider-executed tool factories."""

from __future__ import annotations

from typing import Any, Literal

from ... import types


def web_search(
    *,
    allowed_domains: list[str] | None = None,
    excluded_domains: list[str] | None = None,
    enable_image_search: bool | None = None,
    enable_image_understanding: bool | None = None,
) -> types.tools.Tool:
    if allowed_domains and excluded_domains:
        raise ValueError(
            "xai.web_search: pass only one of "
            "`allowed_domains` or `excluded_domains`"
        )
    raw_args: dict[str, Any] = {
        "allowed_domains": allowed_domains,
        "excluded_domains": excluded_domains,
        "enable_image_search": enable_image_search,
        "enable_image_understanding": enable_image_understanding,
    }
    return types.tools.Tool(
        kind="provider",
        name="web_search",
        tool_config=types.tools.ToolConfig(
            id="xai.web_search",
            args={k: v for k, v in raw_args.items() if v is not None},
        ),
    )


def x_search(
    *,
    allowed_x_handles: list[str] | None = None,
    excluded_x_handles: list[str] | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    enable_image_understanding: bool | None = None,
    enable_video_understanding: bool | None = None,
) -> types.tools.Tool:
    if allowed_x_handles and excluded_x_handles:
        raise ValueError(
            "xai.x_search: pass only one of "
            "`allowed_x_handles` or `excluded_x_handles`"
        )
    raw_args: dict[str, Any] = {
        "allowed_x_handles": allowed_x_handles,
        "excluded_x_handles": excluded_x_handles,
        "from_date": from_date,
        "to_date": to_date,
        "enable_image_understanding": enable_image_understanding,
        "enable_video_understanding": enable_video_understanding,
    }
    return types.tools.Tool(
        kind="provider",
        name="x_search",
        tool_config=types.tools.ToolConfig(
            id="xai.x_search",
            args={k: v for k, v in raw_args.items() if v is not None},
        ),
    )


def code_execution() -> types.tools.Tool:
    """Server-side Python execution (xAI wire type ``code_interpreter``)."""
    return types.tools.Tool(
        kind="provider",
        name="code_execution",
        tool_config=types.tools.ToolConfig(id="xai.code_execution"),
    )


def image_generation(
    *,
    action: Literal["auto", "generate", "edit"] | None = None,
) -> types.tools.Tool:
    return types.tools.Tool(
        kind="provider",
        name="image_generation",
        tool_config=types.tools.ToolConfig(
            id="xai.image_generation",
            args={"action": action} if action is not None else {},
        ),
    )


def file_search(
    *,
    vector_store_ids: list[str],
    max_num_results: int | None = None,
) -> types.tools.Tool:
    args: dict[str, Any] = {"vector_store_ids": vector_store_ids}
    if max_num_results is not None:
        args["max_num_results"] = max_num_results
    return types.tools.Tool(
        kind="provider",
        name="file_search",
        tool_config=types.tools.ToolConfig(
            id="xai.file_search",
            args=args,
        ),
    )


def mcp(
    *,
    server_url: str,
    server_label: str,
    server_description: str | None = None,
    allowed_tools: list[str] | None = None,
    headers: dict[str, str] | None = None,
    authorization: str | None = None,
) -> types.tools.Tool:
    raw_args: dict[str, Any] = {
        "server_url": server_url,
        "server_label": server_label,
        "server_description": server_description,
        "allowed_tools": allowed_tools,
        "headers": headers,
        "authorization": authorization,
    }
    return types.tools.Tool(
        kind="provider",
        name="mcp",
        tool_config=types.tools.ToolConfig(
            id="xai.mcp",
            args={k: v for k, v in raw_args.items() if v is not None},
        ),
    )


__all__ = [
    "code_execution",
    "file_search",
    "image_generation",
    "mcp",
    "web_search",
    "x_search",
]
