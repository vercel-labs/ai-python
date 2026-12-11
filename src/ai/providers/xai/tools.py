"""xAI provider-executed tool factories."""

from __future__ import annotations

from typing import Any, Literal

from ... import types


def _dict_filter_none(**args: Any) -> dict[str, Any]:
    return {k: v for k, v in args.items() if v is not None}


def _check_exclusive(
    tool_name: str,
    first_name: str,
    first: list[str] | None,
    second_name: str,
    second: list[str] | None,
) -> None:
    if first and second:
        raise ValueError(
            f"xai.{tool_name}: pass only one of "
            f"`{first_name}` or `{second_name}`"
        )


def web_search(
    *,
    allowed_domains: list[str] | None = None,
    excluded_domains: list[str] | None = None,
    enable_image_search: bool | None = None,
    enable_image_understanding: bool | None = None,
) -> types.tools.Tool:
    """Create an xAI server-side web search tool."""
    _check_exclusive(
        "web_search",
        "allowed_domains",
        allowed_domains,
        "excluded_domains",
        excluded_domains,
    )
    return types.tools.Tool(
        kind="provider",
        name="web_search",
        tool_config=types.tools.ToolConfig(
            id="xai.web_search",
            args=_dict_filter_none(
                allowed_domains=allowed_domains,
                excluded_domains=excluded_domains,
                enable_image_search=enable_image_search,
                enable_image_understanding=enable_image_understanding,
            ),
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
    """Create an xAI server-side X (Twitter) search tool."""
    _check_exclusive(
        "x_search",
        "allowed_x_handles",
        allowed_x_handles,
        "excluded_x_handles",
        excluded_x_handles,
    )
    return types.tools.Tool(
        kind="provider",
        name="x_search",
        tool_config=types.tools.ToolConfig(
            id="xai.x_search",
            args=_dict_filter_none(
                allowed_x_handles=allowed_x_handles,
                excluded_x_handles=excluded_x_handles,
                from_date=from_date,
                to_date=to_date,
                enable_image_understanding=enable_image_understanding,
                enable_video_understanding=enable_video_understanding,
            ),
        ),
    )


def code_execution() -> types.tools.Tool:
    """Create an xAI server-side Python code execution tool."""
    return types.tools.Tool(
        kind="provider",
        name="code_execution",
        tool_config=types.tools.ToolConfig(id="xai.code_execution"),
    )


def image_generation(
    *,
    action: Literal["auto", "generate", "edit"] | None = None,
) -> types.tools.Tool:
    """Create an xAI server-side image generation tool."""
    return types.tools.Tool(
        kind="provider",
        name="image_generation",
        tool_config=types.tools.ToolConfig(
            id="xai.image_generation",
            args=_dict_filter_none(action=action),
        ),
    )


def file_search(
    *,
    vector_store_ids: list[str],
    max_num_results: int | None = None,
) -> types.tools.Tool:
    """Create an xAI server-side file/collection search tool."""
    return types.tools.Tool(
        kind="provider",
        name="file_search",
        tool_config=types.tools.ToolConfig(
            id="xai.file_search",
            args=_dict_filter_none(
                vector_store_ids=vector_store_ids,
                max_num_results=max_num_results,
            ),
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
    """Create an xAI server-side remote MCP tool."""
    return types.tools.Tool(
        kind="provider",
        name="mcp",
        tool_config=types.tools.ToolConfig(
            id="xai.mcp",
            args=_dict_filter_none(
                server_url=server_url,
                server_label=server_label,
                server_description=server_description,
                allowed_tools=allowed_tools,
                headers=headers,
                authorization=authorization,
            ),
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
