"""Tests for xAI provider-executed tool factories."""

from __future__ import annotations

import pytest

from ai.providers import xai
from ai.providers.xai import tools


def test_web_search_defaults_and_args() -> None:
    default = tools.web_search()
    assert default.kind == "provider"
    assert default.name == "web_search"
    assert default.tool_config is not None
    assert default.tool_config.id == "xai.web_search"
    assert default.tool_config.args == {}

    configured = xai.tools.web_search(
        allowed_domains=["x.ai", "python.org"],
        enable_image_search=True,
        enable_image_understanding=False,
    )
    assert configured.tool_config is not None
    assert configured.tool_config.args == {
        "allowed_domains": ["x.ai", "python.org"],
        "enable_image_search": True,
        "enable_image_understanding": False,
    }

    excluded = xai.tools.web_search(excluded_domains=["example.com"])
    assert excluded.tool_config is not None
    assert excluded.tool_config.args == {"excluded_domains": ["example.com"]}


def test_x_search_defaults_and_args() -> None:
    default = tools.x_search()
    assert default.kind == "provider"
    assert default.name == "x_search"
    assert default.tool_config is not None
    assert default.tool_config.id == "xai.x_search"
    assert default.tool_config.args == {}

    configured = tools.x_search(
        allowed_x_handles=["xai"],
        from_date="2026-01-01",
        to_date="2026-12-31",
        enable_image_understanding=True,
        enable_video_understanding=True,
    )
    assert configured.tool_config is not None
    assert configured.tool_config.args == {
        "allowed_x_handles": ["xai"],
        "from_date": "2026-01-01",
        "to_date": "2026-12-31",
        "enable_image_understanding": True,
        "enable_video_understanding": True,
    }

    excluded = tools.x_search(excluded_x_handles=["spam"])
    assert excluded.tool_config is not None
    assert excluded.tool_config.args == {"excluded_x_handles": ["spam"]}


def test_search_tools_reject_both_allowed_and_excluded() -> None:
    with pytest.raises(ValueError, match="allowed_domains"):
        tools.web_search(
            allowed_domains=["x.ai"],
            excluded_domains=["example.com"],
        )
    with pytest.raises(ValueError, match="allowed_x_handles"):
        tools.x_search(
            allowed_x_handles=["xai"],
            excluded_x_handles=["spam"],
        )


def test_code_execution() -> None:
    tool = tools.code_execution()
    assert tool.kind == "provider"
    assert tool.name == "code_execution"
    assert tool.tool_config is not None
    assert tool.tool_config.id == "xai.code_execution"
    assert tool.tool_config.args == {}


def test_image_generation() -> None:
    default = tools.image_generation()
    assert default.kind == "provider"
    assert default.name == "image_generation"
    assert default.tool_config is not None
    assert default.tool_config.id == "xai.image_generation"
    assert default.tool_config.args == {}

    configured = tools.image_generation(action="edit")
    assert configured.tool_config is not None
    assert configured.tool_config.args == {"action": "edit"}


def test_file_search() -> None:
    minimal = tools.file_search(vector_store_ids=["vs_1"])
    assert minimal.kind == "provider"
    assert minimal.name == "file_search"
    assert minimal.tool_config is not None
    assert minimal.tool_config.id == "xai.file_search"
    assert minimal.tool_config.args == {"vector_store_ids": ["vs_1"]}

    configured = tools.file_search(
        vector_store_ids=["vs_1", "vs_2"], max_num_results=5
    )
    assert configured.tool_config is not None
    assert configured.tool_config.args == {
        "vector_store_ids": ["vs_1", "vs_2"],
        "max_num_results": 5,
    }


def test_mcp() -> None:
    minimal = tools.mcp(
        server_url="https://mcp.deepwiki.com/mcp",
        server_label="deepwiki",
    )
    assert minimal.kind == "provider"
    assert minimal.name == "mcp"
    assert minimal.tool_config is not None
    assert minimal.tool_config.id == "xai.mcp"
    assert minimal.tool_config.args == {
        "server_url": "https://mcp.deepwiki.com/mcp",
        "server_label": "deepwiki",
    }

    configured = tools.mcp(
        server_url="https://mcp.deepwiki.com/mcp",
        server_label="deepwiki",
        server_description="Repo docs",
        allowed_tools=["read_wiki_structure"],
        headers={"X-Token": "abc"},
        authorization="Bearer tok",
    )
    assert configured.tool_config is not None
    assert configured.tool_config.args == {
        "server_url": "https://mcp.deepwiki.com/mcp",
        "server_label": "deepwiki",
        "server_description": "Repo docs",
        "allowed_tools": ["read_wiki_structure"],
        "headers": {"X-Token": "abc"},
        "authorization": "Bearer tok",
    }


def test_mcp_requires_server_label() -> None:
    from typing import Any, cast

    with pytest.raises(TypeError, match="server_label"):
        cast("Any", tools.mcp)(server_url="https://mcp.deepwiki.com/mcp")


def test_factories_are_keyword_only_and_exclude_rejected_tools() -> None:
    from typing import Any, cast

    with pytest.raises(TypeError):
        cast("Any", tools.web_search)(["x.ai"])
    with pytest.raises(TypeError):
        cast("Any", tools.file_search)(["vs_1"])
    with pytest.raises(TypeError):
        cast("Any", tools.mcp)("https://mcp.deepwiki.com/mcp")

    # view_image and view_x_video are rejected by the live API (HTTP 422).
    assert not hasattr(tools, "view_image")
    assert not hasattr(tools, "view_x_video")
