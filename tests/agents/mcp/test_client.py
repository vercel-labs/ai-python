"""MCP client: tool conversion, end-to-end execution."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import gc
import importlib
import weakref
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import mcp.client.session
import mcp.types
import pytest

import ai
from ai.agents.mcp import client as mcp_client
from ai.agents.mcp.client import _mcp_tool_to_native

from ...conftest import (
    MOCK_MODEL,
    collect_messages,
    mock_llm,
    text_msg,
    tool_call_msg,
)


def _fake_mcp_tool(
    name: str = "mcp_echo", description: str = "Echo input"
) -> mcp.types.Tool:
    """Build a minimal mcp.types.Tool for testing."""
    return mcp.types.Tool(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )


def _noop_transport_factory() -> contextlib.AbstractAsyncContextManager[Any]:
    """Dummy transport factory — never actually called in these tests."""
    raise NotImplementedError("should not be called")


# -- _mcp_tool_to_native produces a valid Tool ----------------------------


def test_mcp_tool_to_native_basic() -> None:
    """Converting an MCP tool to native produces a Tool with correct schema."""
    mcp_tool = _fake_mcp_tool(name="mcp_basic_test")
    native = _mcp_tool_to_native(
        mcp_tool, "test:key", _noop_transport_factory, None
    )

    assert native.name == "mcp_basic_test"
    assert _spec(native).description == "Echo input"


def test_mcp_tool_to_native_with_prefix() -> None:
    """Tool prefix is prepended to the name."""
    mcp_tool = _fake_mcp_tool(name="echo")
    native = _mcp_tool_to_native(
        mcp_tool, "test:key", _noop_transport_factory, "ctx7"
    )

    assert native.name == "ctx7_echo"


def test_mcp_tool_to_native_schema_preserved() -> None:
    """The inputSchema from the MCP tool is passed through as params."""
    mcp_tool = _fake_mcp_tool()
    native = _mcp_tool_to_native(
        mcp_tool, "test:key", _noop_transport_factory, None
    )

    assert _spec(native).params == mcp_tool.input_schema
    assert _spec(native).description == "Echo input"


async def test_get_http_tools_raises_installation_error_without_mcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import_module = importlib.import_module

    def fake_import_module(name: str, package: str | None = None) -> Any:
        if name == "mcp.client.streamable_http":
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    with pytest.raises(ai.InstallationError) as exc_info:
        await ai.mcp.get_http_tools("https://mcp.example.com/mcp")

    assert "ai[mcp]" in str(exc_info.value)


async def test_get_stdio_tools_initializes_pool_for_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stdio discovery works before Agent.run() and releases its pool."""
    mcp_tool = _fake_mcp_tool(name="stdio_echo")
    pools: list[dict[str, Any]] = []

    class FakeClient:
        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(tools=[mcp_tool])

    fake_client = FakeClient()

    async def fake_get_or_create_connection(
        key: str, transport_factory: Any
    ) -> FakeClient:
        pool = mcp_client._pool.get()
        assert pool is not None
        pools.append(pool)
        return fake_client

    monkeypatch.setattr(
        mcp_client, "_get_or_create_connection", fake_get_or_create_connection
    )

    tools = await ai.mcp.get_stdio_tools("local-mcp", tool_prefix="local")

    assert [tool.name for tool in tools] == ["local_stdio_echo"]
    assert len(pools) == 1
    assert mcp_client._pool.get() is None


# -- End-to-end: MCP tool executes through Agent default loop ---------------


async def test_mcp_tool_executes_through_agent() -> None:
    """MCP-style tool via _mcp_tool_to_native works with Agent."""
    call_log: list[dict[str, str]] = []

    async def fake_fn(**kwargs: str) -> str:
        call_log.append(kwargs)
        return f"echoed: {kwargs.get('text', '')}"

    # Build a tool the same way the MCP client does,
    # but with a fake fn so we don't need a real MCP server.
    mcp_tool = _fake_mcp_tool(name="mcp_e2e_echo")
    native = _mcp_tool_to_native(
        mcp_tool, "test:key", _noop_transport_factory, None
    )
    # Replace the executor (which would try to connect) with our fake.
    native = dataclasses.replace(native, fn=fake_fn)

    my_agent = ai.Agent(tools=[native])

    call1 = [
        tool_call_msg(
            tc_id="tc-mcp-1", name="mcp_e2e_echo", args='{"text": "hello"}'
        )
    ]
    call2 = [text_msg("Done.", id="msg-2")]
    llm = mock_llm([call1, call2])

    async with my_agent.run(
        MOCK_MODEL, [ai.user_message("echo hello")]
    ) as stream:
        msgs = await collect_messages(stream)

    # Tool was called with the right args.
    assert len(call_log) == 1
    assert call_log[0] == {"text": "hello"}

    # Tool result is visible in messages.
    tool_results = [m for m in msgs if m.role == "tool" and m.tool_results]
    assert len(tool_results) >= 1
    tr = tool_results[0].tool_results[0].result
    assert tr == "echoed: hello"

    # LLM was called twice (tool call + final text).
    assert llm.call_count == 2


def _spec(tool: ai.AgentTool) -> ai.tools.ToolSpec:
    spec = tool.tool.spec
    assert spec is not None
    return spec


class FakeSession:
    """Stands in for ``mcp.client.session.ClientSession``."""

    call_result: mcp.types.CallToolResult | None = None

    def __init__(self, read_stream: Any, write_stream: Any) -> None:
        pass

    async def __aenter__(self) -> FakeSession:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def initialize(self) -> None:
        await asyncio.sleep(0.01)

    async def list_tools(self) -> SimpleNamespace:
        tool = mcp.types.Tool(
            name="echo",
            description="Echo",
            input_schema={"type": "object", "properties": {}},
        )
        return SimpleNamespace(tools=[tool])

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> mcp.types.CallToolResult:
        assert self.call_result is not None
        return self.call_result


@pytest.fixture
def fake_session(monkeypatch: pytest.MonkeyPatch) -> type[FakeSession]:
    monkeypatch.setattr(mcp.client.session, "ClientSession", FakeSession)
    return FakeSession


def test_pool_lock_works_in_a_second_event_loop(
    monkeypatch: pytest.MonkeyPatch, fake_session: type[FakeSession]
) -> None:
    """Concurrent MCP connects must work in more than one event loop."""

    @contextlib.asynccontextmanager
    async def transport() -> AsyncIterator[tuple[None, None]]:
        await asyncio.sleep(0.01)
        yield None, None

    async def connect_two_servers() -> None:
        async with mcp_client.ensure_connection_pool():
            await asyncio.gather(
                mcp_client._get_or_create_connection("key:a", transport),
                mcp_client._get_or_create_connection("key:b", transport),
            )

    asyncio.run(connect_two_servers())
    asyncio.run(connect_two_servers())


async def test_concurrent_calls_share_one_connection(
    fake_session: type[FakeSession],
) -> None:
    started = 0

    @contextlib.asynccontextmanager
    async def transport() -> AsyncIterator[tuple[None, None]]:
        nonlocal started
        started += 1
        await asyncio.sleep(0.01)
        yield None, None

    async with mcp_client.ensure_connection_pool():
        first, second = await asyncio.gather(
            mcp_client._get_or_create_connection("key", transport),
            mcp_client._get_or_create_connection("key", transport),
        )
        assert first is second

    assert started == 1
    assert len(mcp_client._pool_locks) == 0


def test_pool_locks_release_closed_event_loops(
    fake_session: type[FakeSession],
) -> None:
    loops: list[weakref.ReferenceType[asyncio.AbstractEventLoop]] = []
    locks: list[weakref.ReferenceType[asyncio.Lock]] = []

    @contextlib.asynccontextmanager
    async def transport() -> AsyncIterator[tuple[None, None]]:
        loop = asyncio.get_running_loop()
        loops.append(weakref.ref(loop))
        locks.append(weakref.ref(mcp_client._pool_locks[loop]))
        await asyncio.sleep(0.01)
        yield None, None

    async def connect() -> None:
        async with mcp_client.ensure_connection_pool() as pool:
            await asyncio.gather(
                mcp_client._get_or_create_connection("first", transport),
                mcp_client._get_or_create_connection("second", transport),
            )
            assert len(pool) == 2
        assert not pool

    asyncio.run(connect())
    gc.collect()
    assert all(ref() is None for ref in loops + locks)
    assert len(mcp_client._pool_locks) == 0

    asyncio.run(connect())
    gc.collect()
    assert all(ref() is None for ref in loops + locks)
    assert len(mcp_client._pool_locks) == 0


# -- Connection keys include the full transport configuration ---------------


def _capture_keys(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Intercept connections and record the keys they are pooled under."""
    keys: list[str] = []

    class FakeClient:
        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(tools=[])

    async def fake_get_or_create_connection(
        key: str, transport_factory: Any
    ) -> FakeClient:
        keys.append(key)
        return FakeClient()

    monkeypatch.setattr(
        mcp_client, "_get_or_create_connection", fake_get_or_create_connection
    )
    return keys


async def test_stdio_connection_key_includes_env_and_cwd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same command with different env or cwd must not share a connection."""
    keys = _capture_keys(monkeypatch)

    await ai.mcp.get_stdio_tools("cmd", "serve")
    await ai.mcp.get_stdio_tools("cmd", "serve", env={"API_KEY": "one"})
    await ai.mcp.get_stdio_tools("cmd", "serve", env={"API_KEY": "two"})
    await ai.mcp.get_stdio_tools("cmd", "serve", cwd="/tmp/other")

    assert len(set(keys)) == 4

    # Same configuration, different dict ordering: one shared connection.
    keys.clear()
    await ai.mcp.get_stdio_tools("cmd", env={"A": "1", "B": "2"})
    await ai.mcp.get_stdio_tools("cmd", env={"B": "2", "A": "1"})

    assert len(set(keys)) == 1


async def test_http_connection_key_includes_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same URL with different credentials must not share a connection."""
    keys = _capture_keys(monkeypatch)

    await ai.mcp.get_http_tools("https://mcp.example.com/mcp")
    await ai.mcp.get_http_tools(
        "https://mcp.example.com/mcp",
        headers={"Authorization": "Bearer one"},
    )
    await ai.mcp.get_http_tools(
        "https://mcp.example.com/mcp",
        headers={"Authorization": "Bearer two"},
    )

    assert len(set(keys)) == 3

    # Same headers, different dict ordering: one shared connection.
    keys.clear()
    await ai.mcp.get_http_tools(
        "https://mcp.example.com/mcp", headers={"A": "1", "B": "2"}
    )
    await ai.mcp.get_http_tools(
        "https://mcp.example.com/mcp", headers={"B": "2", "A": "1"}
    )

    assert len(set(keys)) == 1
