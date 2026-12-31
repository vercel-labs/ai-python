"""MCP client: tool conversion, end-to-end execution."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import gc
import importlib
import json
import pathlib
import weakref
from collections.abc import AsyncIterator
from functools import partial
from types import SimpleNamespace
from typing import Any

import httpx2 as httpx
import mcp.client.session
import mcp.client.stdio
import mcp.client.streamable_http
import mcp.server.mcpserver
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


# -- Pool isolation by full transport configuration -------------------------


async def test_other_credentials_get_own_connection_in_one_run(
    monkeypatch: pytest.MonkeyPatch, fake_session: type[FakeSession]
) -> None:
    """One run: same server, other credentials, other connection."""
    started: list[object] = []

    @contextlib.asynccontextmanager
    async def stdio_client(params: Any) -> AsyncIterator[tuple[None, None]]:
        started.append((params.env, params.cwd))
        yield None, None

    @contextlib.asynccontextmanager
    async def http_client(
        url: str, http_client: Any
    ) -> AsyncIterator[tuple[None, None]]:
        started.append(http_client.headers["authorization"])
        yield None, None

    monkeypatch.setattr(mcp.client.stdio, "stdio_client", stdio_client)
    monkeypatch.setattr(
        mcp.client.streamable_http, "streamable_http_client", http_client
    )

    async with mcp_client.ensure_connection_pool() as pool:
        for env, headers in [
            ({"API_KEY": "one"}, {"Authorization": "one"}),
            ({"API_KEY": "two", "X": "1"}, {"Authorization": "two", "X": "1"}),
            ({"X": "1", "API_KEY": "two"}, {"X": "1", "Authorization": "two"}),
        ]:
            await ai.mcp.get_stdio_tools("cmd", env=env)
            await ai.mcp.get_http_tools(
                "https://mcp.example.com/mcp", headers=headers
            )
        await ai.mcp.get_stdio_tools("cmd")
        path: Any = pathlib.Path("/tmp")
        await ai.mcp.get_stdio_tools("cmd", cwd=path)
        assert all(
            secret not in pool_key
            for pool_key in pool
            for secret in ("one", "two")
        )

    assert started == [
        ({"API_KEY": "one"}, None),
        "one",
        ({"API_KEY": "two", "X": "1"}, None),
        "two",
        (None, None),
        (None, pathlib.Path("/tmp")),
    ]


@pytest.mark.parametrize("async_provider", [False, True])
async def test_http_headers_refresh_on_each_request(
    monkeypatch: pytest.MonkeyPatch, async_provider: bool
) -> None:
    server = mcp.server.mcpserver.MCPServer[None]("echo")

    @server.tool()
    def echo(value: str) -> str:
        return value

    app = server.streamable_http_app(json_response=True, stateless_http=True)
    token = contextvars.ContextVar("token", default="initial")
    requests: list[tuple[str, str | None]] = []

    class Transport(httpx.ASGITransport):
        async def handle_async_request(
            self, request: httpx.Request
        ) -> httpx.Response:
            if request.method == "POST":
                requests.append(
                    (
                        json.loads(request.content)["method"],
                        request.headers.get("Authorization"),
                    )
                )
            return await super().handle_async_request(request)

    def headers() -> dict[str, str]:
        return {"Authorization": f"Bearer {token.get()}"}

    async def async_headers() -> dict[str, str]:
        return headers()

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        partial(httpx.AsyncClient, transport=Transport(app)),
    )
    async with (
        app.router.lifespan_context(app),
        mcp_client.ensure_connection_pool(),
    ):
        (tool,) = await ai.mcp.get_http_tools(
            "http://127.0.0.1:8000/mcp",
            headers=async_headers if async_provider else headers,
        )
        for value in ("first", "second"):
            token.set(value)
            await tool.fn(value=value)

    assert requests.count(("initialize", "Bearer initial")) == 1
    assert ("tools/list", "Bearer initial") in requests
    assert [
        credential for method, credential in requests if method == "tools/call"
    ] == [
        "Bearer first",
        "Bearer second",
    ]
