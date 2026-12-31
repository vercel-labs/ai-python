from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import hashlib
import importlib
import json
import weakref
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import httpx2
    import mcp.client.session
    import mcp.types

from ... import errors, types
from ..agent import AgentTool, Tool

__all__ = [
    "close_connections",
    "get_http_tools",
    "get_stdio_tools",
]


@dataclasses.dataclass
class _Connection:
    """Internal connection state - never exposed to users."""

    client: mcp.client.session.ClientSession
    exit_stack: contextlib.AsyncExitStack


# Connection pool stored in contextvar, scoped to Agent.run()
_pool: contextvars.ContextVar[dict[str, _Connection] | None] = (
    contextvars.ContextVar("mcp_connections", default=None)
)

# Active operations hold each lock alive. Weak values release idle locks
# and their event loops, including when a contended lock binds to its loop.
_pool_locks: weakref.WeakValueDictionary[
    asyncio.AbstractEventLoop, asyncio.Lock
] = weakref.WeakValueDictionary()


def _import_mcp_module(module_name: str) -> Any:
    """Import an MCP module or raise the public optional dependency error."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        root_module = module_name.partition(".")[0]
        if exc.name not in {module_name, root_module}:
            raise
        raise errors.InstallationError(
            "could not import `mcp`, which is required to use MCP tools, "
            'you can install it with `pip install "ai[mcp]"` or '
            '`uv add "ai[mcp]"`'
        ) from exc


@contextlib.asynccontextmanager
async def ensure_connection_pool() -> AsyncIterator[dict[str, _Connection]]:
    pool = orig_pool = _pool.get()
    if pool is None:
        pool = {}
        _pool.set(pool)
    try:
        yield pool
    finally:
        if orig_pool is None:
            await close_connections()
        _pool.set(orig_pool)


async def _get_or_create_connection(
    key: str,
    transport_factory: Callable[
        [], contextlib.AbstractAsyncContextManager[Any]
    ],
) -> mcp.client.session.ClientSession:
    """Get an existing connection or create a new one."""
    mcp_session = _import_mcp_module("mcp.client.session")
    client_session = cast(
        "type[mcp.client.session.ClientSession]", mcp_session.ClientSession
    )

    pool = _pool.get()

    if pool is None:
        raise RuntimeError(
            "MCP tools must be used inside agent.run(). "
            "The connection pool is not initialized."
        )

    lock = _pool_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())
    async with lock:
        if key in pool:
            return pool[key].client

        exit_stack = contextlib.AsyncExitStack()

        try:
            streams = await exit_stack.enter_async_context(transport_factory())
            read_stream, write_stream = streams[0], streams[1]

            client = client_session(
                read_stream=read_stream,
                write_stream=write_stream,
            )
            await exit_stack.enter_async_context(client)
            await client.initialize()

            pool[key] = _Connection(client=client, exit_stack=exit_stack)
            return client

        except BaseException:
            await exit_stack.aclose()
            raise


def _make_tool_fn(
    connection_key: str,
    tool_name: str,
    transport_factory: Callable[
        [], contextlib.AbstractAsyncContextManager[Any]
    ],
) -> Callable[..., Awaitable[Any]]:
    """Create a tool function that manages its own connection."""

    async def call_tool(**kwargs: Any) -> Any:
        mcp_types = _import_mcp_module("mcp.types")
        text_content = cast(
            "type[mcp.types.TextContent]", mcp_types.TextContent
        )

        client = await _get_or_create_connection(
            connection_key, transport_factory
        )
        try:
            result = await asyncio.wait_for(
                client.call_tool(tool_name, kwargs),
                timeout=30.0,
            )
        except TimeoutError as e:
            raise RuntimeError(
                f"MCP tool call timed out after 30 seconds: {tool_name}"
            ) from e

        if result.is_error:
            error_text = " ".join(
                part.text
                for part in result.content
                if isinstance(part, text_content)
            )
            raise RuntimeError(
                f"MCP tool error: {error_text or 'Unknown error'}"
            )

        if result.structured_content is not None:
            return result.structured_content

        for part in result.content:
            if isinstance(part, text_content):
                text = part.text
                if text.startswith(("{", "[")):
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        pass
                return text

        return result.content

    return call_tool


async def get_stdio_tools(
    command: str,
    *args: str,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    tool_prefix: str | None = None,
) -> list[AgentTool]:
    """Get tools from an MCP server running as a subprocess.

    Connection is managed automatically - created on first use, cleaned up
    when the agent run finishes.

    Args:
        command: The command to run (e.g., "npx", "python").
        *args: Arguments to pass to the command.
        env: Environment variables for the subprocess.
        cwd: Working directory for the subprocess.
        tool_prefix: Optional prefix to add to all tool names.

    Returns:
        List of AgentTool objects that can be passed to an agent.

    Example::

        tools = await ai.mcp.get_stdio_tools(
            "npx", "-y", "@anthropic/mcp-server-filesystem", "/tmp"
        )

    """
    mcp_stdio = _import_mcp_module("mcp.client.stdio")

    # Digest keeps env secrets out of the key; default=str allows a Path cwd.
    config = json.dumps([command, args, env, cwd], sort_keys=True, default=str)
    connection_key = f"stdio:{hashlib.sha256(config.encode()).hexdigest()}"

    def transport_factory() -> contextlib.AbstractAsyncContextManager[Any]:
        return cast(
            "contextlib.AbstractAsyncContextManager[Any]",
            mcp_stdio.stdio_client(
                mcp_stdio.StdioServerParameters(
                    command=command,
                    args=list(args),
                    env=env,
                    cwd=cwd,
                )
            ),
        )

    async with ensure_connection_pool():
        client = await _get_or_create_connection(
            connection_key, transport_factory
        )
        result = await client.list_tools()

    return [
        _mcp_tool_to_native(
            mcp_tool, connection_key, transport_factory, tool_prefix
        )
        for mcp_tool in result.tools
    ]


async def get_http_tools(
    url: str,
    *,
    headers: dict[str, str]
    | Callable[[], Mapping[str, str] | Awaitable[Mapping[str, str]]]
    | None = None,
    tool_prefix: str | None = None,
) -> list[AgentTool]:
    """Get tools from an MCP server over HTTP (Streamable HTTP transport).

    Connection is managed automatically - created on first use, cleaned up
    when the agent run finishes.

    Args:
        url: The URL of the MCP server endpoint.
        headers: Static HTTP headers or a sync or async callback evaluated for
            each request. Use separate callbacks for distinct principals when
            the server binds sessions to credentials.
        tool_prefix: Optional prefix to add to all tool names.

    Returns:
        List of AgentTool objects that can be passed to an agent.

    Example::

        tools = await ai.mcp.get_http_tools(
            "http://localhost:3000/mcp",
            headers={"Authorization": "Bearer xxx"}
        )

    """
    import httpx2 as httpx  # noqa: PLC0415

    mcp_http = _import_mcp_module("mcp.client.streamable_http")

    if headers is None or isinstance(headers, dict):
        config = json.dumps([url, headers], sort_keys=True)
    else:
        config = json.dumps([url, id(headers)])
    connection_key = f"http:{hashlib.sha256(config.encode()).hexdigest()}"

    @contextlib.asynccontextmanager
    async def transport_factory() -> AsyncIterator[Any]:
        async with contextlib.AsyncExitStack() as stack:
            http_client = None
            if isinstance(headers, dict):
                if headers:
                    http_client = await stack.enter_async_context(
                        httpx.AsyncClient(headers=dict(headers))
                    )
            elif headers is not None:

                async def add_headers(request: httpx2.Request) -> None:
                    values = headers()
                    if not isinstance(values, Mapping):
                        values = await values
                    request.headers.update(dict(values))

                http_client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        timeout=httpx.Timeout(30.0, read=300.0),
                        event_hooks={"request": [add_headers]},
                    )
                )
            yield await stack.enter_async_context(
                mcp_http.streamable_http_client(
                    url=url, http_client=http_client
                )
            )

    async with ensure_connection_pool():
        client = await _get_or_create_connection(
            connection_key, transport_factory
        )
        result = await client.list_tools()

    return [
        _mcp_tool_to_native(
            mcp_tool, connection_key, transport_factory, tool_prefix
        )
        for mcp_tool in result.tools
    ]


def _mcp_tool_to_native(
    mcp_tool: mcp.types.Tool,
    connection_key: str,
    transport_factory: Callable[
        [], contextlib.AbstractAsyncContextManager[Any]
    ],
    tool_prefix: str | None,
) -> AgentTool:
    """Convert an MCP tool to a native AgentTool.

    ``mcp_tool`` is typed as :class:`mcp.types.Tool` for static analysis;
    the actual ``mcp.types`` import is deferred to the calling function.
    """
    name = mcp_tool.name
    if tool_prefix:
        name = f"{tool_prefix}_{name}"

    tool = Tool(
        kind="function",
        name=name,
        spec=types.tools.ToolSpec(
            description=mcp_tool.description or "",
            params=mcp_tool.input_schema,
        ),
    )

    return AgentTool(
        tool=tool,
        fn=_make_tool_fn(connection_key, mcp_tool.name, transport_factory),
    )


async def close_connections() -> None:
    """Close all MCP connections in the current context.

    Called automatically at the end of an agent run, but can also be
    called manually for explicit cleanup.
    """
    pool = _pool.get()
    if pool is None:
        return

    lock = _pool_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())
    async with lock:
        if not pool:
            return

        for conn in pool.values():
            await _close_connection_safely(conn)

        pool.clear()


async def _close_connection_safely(conn: _Connection) -> None:
    """Close a connection, suppressing any errors."""
    with contextlib.suppress(Exception):
        await conn.exit_stack.aclose()
