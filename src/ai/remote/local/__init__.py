"""Run functions in a local runner subprocess."""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING

import anyio
import anyio.abc

from .. import _protocol, _runner
from .._runner import Process, Runner
from .._util import protected

if TYPE_CHECKING:
    from anyio.abc import ByteReceiveStream, ByteSendStream


@dataclasses.dataclass
class _LocalProcess:
    stdin: ByteSendStream
    stdout: ByteReceiveStream
    proc: anyio.abc.Process

    async def exit_message(self) -> str:
        return f"runner exited with {await self.proc.wait()}"


@asynccontextmanager
async def local_process(
    python: str = sys.executable,
) -> AsyncIterator[Process]:
    """Start a runner subprocess on this machine."""
    async with await anyio.open_process(
        [python, "-m", _protocol.WORKER_MODULE], stderr=None
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        stdin, stdout = proc.stdin, proc.stdout

        async def stop() -> None:
            await stdin.aclose()
            with anyio.move_on_after(_runner._CLOSE_TIMEOUT):
                await proc.wait()

        async def kill() -> None:
            proc.kill()
            # asyncio doesn't count the process as exited until its pipes
            # have closed, and one with unread output never does.
            with suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
                async for _ in stdout:
                    pass

        try:
            yield _LocalProcess(stdin, stdout, proc)
            await protected(stop())
        finally:
            if proc.returncode is None:
                await protected(kill())


def local_runner(
    main_path: str | None = None,
    *,
    python: str = sys.executable,
    max_reply_bytes: int = _runner.DEFAULT_MAX_REPLY_BYTES,
    max_buffered_bytes: int = _runner.DEFAULT_MAX_BUFFERED_BYTES,
) -> Runner:
    """Make a runner subprocess on this machine.

    ``main_path`` defaults to this process's ``__main__``.
    """
    if main_path is None:
        main_path = getattr(sys.modules["__main__"], "__file__", None)
    return Runner(
        local_process(python),
        main_path,
        max_reply_bytes=max_reply_bytes,
        max_buffered_bytes=max_buffered_bytes,
    )
