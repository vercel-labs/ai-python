"""Run functions in a local worker subprocess."""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING

import anyio

from .. import _protocol, _runner, _util

if TYPE_CHECKING:
    from anyio.abc import ByteReceiveStream, ByteSendStream, Process

__all__ = ["LocalRunner"]


class LocalRunner(_runner.Runner):
    """A runner backed by a worker subprocess on this machine.

    ``main_path`` defaults to this process's ``__main__``.
    """

    def __init__(
        self,
        main_path: str | None = None,
        *,
        python: str = sys.executable,
        max_reply_bytes: int = _runner.DEFAULT_MAX_REPLY_BYTES,
        max_buffered_bytes: int = _runner.DEFAULT_MAX_BUFFERED_BYTES,
    ) -> None:
        if main_path is None:
            main_path = getattr(sys.modules["__main__"], "__file__", None)
        super().__init__(
            main_path,
            max_reply_bytes=max_reply_bytes,
            max_buffered_bytes=max_buffered_bytes,
        )
        self._python = python
        self._proc: Process | None = None

    @asynccontextmanager
    async def connect(
        self,
    ) -> AsyncIterator[tuple[ByteSendStream, ByteReceiveStream]]:
        """Start the worker subprocess, yield its pipes, and stop it on exit."""
        async with await anyio.open_process(
            [self._python, "-m", _protocol.WORKER_MODULE], stderr=None
        ) as proc:
            assert proc.stdin is not None and proc.stdout is not None
            self._proc = proc
            stdin, stdout = proc.stdin, proc.stdout

            async def stop() -> None:
                await stdin.aclose()
                with anyio.move_on_after(_runner._CLOSE_TIMEOUT):
                    await proc.wait()

            async def kill() -> None:
                proc.kill()
                # asyncio doesn't count the process as exited until its pipes
                # have closed, and one with unread output never does.
                with suppress(
                    anyio.BrokenResourceError, anyio.ClosedResourceError
                ):
                    async for _ in stdout:
                        pass

            try:
                yield stdin, stdout
                await _util.protected(stop())
            finally:
                if proc.returncode is None:
                    await _util.protected(kill())

    async def exit_message(self) -> str:
        if self._proc is None:
            return await super().exit_message()
        return f"worker exited with {await self._proc.wait()}"
