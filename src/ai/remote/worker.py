"""Worker process for :mod:`ai.remote`.

``python -m ai.remote.worker`` runs a worker, and :class:`ai.remote.Runner`
talks to one.

The worker reads requests from stdin and writes replies to stdout. Each request
is a pickled ``(request_id, command)`` pair, with the command pickled
separately inside it, so a command that fails to unpickle can still be
answered. Commands:

* ``("init", main_path)`` loads ``main_path`` as the ``__main__`` module, so
  functions pickled by reference to ``__main__`` resolve.
* ``("run", func, args)`` calls ``func(*args)``. If that
  returns an awaitable, such as from a coroutine function, it runs as a task on
  the worker's event loop, concurrently with other requests.
* ``("iter", id, func, args)`` calls ``func(*args)`` and
  keeps the result, a sync or async generator or any iterable, under ``id``.
* ``("next", id)`` advances iterator ``id``, replying ``("yield", value)`` or,
  once it is exhausted, ``("done", return_value)``.
* ``("close", id)`` closes iterator ``id`` early.
* ``("stream", func, args, window)`` iterates over ``func(*args)`` without
  waiting to be asked, replying ``("yield", value)`` for each item and then
  ``("done", return_value)``, all under the one request id. Each item uses up
  a credit, of which there are ``window`` to start with; with none left, the
  iterator isn't advanced until more arrive. Cancelling the request closes the
  iterator.
* ``("credit", request_id, n)`` gives stream ``request_id`` ``n`` more credits.
* ``("cancel", request_id)`` cancels that request's task, if it is still
  running. Cancelled requests get no reply.

Sync functions run on the event loop's thread, so they run one at a time and
block other requests while they do. They also run in the worker's root
context, so context variables they set are seen by every later request; async
functions run in a copy of it.

Every other request but ``stream`` gets exactly one reply, the JSON
``[request_id, "ok", value]`` or ``[request_id, "err", error]``, where
``error`` has the exception's ``type``, ``message`` and ``traceback``. Replies
arrive as requests finish, in any order. Each is framed as an 8-byte big-endian
length followed by the JSON.

Replies are JSON and not pickles because the worker may be running code that
isn't trusted, and unpickling runs code. So results come back as plain JSON
data, to be validated into whatever type the caller expects, and an exception
comes back as a builtin exception of the same name if there is one and as a
``RemoteError`` otherwise.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import io
import os
import pickle
import runpy
import sys
import threading
import types
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Iterable,
    Iterator,
)
from typing import IO, Any

from . import _protocol


def _load_main(path: str) -> None:
    path = os.path.abspath(path)
    sys.path.insert(0, os.path.dirname(path))
    # Same approach as multiprocessing's spawn start method: run the script
    # under a name that skips its `if __name__ == "__main__"` block.
    main = types.ModuleType("__mp_main__")
    sys.modules["__main__"] = sys.modules["__mp_main__"] = main
    main.__dict__.update(runpy.run_path(path, run_name="__mp_main__"))


class _Server:
    """Handles requests on the worker's event loop."""

    def __init__(self, out: IO[bytes]) -> None:
        self._out = out
        self._tasks: dict[int, asyncio.Task[None]] = {}
        self._iterators: dict[
            int,
            tuple[
                Iterator[Any] | AsyncIterator[Any], contextvars.Context | None
            ],
        ] = {}
        self._credits: dict[int, _Credits] = {}
        self._advancing: dict[int, asyncio.Task[Any]] = {}
        self._shutting_down = False
        task = asyncio.current_task()
        assert task is not None
        self._root_context = task.get_context()

    def _write(self, data: bytes) -> None:
        self._out.write(data)
        self._out.flush()

    def _reply(self, request_id: int, status: str, value: Any) -> None:
        if self._shutting_down:
            return
        try:
            data = _protocol.encode_reply(request_id, status, value)
        except Exception as exc:
            data = _protocol.encode_reply(
                request_id, "err", _protocol.format_error(exc)
            )
        self._write(data)

    def start(self, request_id: int, payload: bytes) -> None:
        try:
            kind, value = self._handle(pickle.loads(payload))
        except Exception as exc:
            self._reply(request_id, "err", _protocol.format_error(exc))
            return
        match kind:
            case "value":
                self._reply(request_id, "ok", value)
            case "await":
                awaitable, context = value
                self._tasks[request_id] = asyncio.create_task(
                    self._finish(request_id, awaitable), context=context
                )
            case "stream":
                it, window = value
                credits = self._credits[request_id] = _Credits(window)
                self._tasks[request_id] = asyncio.create_task(
                    self._stream(request_id, it, credits)
                )

    async def _finish(self, request_id: int, awaitable: Awaitable[Any]) -> None:
        try:
            value = await awaitable
        except asyncio.CancelledError:
            self._reply(
                request_id,
                "err",
                _protocol.format_error(
                    RuntimeError("remote call was cancelled")
                ),
            )
        except Exception as exc:
            self._reply(request_id, "err", _protocol.format_error(exc))
        else:
            self._reply(request_id, "ok", value)
        finally:
            self._tasks.pop(request_id, None)

    async def _stream(
        self,
        request_id: int,
        it: Iterator[Any] | AsyncIterator[Any],
        credits: _Credits,
    ) -> None:
        try:
            try:
                await self._drain(request_id, it, credits)
            finally:
                if isinstance(it, AsyncIterator):
                    if (aclose := getattr(it, "aclose", None)) is not None:
                        await aclose()
                elif (close := getattr(it, "close", None)) is not None:
                    self._root_context.run(close)
        except asyncio.CancelledError:
            self._reply(
                request_id,
                "err",
                _protocol.format_error(
                    RuntimeError("remote call was cancelled")
                ),
            )
        except Exception as exc:
            self._reply(request_id, "err", _protocol.format_error(exc))
        else:
            self._reply(request_id, "ok", ("done", None))
        finally:
            self._tasks.pop(request_id, None)
            self._credits.pop(request_id, None)

    async def _drain(
        self,
        request_id: int,
        it: Iterator[Any] | AsyncIterator[Any],
        credits: _Credits,
    ) -> None:
        """Send each item of ``it``.

        Sync iterators advance in the root context, as in ``next``.  An
        item that fails to serialize raises, ending the stream.
        """
        while True:
            await credits.take()
            if isinstance(it, AsyncIterator):
                try:
                    item = await it.__anext__()
                except StopAsyncIteration:
                    return
            else:
                try:
                    item = self._root_context.run(next, it)
                except StopIteration:
                    return
            self._write(
                _protocol.encode_reply(request_id, "ok", ("yield", item))
            )
            await asyncio.sleep(0)

    async def shutdown(self) -> None:
        self._shutting_down = True
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _handle(self, command: tuple[Any, ...]) -> tuple[str, Any]:
        """Return what to do with ``command``.

        That's ``("value", value)`` to reply with, ``("await",
        (awaitable, context))`` to await and reply with, or ``("stream",
        (iterator, window))`` to stream.
        """
        match command:
            case ("init", path):
                _load_main(path)
                return "value", None
            case ("run", func, args):
                result = func(*args)
                if inspect.isawaitable(result):
                    return "await", (result, None)
                return "value", result
            case ("iter", iter_id, func, args):
                it = _as_iterator(func(*args))
                context = (
                    self._root_context.copy()
                    if isinstance(it, AsyncIterator)
                    else None
                )
                self._iterators[iter_id] = (it, context)
                return "value", None
            case ("stream", func, args, window):
                return "stream", (_as_iterator(func(*args)), window)
            case ("credit", target, n):
                if credits := self._credits.get(target):
                    credits.add(n)
                return "value", None
            case ("next", iter_id):
                it, context = self._iterators[iter_id]
                if isinstance(it, AsyncIterator):
                    return "await", (self._anext(iter_id, it), context)
                return "value", self._next(iter_id, it)
            case ("close", iter_id):
                closing, context = self._iterators.pop(iter_id, (None, None))
                if hasattr(closing, "aclose"):
                    return "await", (self._aclose(iter_id, closing), context)
                if (close := getattr(closing, "close", None)) is not None:
                    close()
                return "value", None
            case ("cancel", target):
                if task := self._tasks.get(target):
                    task.cancel()
                return "value", None
            case _:
                raise ValueError(f"unknown command: {command!r}")

    def _next(self, iter_id: int, it: Iterator[Any]) -> tuple[str, Any]:
        try:
            return "yield", next(it)
        except StopIteration:
            del self._iterators[iter_id]
            return "done", None
        except BaseException:
            del self._iterators[iter_id]
            raise

    async def _anext(
        self, iter_id: int, it: AsyncIterator[Any]
    ) -> tuple[str, Any]:
        task = asyncio.current_task()
        assert task is not None
        self._advancing[iter_id] = task
        try:
            return "yield", await it.__anext__()
        except StopAsyncIteration:
            del self._iterators[iter_id]
            return "done", None
        except BaseException:
            self._iterators.pop(iter_id, None)
            raise
        finally:
            del self._advancing[iter_id]

    async def _aclose(self, iter_id: int, it: Any) -> None:
        # A cancelled __anext__ may still be cleaning up, and aclose()
        # raises while it runs.
        if advancing := self._advancing.get(iter_id):
            await asyncio.wait([advancing])
        await it.aclose()


class _Credits:
    """How many more items a stream may send."""

    def __init__(self, n: int) -> None:
        self._n = n
        self._added = asyncio.Event()

    def add(self, n: int) -> None:
        self._n += n
        self._added.set()

    async def take(self) -> None:
        while self._n == 0:
            self._added.clear()
            await self._added.wait()
        self._n -= 1


def _as_iterator(
    iterable: Iterable[Any] | AsyncIterable[Any],
) -> Iterator[Any] | AsyncIterator[Any]:
    if isinstance(iterable, AsyncIterable):
        return aiter(iterable)
    return iter(iterable)


async def _serve(stdin: IO[bytes], out: IO[bytes]) -> None:
    loop = asyncio.get_running_loop()
    requests: asyncio.Queue[tuple[int, bytes] | None] = asyncio.Queue()

    def read_requests() -> None:
        while True:
            try:
                request = pickle.load(stdin)
            except Exception:
                request = None
            loop.call_soon_threadsafe(requests.put_nowait, request)
            if request is None:
                return

    threading.Thread(target=read_requests, daemon=True).start()
    server = _Server(out)
    while (request := await requests.get()) is not None:
        server.start(*request)
    await server.shutdown()


def main() -> None:
    """Run a worker on this process's stdin and stdout."""
    stdin = sys.stdin.buffer
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    # Anything the called functions print goes to stderr, keeping stdout
    # for replies.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    asyncio.run(_serve(stdin, out))


if __name__ == "__main__":
    main()
