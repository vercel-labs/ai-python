"""Client side of :mod:`ai.remote`: :class:`Runner`."""

from __future__ import annotations

import dataclasses
import itertools
import json
import pickle
import types
from collections.abc import (
    AsyncIterable,
    Callable,
    Iterable,
)
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    suppress,
)
from typing import TYPE_CHECKING, Any, Protocol, Self

import anyio
from anyio.streams.buffered import BufferedByteReceiveStream

from . import _protocol
from ._util import protected

if TYPE_CHECKING:
    from anyio.abc import ByteReceiveStream, ByteSendStream
    from anyio.streams.memory import (
        MemoryObjectReceiveStream,
        MemoryObjectSendStream,
    )

DEFAULT_WINDOW = 256
DEFAULT_MAX_REPLY_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_BUFFERED_BYTES = DEFAULT_MAX_REPLY_BYTES
_CLOSE_TIMEOUT = 20.0

type _Reply = tuple[int, tuple[str, Any]] | BaseException


@dataclasses.dataclass
class _Stream:
    send: MemoryObjectSendStream[_Reply]
    buffered_bytes: int = 0
    error: BaseException | None = None


class _Pending:
    def __init__(self) -> None:
        self.done = anyio.Event()
        self.reply: tuple[str, Any] | None = None
        self.error: BaseException | None = None


class Process(Protocol):
    """A running runner process: its stdin, its stdout, and how it ended.

    ``Runner`` takes an async context manager that starts one and, on
    exit, stops it.
    """

    @property
    def stdin(self) -> ByteSendStream: ...

    @property
    def stdout(self) -> ByteReceiveStream: ...

    async def exit_message(self) -> str:
        """Describe how the process ended, once its output has closed."""
        ...


class Runner:
    """A connection to a runner, used as an async context manager.

    ``process`` starts the runner process on entry and stops it on exit.
    ``main_path``, if given, is loaded as the runner's ``__main__``.
    Calls can be made concurrently from several tasks; each waits only for its
    own reply.
    """

    def __init__(
        self,
        process: AbstractAsyncContextManager[Process],
        main_path: str | None = None,
        *,
        max_reply_bytes: int = DEFAULT_MAX_REPLY_BYTES,
        max_buffered_bytes: int = DEFAULT_MAX_BUFFERED_BYTES,
    ) -> None:
        self._process_cm = process
        self._main_path = main_path
        self._max_reply_bytes = max_reply_bytes
        self._max_buffered_bytes = max_buffered_bytes
        self._buffered_bytes = 0
        self._iter_ids = itertools.count()
        self._request_ids = itertools.count()
        self._pending: dict[int, _Pending] = {}
        self._streams: dict[int, _Stream] = {}
        self._closed = False
        self._read_error: Exception | None = None
        # Commands from RemoteIterator.__del__, sent with the next request.
        self._abandoned: list[tuple[Any, ...]] = []

    async def __aenter__(self) -> Self:
        async with AsyncExitStack() as stack:
            self._process = await stack.enter_async_context(self._process_cm)
            await self._start()
            stack.push_async_callback(self._stop)
            self._exit_stack = stack.pop_all()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> bool | None:
        return await self._exit_stack.__aexit__(exc_type, exc, tb)

    async def _start(self) -> None:
        """Start reading replies, then send ``init``."""
        self._stdin = self._process.stdin
        self._stdout = BufferedByteReceiveStream(self._process.stdout)
        self._send_lock = anyio.Lock()
        self._reader_scope = anyio.CancelScope()
        self._task_group = anyio.create_task_group()
        await self._task_group.__aenter__()
        self._task_group.start_soon(self._read_replies)
        try:
            if self._main_path is not None:
                await self._call(("init", self._main_path))
        except BaseException:
            await self._stop()
            raise

    async def _stop(self) -> None:
        self._reader_scope.cancel()
        await self._task_group.__aexit__(None, None, None)

    async def _closed_error(self) -> Exception:
        return self._read_error or EOFError(await self._process.exit_message())

    async def _read_replies(self) -> None:
        with self._reader_scope:
            await self._read_replies_until_closed()

    async def _read_replies_until_closed(self) -> None:
        try:
            while True:
                (size,) = _protocol.LENGTH.unpack(
                    await self._stdout.receive_exactly(_protocol.LENGTH.size)
                )
                if size > self._max_reply_bytes:
                    raise ValueError(
                        f"runner sent a {size}-byte reply; the limit is "
                        f"{self._max_reply_bytes}"
                    )
                request_id, status, value = json.loads(
                    await self._stdout.receive_exactly(size)
                )
                if pending := self._pending.get(request_id):
                    pending.reply = status, value
                    pending.done.set()
                elif stream := self._streams.get(request_id):
                    is_terminal = status == "err" or (
                        status == "ok"
                        and isinstance(value, list)
                        and len(value) == 2
                        and value[0] == "done"
                    )
                    item_size = 0 if is_terminal else size
                    if (
                        item_size
                        and self._buffered_bytes > 0
                        and self._buffered_bytes + item_size
                        > self._max_buffered_bytes
                    ):
                        del self._streams[request_id]
                        stream.error = RuntimeError(
                            "runner buffered more than "
                            f"{self._max_buffered_bytes} bytes"
                        )
                        stream.send.close()
                        self._abandoned.append(("cancel", request_id))
                        continue
                    try:
                        stream.send.send_nowait((item_size, (status, value)))
                    except anyio.WouldBlock:
                        # More than it had credit for; the iterator raises
                        # once it finds the stream closed.
                        del self._streams[request_id]
                        stream.send.close()
                        self._abandoned.append(("cancel", request_id))
                    else:
                        if item_size:
                            stream.buffered_bytes += item_size
                            self._buffered_bytes += item_size
                        if is_terminal:
                            del self._streams[request_id]
        except (
            anyio.EndOfStream,
            anyio.IncompleteRead,
            anyio.BrokenResourceError,
        ):
            pass
        except Exception as exc:
            self._read_error = exc
        self._closed = True
        if self._pending or self._streams:
            error = await self._closed_error()
            for pending in self._pending.values():
                pending.error = error
                pending.done.set()
            for stream in self._streams.values():
                try:
                    stream.send.send_nowait(error)
                except anyio.WouldBlock:
                    stream.error = error
                    stream.send.close()

    async def _send(self, request_id: int, command: tuple[Any, ...]) -> None:
        data = pickle.dumps((request_id, pickle.dumps(command)))
        async with self._send_lock:
            # Nothing waits for the replies to abandoned commands, so the
            # reader drops them.
            closes = []
            while self._abandoned:
                close = self._abandoned.pop()
                closes.append(
                    pickle.dumps((next(self._request_ids), pickle.dumps(close)))
                )
            # A send interrupted partway would leave half a request in the
            # stream.

            # XXX: but is this actually quite what we want?? We might
            # still want some kind of timeout... Hm.
            await protected(self._stdin.send(b"".join(closes) + data))

    async def _call(self, command: tuple[Any, ...]) -> Any:
        if self._closed:
            raise await self._closed_error()
        request_id = next(self._request_ids)
        pending = self._pending[request_id] = _Pending()
        try:
            await self._send(request_id, command)
            await pending.done.wait()
        except anyio.get_cancelled_exc_class():
            if not pending.done.is_set() and not self._closed:
                # We are already cancelled, and taking the send lock is an
                # anyio checkpoint, so the whole send has to be protected.
                await protected(
                    self._send(next(self._request_ids), ("cancel", request_id))
                )
            raise
        finally:
            del self._pending[request_id]
        if pending.error is not None:
            raise pending.error
        assert pending.reply is not None
        return _protocol.unwrap_reply(pending.reply)

    async def _open_stream(
        self, command: tuple[Any, ...], window: int
    ) -> tuple[int, _Stream, MemoryObjectReceiveStream[_Reply]]:
        """Send ``command`` and return its id and a stream of its replies.

        The stream also gets the error if the runner goes away.  Each
        reply is buffered until it is received, so the command should
        limit how many it gets.
        """
        if self._closed:
            raise await self._closed_error()
        request_id = next(self._request_ids)
        # Room for a window of items, the reply that ends the stream, and
        # an error from here; a runner that fills it has ignored its credit.
        send, receive = anyio.create_memory_object_stream[_Reply](window + 2)
        stream = _Stream(send)
        self._streams[request_id] = stream
        try:
            await self._send(request_id, command)
        except BaseException:
            await self._close_stream(request_id, stream, cancel=False)
            receive.close()
            raise
        return request_id, stream, receive

    def _release_stream(self, stream: _Stream) -> None:
        if stream.buffered_bytes:
            self._buffered_bytes -= stream.buffered_bytes
            stream.buffered_bytes = 0

    async def _close_stream(
        self, request_id: int, stream: _Stream, *, cancel: bool
    ) -> None:
        """Stop taking replies to ``request_id``, cancelling it if asked."""
        self._release_stream(stream)
        popped = self._streams.pop(request_id, None)
        if popped is None:
            return
        popped.send.close()
        if cancel and not self._closed:
            await protected(
                self._send(next(self._request_ids), ("cancel", request_id))
            )

    async def run[*Ts](self, func: Callable[[*Ts], object], *args: *Ts) -> Any:
        """Call ``func(*args)`` remotely and return its result, as JSON data."""
        return await self._call(("run", func, args))

    def iterate[*Ts](
        self,
        func: Callable[[*Ts], Iterable[object] | AsyncIterable[object]],
        *args: *Ts,
        free_running: bool = False,
        window: int = DEFAULT_WINDOW,
    ) -> RemoteIterator:
        """Iterate remotely over ``func(*args)``, an item per trip.

        Items come back as JSON data.

        With ``free_running``, the runner advances the iterator without
        waiting to be asked and sends each item as it comes, saving a
        round trip per item.  Up to ``window`` items not yet taken are
        buffered here; with that many, the runner waits.  Credit for
        more goes back once half the window has been taken, so a window
        that covers a round trip's worth of items never stalls.

        Use ``async with`` to close the remote iterator if you stop early;
        otherwise it stays open in the runner until the runner exits.
        """
        if window < 1:
            raise ValueError(f"window must be at least 1, not {window}")
        return RemoteIterator(
            self, func, args, free_running=free_running, window=window
        )


class RemoteIterator:
    """An async iterator over a sync or async iterable in a runner."""

    def __init__(
        self,
        runner: Runner,
        func: Callable[..., Iterable[object] | AsyncIterable[object]],
        args: tuple[Any, ...],
        *,
        free_running: bool = False,
        window: int = DEFAULT_WINDOW,
    ) -> None:
        self._runner = runner
        self._call_args = (func, args)
        self._free_running = free_running
        self._window = window
        self._taken = 0
        self._id = next(runner._iter_ids)
        self._request_id = -1
        self._stream: _Stream | None = None
        self._replies: MemoryObjectReceiveStream[_Reply] | None
        self._replies = None
        self._started = False
        self._finished = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> Any:
        if self._finished:
            raise StopAsyncIteration
        try:
            if self._free_running:
                kind, value = await self._next_streamed()
            else:
                kind, value = await self._next_stepped()
        except BaseException:
            with suppress(TimeoutError):
                await self.aclose()
            raise
        if kind == "done":
            self._finished = True
            raise StopAsyncIteration
        return value

    async def _next_stepped(self) -> tuple[str, Any]:
        if not self._started:
            self._started = True
            await self._runner._call(("iter", self._id, *self._call_args))
        kind, value = await self._runner._call(("next", self._id))
        return kind, value

    async def _next_streamed(self) -> tuple[str, Any]:
        if not self._started:
            self._started = True
            (
                self._request_id,
                self._stream,
                self._replies,
            ) = await self._runner._open_stream(
                ("stream", *self._call_args, self._window), self._window
            )
        assert self._replies is not None and self._stream is not None
        # Credit is sent here, not as an item is returned, so that a failed
        # send can't lose an item already received.
        if self._taken >= max(1, self._window // 2):
            credit = ("credit", self._request_id, self._taken)
            self._taken = 0
            await protected(
                self._runner._send(next(self._runner._request_ids), credit)
            )
        ended = False
        try:
            try:
                item = await self._replies.receive()
            except anyio.EndOfStream:
                ended = True
                if self._stream.error is not None:
                    raise self._stream.error from None
                raise RuntimeError("runner sent more than its credit") from None
            if isinstance(item, BaseException):
                ended = True
                raise item
            item_size, reply = item
            if item_size:
                self._stream.buffered_bytes -= item_size
                self._runner._buffered_bytes -= item_size
            ended = reply[0] == "err"
            kind, value = _protocol.unwrap_reply(reply)
            ended = kind == "done"
            if kind == "yield":
                self._taken += 1
            return kind, value
        finally:
            if ended:
                await self._end_stream(cancel=False)

    async def _end_stream(self, *, cancel: bool) -> None:
        if self._replies is not None and self._stream is not None:
            self._replies.close()
            await self._runner._close_stream(
                self._request_id, self._stream, cancel=cancel
            )

    async def aclose(self) -> None:
        if self._started and not self._finished:
            self._finished = True
            if self._free_running:
                await self._end_stream(cancel=True)
            elif not self._runner._closed:

                async def close() -> None:
                    with anyio.fail_after(_CLOSE_TIMEOUT):
                        await self._runner._call(("close", self._id))

                await protected(close())
        self._finished = True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    def __del__(self) -> None:
        if not self._started or self._finished:
            return
        if not self._free_running:
            self._runner._abandoned.append(("close", self._id))
        else:
            if self._stream is not None:
                self._runner._release_stream(self._stream)
            if stream := self._runner._streams.pop(self._request_id, None):
                stream.send.close()
                self._runner._abandoned.append(("cancel", self._request_id))
        if self._replies is not None:
            self._replies.close()
