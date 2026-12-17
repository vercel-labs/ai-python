from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import gc
import subprocess
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Generator
from typing import TYPE_CHECKING, cast

import anyio
import pydantic
import pytest

from ai import remote
from ai.remote import _protocol, _runner

if TYPE_CHECKING:
    from anyio.abc import ByteReceiveStream, ByteSendStream

# Worker-side state, read back with ``w.run``.
_produced = [0]
_closed: list[str] = []
_gate = asyncio.Event()
_ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "remote_test_ctx", default="unset"
)


def gen(n: int, step: int = 1) -> Generator[int, None, str]:
    yield from range(0, n, step)
    return "rv"  # noqa: B901


async def agen(n: int, delay: float = 0.0) -> AsyncGenerator[int]:
    for i in range(n):
        await asyncio.sleep(delay)
        yield i


def boom() -> Generator[int]:
    yield 1
    raise ValueError("boom")


def endless() -> Generator[int]:
    try:
        i = 0
        while True:
            yield i
            i += 1
    finally:
        _closed.append("closed")


async def stuck() -> AsyncGenerator[int]:
    try:
        yield 1
    finally:
        await asyncio.sleep(3600)


async def slow_to_close() -> AsyncGenerator[int]:
    try:
        yield 1
        await asyncio.sleep(3600)
    finally:
        await asyncio.sleep(0.2)
        _closed.append("closed")


def fast(n: int) -> Generator[int]:
    for i in range(n):
        _produced[0] += 1
        yield i


class Point(pydantic.BaseModel):
    x: int
    y: int


class UnbuiltinError(Exception):
    pass


def point() -> Point:
    return Point(x=1, y=2)


def unbuiltin() -> None:
    raise UnbuiltinError("nope")


def big(n: int) -> str:
    return "x" * n


def big_items(n: int, size: int) -> Generator[str]:
    for _ in range(n):
        yield "x" * size


async def gated_big(size: int) -> AsyncGenerator[str]:
    _gate.clear()
    yield ""
    await _gate.wait()
    yield "x" * size


def open_gate() -> None:
    _gate.set()


def produced() -> int:
    return _produced[0]


def closed() -> list[str]:
    return _closed


def reset() -> None:
    _produced[0] = 0
    _closed.clear()


async def ctx_agen(value: str, keep: bool = False) -> AsyncGenerator[str]:
    before = _ctx_var.get()
    token = _ctx_var.set(value)
    try:
        yield f"{before}:{_ctx_var.get()}"
        yield _ctx_var.get()
    finally:
        if not keep:
            _ctx_var.reset(token)


def ctx_gen(value: str) -> Generator[str]:
    before = _ctx_var.get()
    token = _ctx_var.set(value)
    try:
        yield f"{before}:{_ctx_var.get()}"
        yield _ctx_var.get()
    finally:
        _ctx_var.reset(token)


def read_ctx() -> str:
    return _ctx_var.get()


async def read_ctx_async() -> str:
    return _ctx_var.get()


# Not a fixture: the runner has to be closed in the task that opened it.
@contextlib.asynccontextmanager
async def _open_runner() -> AsyncIterator[remote.Runner]:
    async with remote.LocalRunner(main_path=__file__) as w:
        await w.run(reset)
        yield w


async def test_run() -> None:
    async with _open_runner() as w:
        assert await w.run(functools.partial(int, base=16), "ff") == 255
        assert await w.run(asyncio.sleep, 0, "slept") == "slept"
        with pytest.raises(ZeroDivisionError):
            await w.run(divmod, 1, 0)


async def test_results_are_json() -> None:
    async with _open_runner() as w:
        result = await w.run(point)
        assert result == {"x": 1, "y": 2}
        assert Point.model_validate(result) == point()
        async with w.iterate(map, str, [1, 2]) as it:
            assert [x async for x in it] == ["1", "2"]
        # Not JSON, and it wouldn't be unpickled here if it were sent.
        with pytest.raises(remote.RemoteError, match="serialize"):
            await w.run(object)
        assert await w.run(int, "7") == 7


async def test_errors() -> None:
    async with _open_runner() as w:
        with pytest.raises(
            remote.RemoteError, match="UnbuiltinError: nope"
        ) as e:
            await w.run(unbuiltin)
        assert "in unbuiltin" in e.value.__notes__[0]
        with pytest.raises(ZeroDivisionError) as builtin:
            await w.run(divmod, 1, 0)
        assert "Remote traceback" in builtin.value.__notes__[0]


@pytest.mark.parametrize("free_running", [False, True])
async def test_iterate(free_running: bool) -> None:
    async with _open_runner() as w:
        async with w.iterate(gen, 5, free_running=free_running) as it:
            assert [x async for x in it] == [0, 1, 2, 3, 4]
        async with w.iterate(agen, 4, free_running=free_running) as it:
            assert [x async for x in it] == [0, 1, 2, 3]
        with pytest.raises(ValueError, match="boom"):
            async with w.iterate(boom, free_running=free_running) as it:
                async for _ in it:
                    pass


@pytest.mark.parametrize("free_running", [False, True])
async def test_iterate_preserves_contextvars(free_running: bool) -> None:
    async with _open_runner() as w:
        async with w.iterate(ctx_agen, "a", free_running=free_running) as it:
            first = await anext(it)
            second = await anext(it)
            assert (first, second) == ("unset:a", "a")
            assert [x async for x in it] == []

        async with w.iterate(
            ctx_agen, "early", free_running=free_running
        ) as it:
            assert await anext(it) == "unset:early"

        async with w.iterate(ctx_gen, "sync", free_running=free_running) as it:
            first = await anext(it)
            second = await anext(it)
            assert (first, second) == ("unset:sync", "sync")
            assert [x async for x in it] == []

        async with w.iterate(
            ctx_gen, "sync-early", free_running=free_running
        ) as it:
            assert await anext(it) == "unset:sync-early"


async def test_stepped_async_generator_context_is_isolated() -> None:
    async with _open_runner() as w:
        async with (
            w.iterate(ctx_agen, "stream-a", free_running=False) as it_a,
            w.iterate(ctx_agen, "stream-b", free_running=False) as it_b,
        ):
            assert await anext(it_a) == "unset:stream-a"
            assert await anext(it_b) == "unset:stream-b"
            assert await w.run(read_ctx) == "unset"
            assert await w.run(read_ctx_async) == "unset"
            assert await anext(it_a) == "stream-a"
            assert await anext(it_b) == "stream-b"
            assert [x async for x in it_a] == []
            assert [x async for x in it_b] == []

        # A stepped async generator that does not reset its ContextVar
        # must not leak into a later plain call or a later stream.
        async with w.iterate(
            ctx_agen, "leaked", True, free_running=False
        ) as it:
            assert [x async for x in it] == ["unset:leaked", "leaked"]

        assert await w.run(read_ctx) == "unset"
        assert await w.run(read_ctx_async) == "unset"
        async with w.iterate(ctx_agen, "fresh", free_running=False) as it:
            assert [x async for x in it] == ["unset:fresh", "fresh"]


@pytest.mark.parametrize("free_running", [False, True])
async def test_close_early(free_running: bool) -> None:
    async with _open_runner() as w:
        async with w.iterate(endless, free_running=free_running) as it:
            async for x in it:
                if x == 3:
                    break
        with anyio.fail_after(5):
            while not await w.run(closed):
                await anyio.sleep(0.01)


@pytest.mark.parametrize("free_running", [False, True])
async def test_abandoned(free_running: bool) -> None:
    async with _open_runner() as w:
        it = w.iterate(endless, free_running=free_running)
        await it.__anext__()
        del it
        gc.collect()
        # Abandoned iterators are closed along with the next request.
        with anyio.fail_after(5):
            while not await w.run(closed):
                await anyio.sleep(0.01)


async def test_close_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_runner, "_CLOSE_TIMEOUT", 0.1)
    async with _open_runner() as w:
        it = w.iterate(stuck)
        assert await it.__anext__() == 1
        with anyio.fail_after(5), pytest.raises(TimeoutError):
            await it.aclose()
        assert await w.run(int, "7") == 7


async def test_cancel_while_stepping_into_slow_cleanup() -> None:
    async with _open_runner() as w:
        with anyio.move_on_after(0.3) as scope:
            async with w.iterate(slow_to_close) as it:
                async for _ in it:
                    pass
        assert scope.cancelled_caught
        assert await w.run(closed) == ["closed"]


async def test_cancel_while_waiting() -> None:
    async with _open_runner() as w:
        with anyio.move_on_after(0.1):
            async with w.iterate(agen, 100, 1.0, free_running=True) as it:
                async for _ in it:
                    pass
        assert await w.run(int, "7") == 7


async def test_free_running_doesnt_wait_to_be_asked() -> None:
    async with _open_runner() as w:
        # Asked for one at a time, the rest would take at least 0.2s.
        async with w.iterate(agen, 5, 0.05, free_running=True) as it:
            assert await it.__anext__() == 0
            await anyio.sleep(0.5)
            with anyio.fail_after(0.1):
                assert [x async for x in it] == [1, 2, 3, 4]


@pytest.mark.parametrize("window", [1, 2, 4, 7])
async def test_window(window: int) -> None:
    async with _open_runner() as w:
        seen = []
        async with w.iterate(fast, 200, free_running=True, window=window) as it:
            async for x in it:
                seen.append(x)
                if len(seen) in (1, 50):
                    await anyio.sleep(0.1)
                    assert await w.run(produced) - len(seen) <= window
        assert seen == list(range(200))


def test_window_must_be_positive() -> None:
    w = remote.LocalRunner()
    with pytest.raises(ValueError, match="window"):
        w.iterate(fast, 1, free_running=True, window=0)


class _ScriptedRunner(remote.Runner):
    """A worker that answers its first request with ``output``, all at once."""

    def __init__(
        self,
        output: list[bytes],
        *,
        max_reply_bytes: int = _runner.DEFAULT_MAX_REPLY_BYTES,
        max_buffered_bytes: int = _runner.DEFAULT_MAX_BUFFERED_BYTES,
    ) -> None:
        super().__init__(
            max_reply_bytes=max_reply_bytes,
            max_buffered_bytes=max_buffered_bytes,
        )
        self._output = output

    @contextlib.asynccontextmanager
    async def connect(
        self,
    ) -> AsyncIterator[tuple[ByteSendStream, ByteReceiveStream]]:
        output = self._output
        send, receive = anyio.create_memory_object_stream[bytes](len(output))

        class Stdin:
            async def send(self, data: bytes) -> None:
                while output:
                    send.send_nowait(output.pop(0))

        try:
            yield (
                cast("ByteSendStream", Stdin()),
                cast("ByteReceiveStream", receive),
            )
        finally:
            send.close()
            receive.close()

    async def exit_message(self) -> str:
        await anyio.sleep_forever()
        raise AssertionError


async def test_items_beyond_credit_fail_the_stream() -> None:
    window = 4
    flood = [_protocol.encode_reply(0, "ok", ["yield", i]) for i in range(100)]
    async with _ScriptedRunner(flood) as w:
        seen = []
        async with w.iterate(gen, 0, free_running=True, window=window) as it:
            with pytest.raises(RuntimeError, match="credit"):
                async for x in it:
                    seen.append(x)
                    await anyio.sleep(0.01)
        assert len(seen) <= window + 3
        assert not w._streams


async def test_oversized_reply_closes_the_runner() -> None:
    reply = _protocol.encode_reply(0, "ok", "x" * 100)
    async with _ScriptedRunner([reply], max_reply_bytes=50) as w:
        for _ in range(2):
            with pytest.raises(ValueError, match="limit is 50"):
                await w.run(produced)


async def test_stuck_runner_is_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_runner, "_CLOSE_TIMEOUT", 0.5)
    with anyio.fail_after(10):
        async with remote.LocalRunner(
            main_path=__file__, max_reply_bytes=50
        ) as w:
            with pytest.raises(ValueError, match="limit is 50"):
                await w.run(big, 10_000_000)


async def test_stream_over_buffered_bytes_budget_fails() -> None:
    flood = [
        _protocol.encode_reply(0, "ok", ["yield", "x" * 60]) for _ in range(10)
    ]
    async with _ScriptedRunner(flood, max_buffered_bytes=100) as w:
        async with w.iterate(gen, 0, free_running=True, window=16) as it:
            with pytest.raises(RuntimeError, match="buffered"):
                async for _ in it:
                    await anyio.sleep(0.05)
        assert w._buffered_bytes == 0
        assert not w._streams


async def test_stream_within_buffered_bytes_budget_when_consumed() -> None:
    async with remote.LocalRunner(
        main_path=__file__, max_buffered_bytes=100
    ) as w:
        async with w.iterate(
            big_items, 20, 40, free_running=True, window=1
        ) as it:
            items = [x async for x in it]
        assert items == ["x" * 40] * 20
        assert w._buffered_bytes == 0


async def test_single_item_larger_than_buffered_bytes_budget_passes() -> None:
    async with remote.LocalRunner(
        main_path=__file__, max_buffered_bytes=50
    ) as w:
        async with w.iterate(
            big_items, 1, 200, free_running=True, window=4
        ) as it:
            items = [x async for x in it]
        assert items == ["x" * 200]
        assert w._buffered_bytes == 0


async def test_stream_buffered_error_counts_against_budget() -> None:
    flood = [
        _protocol.encode_reply(0, "ok", ["yield", "x" * 20]),
        _protocol.encode_reply(0, "ok", ["yield", "x" * 20]),
        _protocol.encode_reply(
            0, "err", _protocol.format_error(ValueError("e" * 200))
        ),
    ]
    async with _ScriptedRunner(flood, max_buffered_bytes=100) as w:
        async with w.iterate(gen, 0, free_running=True, window=16) as it:
            with pytest.raises(RuntimeError, match="buffered"):
                async for _ in it:
                    await anyio.sleep(0.05)
        assert w._buffered_bytes == 0
        assert not w._streams


async def test_stream_done_succeeds_when_other_streams_fill_budget() -> None:
    async with remote.LocalRunner(
        main_path=__file__, max_buffered_bytes=50
    ) as w:
        async with w.iterate(
            gated_big, 200, free_running=True, window=2
        ) as it0:
            assert await anext(it0) == ""
            await w.run(open_gate)
            with anyio.fail_after(5):
                while w._buffered_bytes < 50:
                    await anyio.sleep(0.01)
            async with w.iterate(gen, 0, free_running=True, window=4) as it1:
                assert [x async for x in it1] == []
        assert w._buffered_bytes == 0


class _MinimalRunner(remote.Runner):
    """Subclass implementing only ``connect()``."""

    @contextlib.asynccontextmanager
    async def connect(
        self,
    ) -> AsyncIterator[tuple[ByteSendStream, ByteReceiveStream]]:
        async with await anyio.open_process(
            [sys.executable, "-m", "ai.remote.worker"]
        ) as proc:
            assert proc.stdin is not None and proc.stdout is not None
            try:
                yield proc.stdin, proc.stdout
            finally:
                await proc.stdin.aclose()
                await proc.wait()


async def test_custom_runner_subclass_only_implements_connect() -> None:
    async with _MinimalRunner() as w:
        assert await w.run(functools.partial(int, base=16), "ff") == 255


def test_import_ai_defers_optional_remote_dependencies() -> None:
    code = (
        "import ai, sys; "
        "assert 'anyio' not in sys.modules; "
        "assert 'vercel' not in sys.modules; "
        "cls = ai.remote.LocalRunner; "
        "assert cls.__name__ == 'LocalRunner'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _return_bytes(data: bytes) -> bytes:
    return data


def _yield_bytes(chunks: list[bytes]) -> Generator[bytes]:
    yield from chunks


async def test_raw_bytes_result_and_stream_items() -> None:
    blob = bytes(range(256))
    chunks = [b"\x80\x81\xfe\xff", b"\x00\x01\x02", b"", blob]
    async with remote.LocalRunner(main_path=__file__) as w:
        result = await w.run(_return_bytes, blob)
        assert isinstance(result, bytes)
        assert result == blob

        async with w.iterate(_yield_bytes, chunks) as it:
            received = [item async for item in it]
        assert all(isinstance(item, bytes) for item in received)
        assert received == chunks
