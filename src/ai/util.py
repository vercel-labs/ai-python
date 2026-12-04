"""Utility functions."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import weakref
from collections.abc import AsyncGenerator, Callable, Mapping, MutableSet
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterable,
        AsyncIterator,
        Collection,
        Generator,
        Iterable,
        Iterator,
    )
    from types import TracebackType


__all__ = [
    "AsyncContextManagerGenerator",
    "AsyncIterableQueue",
    "FrozenMapping",
    "MultiWaiter",
    "OrderedSet",
    "TaskGroup",
    "decouple",
    "get_loop_closing_checker",
    "maybe_aclosing",
    "merge",
    "run_right_now",
]


@dataclasses.dataclass
class _Empty:
    pass


_EMPTY: Any = _Empty()


@dataclasses.dataclass
class _Stop:
    exception: BaseException | None = None


_STOP = _Stop()


class AsyncIterableQueue[T](asyncio.Queue[_Stop | T]):
    """An asyncio.Queue that you can iterate over.

    Call athrow or astop to stop it.
    Can not be iterated on by multiple tasks!
    """

    def __init__(self, maxsize: int = 0) -> None:
        super().__init__(maxsize)

    async def __aiter__(self) -> AsyncIterator[T]:
        while True:
            el = await self.get()
            if isinstance(el, _Stop):
                if el.exception:
                    raise el.exception
                else:
                    return
            yield el

    async def athrow(self, e: BaseException) -> None:
        await self.put(_Stop(exception=e))

    async def astop(self) -> None:
        await self.put(_STOP)


class MultiWaiter[T]:
    """Waiter object for waiting on multiple futures.

    The advantages over using asyncio.wait are:
      * New futures may be added while the object is already being waited on
      * Completion order of the tasks is preserved.

    A *potential* downside is:
      * Batching of future completion is lost

    But that is actually good for our use cases, since that introduces
    a potential mismatch when using workflows/temporal.
    """

    def __init__(self, *tasks: asyncio.Future[T]) -> None:
        self._queue: asyncio.Queue[asyncio.Future[T]] = asyncio.Queue(0)
        self._tasks: dict[asyncio.Future[T], Literal[True]] = {}

        # We bind this to an attribute so that the bound method is
        # always the same and can be passed to remove_done_callback.
        self._callback = self._queue.put_nowait
        self.add(*tasks)

    def add(self, *tasks: asyncio.Future[T]) -> None:
        for task in tasks:
            self._tasks[task] = True
            task.add_done_callback(self._callback)

    def discard(self, *tasks: asyncio.Future[T]) -> None:
        for task in tasks:
            self._tasks.pop(task, None)
            task.remove_done_callback(self._callback)
            # Queue it up so that a waiter pops out of the loop
            self._queue.put_nowait(task)

    def clear(self) -> None:
        for task in self._tasks:
            task.remove_done_callback(self._callback)
        self._tasks.clear()

    def tasks(self) -> Collection[asyncio.Future[T]]:
        return self._tasks.keys()

    async def wait(self) -> asyncio.Future[T] | None:
        while self._tasks:
            t = await self._queue.get()
            # Only return the future if it hasn't been discarded
            if self._tasks.pop(t, None):
                return t
        return None

    def __await__(self) -> Generator[Any, Any, asyncio.Future[T] | None]:
        return self.wait().__await__()

    async def __aenter__(self) -> MultiWaiter[T]:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any | None,
    ) -> bool:
        self.clear()
        return False


class OrderedSet[T](MutableSet[T]):
    """An insertion-ordered set."""

    def __init__(self, iterable: Iterable[T] = ()) -> None:
        self._items: dict[T, None] = dict.fromkeys(iterable)

    def add(self, value: T) -> None:
        self._items[value] = None

    def discard(self, value: T) -> None:
        self._items.pop(value, None)

    def __contains__(self, item: object) -> bool:
        return item in self._items

    def __iter__(self) -> Iterator[T]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


class FrozenMapping[K, V](Mapping[K, V]):
    """A read-only mapping; unlike ``MappingProxyType``, picklable."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[K, V]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return repr(self._data)


class TaskGroup(asyncio.TaskGroup):
    """TaskGroup that propagates GeneratorExit and has deterministic teardown.

    If the context body raises a GeneratorExit, we don't want to leave
    it wrapped in a plain ExceptionGroup, because that does the wrong
    thing when it bubbles out through an async generator's aclose().

    So if a GeneratorExit is raised inside the context and that is the
    *only* exception reported, re-raise the GeneratorExit itself.

    If there are multiple exceptions, keep them packaged in the group so
    as to not lose anything (a bare GeneratorExit would be swallowed by
    aclose(), silently dropping the other exceptions).

    On exceptional exit, tasks are cancelled in the order they were
    created.
    """

    def __init__(self) -> None:
        super().__init__()
        # Bang in an ordered set so we tear down in order.
        self._tasks = OrderedSet()  # type: ignore  # noqa: PGH003

    async def __aexit__(
        self,
        et: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            await super().__aexit__(et, exc, tb)
        except BaseExceptionGroup as eg:
            if (
                isinstance(exc, GeneratorExit)
                and len(eg.exceptions) == 1
                and eg.exceptions[0] is exc
            ):
                raise exc from None
            raise


_LOOP_CLOSING_MAP: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, asyncio.Task[None]
] = weakref.WeakKeyDictionary()


def get_loop_closing_checker() -> Callable[[], bool]:
    """Get a function that checks if the current loop has started closing.

    It only is guaranteed to detect a close that started *after* the call,
    since we lazily construct the structure used to do it.

    More precisely, the returned function returns whether a dummy task
    has been cancelled, which in practice will only occur if something
    cancels *every* task, which occurs when `run` is torn down.
    """

    async def forever() -> None:
        await asyncio.Future()

    loop = asyncio.get_running_loop()
    assert loop
    if not (t := _LOOP_CLOSING_MAP.get(loop)):
        t = _LOOP_CLOSING_MAP[loop] = asyncio.create_task(
            forever(), name="closing-dummy"
        )
        # The task references the loop, so drop the entry ourselves.
        t.add_done_callback(lambda _: _LOOP_CLOSING_MAP.pop(loop, None))
    # Basically the idea here is that the only way this dummy future
    # will ever get cancelled is if *all* futures are cancelled.
    return lambda: t.cancelling() > 0 or t.cancelled()


@contextlib.asynccontextmanager
async def maybe_aclosing(
    iter: AsyncIterable[Any],
) -> AsyncIterator[AsyncIterable[Any]]:
    """Like ``contextlib.aclosing`` but a no-op if ``iter`` has no ``aclose``.

    Useful when consuming an arbitrary ``AsyncIterable[T]`` whose concrete
    type may or may not be an async generator.
    """
    try:
        yield iter
    finally:
        aclose = getattr(iter, "aclose", None)
        if aclose is not None:
            await aclose()


def run_right_now[T](fut: asyncio.Future[T], val: T) -> None:
    """Signal a future and try to run a task blocked on it *right now*.

    This can give big (~2x) speedups on tight loops ping-ponging
    between two tasks, since it avoids going through the event loop
    scheduler.
    """
    # As a (10%?) microoptimization for the 1-callback common case, we
    # don't implement this for > 1.
    # If anybody cared it could be done in a specialized branch.
    if len(fut._callbacks) != 1:
        fut.set_result(val)
        return

    callback, context = fut._callbacks[0]
    # Blow away the callback, since we are calling it ourselves.
    fut.remove_done_callback(callback)
    fut.set_result(val)

    loop = asyncio.get_running_loop()
    cur = asyncio.current_task()
    assert cur
    asyncio._leave_task(loop, cur)
    try:
        context.run(callback, fut)
    finally:
        asyncio._enter_task(loop, cur)


async def decouple[T](
    iter: AsyncIterable[T],
    *,
    buffer: int | None,
) -> AsyncGenerator[T]:
    """Drive ``iter`` from a single worker task and yield its items.

    Ensures every ``__anext__`` on ``iter`` runs in the same task context,
    which makes it safe to call ``anext`` on the result of ``decouple`` from
    different tasks. (Async generators may depend on both context vars
    and the current task identity, so in general should be run on one task.)

    ``buffer`` is how many elements the worker may run ahead of the
    consumer. With buffer=0 the underlying iterable is run in
    lockstep with the consumer.

    We try pretty hard to make sure that ``iter`` gets aclose()d in
    the same task that it was run it.

    On asyncio shutdown, tasks all get canceled before async
    generators are closed, so we should be OK.
    """
    queue: AsyncIterableQueue[T] = AsyncIterableQueue()
    sem = None if buffer is None else asyncio.Semaphore(buffer)
    fut: asyncio.Future[None] | None = None

    done = False
    is_loop_closing = get_loop_closing_checker()

    async def worker() -> None:
        nonlocal fut
        async with maybe_aclosing(iter):
            try:
                # N.B: There's a potential case, if iter is *not* a
                # generator (and so we aren't closing it), and this
                # task gets cancelled before it can write it, then
                # maybe an element gets lost?
                #
                # TODO: I'm not sure if this case can ever matter, but
                # think about it more.

                # We don't need to wait before ther *first* iteration
                # because we don't get spawned until the first anext()
                # anyway.
                async for x in iter:
                    queue.put_nowait(x)
                    if sem is not None:
                        try:
                            # For the running in lock-step case, we go
                            # to sleep on a future that we can run
                            # with run_right_now(), which allows us to
                            # run it without hitting the scheduler.
                            #
                            # If we manage to produce a value without
                            # blocking, then by the time we block
                            # again (back on this future), we'll have
                            # already populated the queue and the
                            # consumer will be able to read it without
                            # ever blocking either, so we shave two
                            # trips through the scheduler.
                            if buffer == 0 and sem.locked():
                                fut = asyncio.Future()
                                try:
                                    await fut
                                finally:
                                    fut = None
                            await sem.acquire()
                        except asyncio.CancelledError as e:
                            # Three reasons we might have been cancelled:
                            # 1. Enclosing decouple()'s finally block
                            # 2. Approximately *all* tasks being cancelled
                            # 3. Something internal to the generator body
                            #    (probably a TaskGroup)
                            #
                            # In case 3, we wait again on the sem (to
                            # preserve lockstep behavior), then we
                            # re-assert the cancellation so it gets
                            # delivered back into the generator body
                            # if it blocks.
                            if done or is_loop_closing():
                                raise
                            await sem.acquire()
                            # Recancel the task, so that it gets
                            # delivered, but then also *uncancel* it,
                            # so the count doesn't go up.
                            task.cancel(str(e))
                            task.uncancel()
                    if done:
                        break
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as e:
                queue.put_nowait(_Stop(exception=e))
                return
            else:
                queue.put_nowait(_STOP)

    task = asyncio.create_task(worker(), name=f"decouple for {iter}")

    try:
        async for el in queue:
            yield el
            if sem is not None:
                sem.release()
                if fut:
                    run_right_now(fut, None)
    finally:
        done = True
        if fut and not fut.done():
            fut.set_result(None)
        if sem is not None:
            sem.release()
        # cancel is a no-op if a task is already done or cancelled
        if not task.cancelling():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


class AsyncContextManagerGenerator[YieldT, SendT](
    AsyncGenerator[YieldT, SendT]
):
    def __init__(self, iter: AsyncGenerator[YieldT, SendT]) -> None:
        self._iter = iter

    def __aiter__(self) -> AsyncIterator[YieldT]:
        return self

    async def __anext__(self) -> YieldT:
        return await anext(self._iter)

    async def aclose(self) -> None:
        await self._iter.aclose()

    async def asend(self, value: SendT, /) -> YieldT:
        return await self._iter.asend(value)

    async def athrow(self, *args: Any) -> YieldT:
        return await self._iter.athrow(*args)

    async def __aenter__(
        self,
    ) -> AsyncContextManagerGenerator[YieldT, SendT]:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()


def merge[T](
    *aiterables: AsyncIterable[T],
    restart: bool = True,
    priority: bool = False,
) -> AsyncContextManagerGenerator[T, None]:
    return AsyncContextManagerGenerator(
        _merge(*aiterables, restart=restart, priority=priority)
    )


async def _merge[T](
    *aiterables: AsyncIterable[T],
    restart: bool = True,
    priority: bool = False,
) -> AsyncGenerator[T]:
    """Yield elements from async iterables as they arrive.

    The first anext() call on each iterable is done eagerly, but
    after that they run in lockstep with the consumer of merge.

    If `priority` is True (default is False), then earlier async
    iterables take priority over later ones. We will always yield
    a value if available from an earlier one before yielding from
    a later.

    Additionally, if `restart` is True (the default), attempt to *restart*
    finished iterables when other iterables produce elements.

    This allows supporting interacting streams, where the processing
    loop might trigger work in one stream based on results from
    another.

    Restarts are only attempted for iterables that are not their own
    iterators (importantly, this means that async generators are not
    restarted).

    Restart and priority are incompatible.
    """
    if priority and restart:
        raise ValueError("cannot specify priority=True and restart=True")

    async with (
        contextlib.AsyncExitStack() as stack,
        TaskGroup() as tg,
    ):
        raw_aiters = [aiter(iter) for iter in aiterables]
        aiters = [decouple(iter, buffer=0) for iter in raw_aiters]

        @stack.push_async_callback
        async def _close_iters() -> None:
            for iter in aiters:
                await iter.aclose()

        # We consider anything that doesn't __aiter__ to itself to be
        # potentially restartable.
        restartable = [
            aiterable is not aiterator
            for aiterable, aiterator in zip(aiterables, raw_aiters, strict=True)
        ]

        # Launch a task doing anext on every iterator
        tasks: list[asyncio.Future[T] | None] = [
            tg.create_task(anext(iter, _EMPTY)) for iter in aiters
        ]

        while any(tasks):
            pending = [t for t in tasks if t]
            done_set, _ = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED,
            )
            # We might see an exception before the callback that
            # cancels the main task makes it in, so check.
            if any(t.exception() for t in done_set):
                return

            done = sorted(done_set, key=pending.index)

            fired = []
            for t in done:
                idx = tasks.index(t)
                val = t.result()
                if val is _EMPTY:
                    tasks[idx] = None
                else:
                    yield val
                    # Fire off a new task for the relevant iterator
                    fired.append(idx)
                    iter = aiters[idx]
                    tasks[idx] = tg.create_task(anext(iter, _EMPTY))
                    # sleep(0) to approximate 3.14's eager_start. Make
                    # sure that a trivially read task (like a get() on
                    # a queue with elements) can run to completion.
                    await asyncio.sleep(0)

                if priority:
                    break

            if restart and fired:
                # Also, we try *restarting* other stopped streams
                # that may have more to do now.
                # N.B: We do this *after* the values are yielded, so
                # they've had a chance to trigger things, and we do it
                # after *all* tasks have been handled, so that if a
                # task *just* finished, we still restart it.
                for idx, (ok, otask) in enumerate(
                    zip(restartable, tasks, strict=True)
                ):
                    if ok and otask is None and idx not in fired:
                        niter = aiters[idx] = decouple(
                            aiterables[idx], buffer=0
                        )
                        tasks[idx] = tg.create_task(anext(niter, _EMPTY))
