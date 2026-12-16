"""The protocols a runner implements, and the ambient runner.

See :mod:`ai.remote`.
"""

from __future__ import annotations

import abc
import contextlib
import contextvars
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Sequence,
)
from typing import TYPE_CHECKING, Any, Protocol, Self, runtime_checkable

if TYPE_CHECKING:
    import pydantic

    from ..types import messages

__all__ = [
    "RemoteCall",
    "RemoteIterator",
    "RemoteModelLike",
    "RunnerLike",
    "use_runner",
]


class RemoteIterator(Protocol):
    """An async iterator over a remote iterable; ``async with`` closes it."""

    def __aiter__(self) -> AsyncIterator[Any]: ...

    def __anext__(self) -> Awaitable[Any]: ...

    async def __aenter__(self) -> AsyncIterator[Any]: ...

    async def __aexit__(self, *exc_info: object) -> None: ...


class RunnerLike(Protocol):
    """Runs functions somewhere else.

    Arguments and the functions themselves are pickled.  Only
    positional arguments are passed through; use ``functools.partial``
    for keywords.  With ``free_running``, ``iterate`` sends items as
    they come rather than waiting to be asked for each; ``ai.remote``
    always asks for that.

    The worker may be running code that isn't trusted, so nothing it
    sends is unpickled: results and items come back as JSON data, to be
    validated into the type the caller expects.
    """

    async def run[*Ts](
        self, func: Callable[[*Ts], object], *args: *Ts
    ) -> Any: ...

    def iterate[*Ts](
        self,
        func: Callable[[*Ts], Iterable[object] | AsyncIterable[object]],
        *args: *Ts,
        free_running: bool = False,
    ) -> RemoteIterator: ...


class RemoteCall[M](Protocol):
    """Runs ``func(copy, *args)`` on the worker copy of a model.

    ``func`` and the arguments are pickled; nothing comes back but an
    error.
    """

    @abc.abstractmethod
    async def __call__[*Ts](
        self, func: Callable[[M, *Ts], Awaitable[None]], /, *args: *Ts
    ) -> None: ...


@runtime_checkable
class RemoteModelLike(Protocol):
    """A model that ``ai.remote.RemoteAgent`` moves to the worker.

    Another way of running the model (``ai.stream``, ``ai.Agent``)
    leaves it where it is.  For one run, the model is pickled to the
    worker, and its copy there lives only as long as the run.
    """

    @abc.abstractmethod
    def bind_remote(
        self, call: RemoteCall[Self]
    ) -> contextlib.AbstractAsyncContextManager[None]:
        """On the host: hold the model for one run.

        Entered before the model is pickled, so it can refuse the run
        or change what goes; exited when the run ends.  In between,
        ``call`` reaches the worker copy.
        """

    @abc.abstractmethod
    def open_remote(
        self,
    ) -> contextlib.AbstractAsyncContextManager[
        Callable[[], dict[str, pydantic.JsonValue] | None]
    ]:
        """In the worker: open the copy for the run, and close it after.

        Yields a function that returns the state of the copy if it
        changed since the last call, and None if not.
        """

    @abc.abstractmethod
    def load_remote_state(
        self,
        state: dict[str, pydantic.JsonValue],
        tools: Sequence[messages.ToolResultValidatorTool],
    ) -> None:
        """On the host: take a state that the worker copy sent.

        ``tools`` is the agent's tool set, so any tool results in the
        state get the same return-type check as stream events.
        """


_runner: contextvars.ContextVar[RunnerLike | None] = contextvars.ContextVar(
    "ai_runner", default=None
)

# Set in the worker, where everything runs in place.
_in_runner: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ai_in_runner", default=False
)


@contextlib.asynccontextmanager
async def use_runner(runner: RunnerLike) -> AsyncIterator[None]:
    """Make *runner* the ambient runner until exit.

    This doesn't start or stop it.
    """
    token = _runner.set(runner)
    try:
        yield
    finally:
        _runner.reset(token)
