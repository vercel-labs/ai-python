"""An external harness in `ai.remote.RemoteAgent`: the remote half.

`ai.remote._agent` calls this module when the model is an `ExternalHarness`.
For one run, the copy of the harness in the worker holds the conversation and
its CLI. The session on the host forwards `send()` and `interrupt()` to it,
and refuses what needs the CLI here. The copy sends `id` and `messages` back
as they change.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Protocol

import pydantic

from ..types import messages as messages_
from . import _errors as errors
from . import _session as session_

if TYPE_CHECKING:
    from ._harness import ExternalHarness

    class _Call(Protocol):
        async def __call__[*Ts](
            self,
            func: Callable[[ExternalHarness, *Ts], Awaitable[None]],
            /,
            *args: *Ts,
        ) -> None: ...


# The copies open in this worker, each with an event set when it closed. A
# host that stops reading does not wait for the close, so its next run can
# come first: a copy of the same session waits, as two CLIs on one session
# are two writers.
_copies: dict[session_.Session, asyncio.Event] = {}


class _State(pydantic.BaseModel):
    id: str | None
    messages: list[messages_.Message]


class Host:
    """On the host, during a remote run: the session's way to the copy."""

    def __init__(self, call: _Call) -> None:
        self._call = call

    async def send(self, message: messages_.Message) -> None:
        await self._call(_send, message)

    async def interrupt(self) -> None:
        await self._call(_interrupt)

    def refusal(self) -> errors.ExternalHarnessError:
        """Return the error for work on the host that needs the CLI here."""
        return errors.ExternalHarnessError(
            "the external harness runs in a remote agent: during the run, "
            "use only session.send() and session.interrupt()"
        )


async def _send(harness: ExternalHarness, message: messages_.Message) -> None:
    await harness.session.send(message)


async def _interrupt(harness: ExternalHarness) -> None:
    await harness.session.interrupt()


@contextlib.asynccontextmanager
async def bind(harness: ExternalHarness, call: _Call) -> AsyncIterator[None]:
    session = harness.session
    if not session._open:
        raise errors.ExternalHarnessError(session_.CALL_NOT_OPEN)
    if session._remote is not None or session._stream_lock.locked():
        raise errors.ExternalHarnessError(
            "a model call or a remote run uses the external harness already"
        )
    session._remote = Host(call)
    try:
        # The pickle of the harness has the id: the copy continues the session.
        await session._stop_cli()
        yield
    finally:
        session._remote = None


@contextlib.asynccontextmanager
async def open_copy(
    harness: ExternalHarness,
) -> AsyncIterator[Callable[[], dict[str, pydantic.JsonValue] | None]]:
    session = harness.session
    if session.id is not None:
        while closed := [e for o, e in _copies.items() if o.id == session.id]:
            await closed[0].wait()
    # The session replaces `messages` when it changes, so `is` tells.
    sent = (session.id, session.messages)

    def changed() -> dict[str, pydantic.JsonValue] | None:
        nonlocal sent
        if session.id == sent[0] and session.messages is sent[1]:
            return None
        sent = (session.id, session.messages)
        state = _State(id=session.id, messages=session.messages)
        return state.model_dump(mode="json")

    _copies[session] = asyncio.Event()
    try:
        async with harness:
            yield changed
    finally:
        _copies.pop(session).set()


def load(
    harness: ExternalHarness,
    state: dict[str, pydantic.JsonValue],
    tools: Sequence[messages_.ToolResultValidatorTool],
) -> None:
    parsed = _State.model_validate(state, context=messages_.tool_context(tools))
    harness.session.id, harness.session.messages = parsed.id, parsed.messages
