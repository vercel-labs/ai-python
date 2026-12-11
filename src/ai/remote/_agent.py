"""`RemoteAgent`: an agent whose loop runs in the ambient runner."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import traceback
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from typing import Any, Literal, cast

import pydantic

from .. import agents, external, models
from ..agents import agent as agent_
from ..agents import hooks as hooks_
from ..agents import runner as runner_
from ..agents import runtime as runtime_
from ..types import events
from ..types import messages as messages_

__all__ = [
    "RemoteAgent",
    "with_resolved_key",
]


def with_resolved_key(model: models.Model) -> models.Model:
    """Copy *model* with its API key read now, so it pickles along.

    Otherwise the provider reads its key's env var when it's called,
    and a worker may not have it.
    """
    key = model.provider.api_key
    if key is None:
        return model
    provider = model.provider.model_copy(update={"api_key_value": key})
    return model.model_copy(update={"provider": provider})


@dataclasses.dataclass
class _Added:
    """Messages the remote loop added to its copy of the context."""

    messages: list[messages_.Message]


class _SessionSync(pydantic.BaseModel):
    """External harness session state synced back from the runner."""

    model_config = pydantic.ConfigDict(extra="forbid")

    kind: Literal["remote_session_sync"] = "remote_session_sync"
    session_id: str | None
    session_messages: list[messages_.Message]


class _ExternalError(pydantic.BaseModel):
    """An ``ExternalHarnessError`` raised in the runner, sent as JSON."""

    model_config = pydantic.ConfigDict(extra="forbid")

    kind: Literal["remote_external_error"] = "remote_external_error"
    error_type: str
    message: str
    attrs: dict[str, str] = pydantic.Field(default_factory=dict)
    traceback: str = ""


_EXTERNAL_ERRORS: dict[str, type[external.ExternalHarnessError]] = {
    cls.__name__: cls
    for cls in (
        external.ExternalHarnessError,
        external.ExecutableMissingError,
        external.NotAuthenticatedError,
        external.TranscriptMismatchError,
        external.UnsupportedError,
    )
}
_EXTERNAL_ERROR_ATTRS = ("kind", "executable", "detail")


def _encode_external_error(
    exc: external.ExternalHarnessError, tb: str = ""
) -> _ExternalError:
    attrs = {
        attr: str(getattr(exc, attr))
        for attr in _EXTERNAL_ERROR_ATTRS
        if hasattr(exc, attr)
    }
    return _ExternalError(
        error_type=type(exc).__name__,
        message=str(exc),
        attrs=attrs,
        traceback=tb,
    )


def _reconstruct_external_error(
    item: _ExternalError,
) -> external.ExternalHarnessError:
    exc_cls = _EXTERNAL_ERRORS.get(
        item.error_type, external.ExternalHarnessError
    )
    exc = exc_cls.__new__(exc_cls)
    external.ExternalHarnessError.__init__(exc, item.message)
    for attr in _EXTERNAL_ERROR_ATTRS:
        if attr in item.attrs:
            setattr(exc, attr, item.attrs[attr])
    if item.traceback:
        exc.add_note(f"Remote traceback:\n{item.traceback}")
    return exc


_REMOTE_CLOSE_TIMEOUT = 35.0


class _SyncingContext(agents.Context):
    """The worker's copy of the context, reporting each ``add`` at once.

    The ``_Added`` goes on the runtime's queue, which is merged into the
    event stream ahead of the loop's own events, so it comes back while
    the loop is still waiting on the next model response.
    """

    def add(
        self,
        message: messages_.Message | Sequence[messages_.Message] | None,
    ) -> None:
        before = len(self.messages)
        super().add(message)
        if len(self.messages) > before:
            queue = runtime_.get_runtime()._event_queue
            added = _Added(self.messages[before:])
            queue.put_nowait(cast("events.AgentEvent", added))


# The hook registries of the loops running in this process, by key, so
# that hooks can be resolved and cancelled from the other side.
_registries: dict[str, hooks_.HookRegistry] = {}


@dataclasses.dataclass
class _RemoteExternal:
    """Runner-side handle for an active remote external-harness run."""

    session: external.Session | None
    done: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)


# Active external-harness runs in this process, by key, for mid-turn host
# control (`send`, `interrupt`) and clean close + session sync on early exit.
_external_runs: dict[str, _RemoteExternal] = {}
_recent_syncs: collections.OrderedDict[str, _SessionSync] = (
    collections.OrderedDict()
)
_MAX_RECENT_SYNCS = 64


@contextlib.asynccontextmanager
async def _open_if_external(
    model: models.ModelLike,
) -> AsyncIterator[None]:
    if isinstance(model, external.ExternalHarness) and not model.session._open:
        async with model:
            yield
    else:
        yield


async def _wait_closed(key: str) -> _SessionSync | None:
    if (state := _external_runs.get(key)) is not None:
        await state.done.wait()
    return _recent_syncs.pop(key, None)


async def _send_remote(
    key: str, message: messages_.Message
) -> _ExternalError | None:
    state = _external_runs.get(key)
    if state is None or state.session is None:
        return _encode_external_error(
            external.ExternalHarnessError(
                "the external harness is not open: use `async with harness`"
            )
        )
    try:
        await state.session.send(message)
    except external.ExternalHarnessError as exc:
        return _encode_external_error(exc)
    return None


async def _interrupt_remote(key: str) -> _ExternalError | None:
    state = _external_runs.get(key)
    if state is None or state.session is None:
        return None
    try:
        await state.session.interrupt()
    except external.ExternalHarnessError as exc:
        return _encode_external_error(exc)
    return None


class _RemoteSessionControl:
    """Forwards host `session.send()` / `interrupt()` to the active runner."""

    def __init__(self, runner: runner_.RunnerLike, key: str) -> None:
        self._runner = runner
        self._key = key

    async def send(self, message: messages_.Message) -> None:
        err = await self._runner.run(_send_remote, self._key, message)
        if err is not None:
            raise _reconstruct_external_error(
                _ExternalError.model_validate(err)
            )

    async def interrupt(self) -> None:
        err = await self._runner.run(_interrupt_remote, self._key)
        if err is not None:
            raise _reconstruct_external_error(
                _ExternalError.model_validate(err)
            )


async def _remote_loop(
    agent: RemoteAgent, context: agents.Context, key: str
) -> AsyncGenerator[
    events.AgentEvent | _Added | _SessionSync | _ExternalError | dict[str, Any]
]:
    """Run in the worker: the agent's loop.

    Tools put partial results on the runtime, so this runs its own, to
    merge them in.
    """
    context.__class__ = _SyncingContext
    runner_._in_runner.set(True)
    registry = _registries[key] = hooks_.HookRegistry()
    # Left set: this generator's context is the worker's, not the run's.
    hooks_._hook_registry.set(registry)
    agent_._current_agent.set(agent)
    harness = (
        context.model
        if isinstance(context.model, external.ExternalHarness)
        else None
    )
    state = _RemoteExternal(harness.session) if harness is not None else None
    if state is not None:
        _external_runs[key] = state
    ext_error: external.ExternalHarnessError | None = None
    ext_tb = ""
    try:
        try:
            async with _open_if_external(context.model):
                loop = agent.loop(context)
                async with contextlib.aclosing(runtime_.run(loop)) as stream:
                    async for event in stream:
                        if not isinstance(event, _Added) and event.replay:
                            # Not serialized with the event, but validated.
                            yield {
                                **event.model_dump(mode="json"),
                                "replay": True,
                            }
                        else:
                            yield event
        except Exception as exc:
            inner = agent_._unwrap_singleton_group(exc)
            if not isinstance(inner, external.ExternalHarnessError):
                raise
            ext_error = inner
            ext_tb = "".join(traceback.format_exception(inner))
        if harness is not None:
            yield _SessionSync(
                session_id=harness.session.id,
                session_messages=harness.session.messages,
            )
        if ext_error is not None:
            yield _encode_external_error(ext_error, ext_tb)
    finally:
        del _registries[key]
        if state is not None and harness is not None:
            state.session = None
            _recent_syncs[key] = _SessionSync(
                session_id=harness.session.id,
                session_messages=harness.session.messages,
            )
            while len(_recent_syncs) > _MAX_RECENT_SYNCS:
                _recent_syncs.popitem(last=False)
            _external_runs.pop(key, None)
            state.done.set()


def _resolve_remote(
    key: str, label: str, resolution: dict[str, Any] | BaseException
) -> None:
    if registry := _registries.get(key):
        hooks_.resolve_hook(label, resolution, registry=registry)


async def _cancel_remote(key: str, label: str, reason: str | None) -> None:
    registry = _registries.get(key)
    if registry is not None and label in registry._live_hooks:
        await hooks_.cancel_hook(label, reason=reason, registry=registry)


class _HookBridge:
    """Stands in here for the remote loop's pending hooks.

    A stand-in is a live hook in this run's registry, so the caller
    resolves or cancels it as usual; the outcome is then passed on to
    the hook in the worker.
    """

    def __init__(self, runner: runner_.RunnerLike, key: str) -> None:
        self._runner = runner
        self._key = key
        self._registry = hooks_.get_hook_registry()
        self._runtime = runtime_.get_runtime()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled: set[str] = set()
        self._pending: set[str] = set()

    def forward(self, event: events.HookEvent) -> bool:
        """Note a hook event from the worker; return whether to yield it.

        A cancellation made here was already reported here.
        """
        hook = event.hook
        if hook.status != "pending":
            if hook.hook_id not in self._pending:
                raise RuntimeError(
                    f"worker hook {hook.hook_id!r} is {hook.status} "
                    "but was never pending"
                )
            self._pending.remove(hook.hook_id)
            return (
                hook.status != "cancelled"
                or hook.hook_id not in self._cancelled
            )
        if hook.hook_id in self._registry._live_hooks:
            raise RuntimeError(
                f"worker hook {hook.hook_id!r} is already pending here"
            )
        self._pending.add(hook.hook_id)
        future: asyncio.Future[dict[str, Any]] = asyncio.Future()
        self._registry._live_hooks[hook.hook_id] = (
            future,
            hook.metadata,
            self._runtime,
        )
        self._tasks[hook.hook_id] = asyncio.create_task(
            self._pass_on(hook.hook_id, future)
        )
        early = self._registry._pending_resolutions.pop(hook.hook_id, None)
        if isinstance(early, BaseException):
            future.set_exception(early)
        elif early is not None:
            future.set_result(early)
        return True

    async def _pass_on(
        self, label: str, future: asyncio.Future[dict[str, Any]]
    ) -> None:
        try:
            try:
                resolution: dict[str, Any] | BaseException = await future
            except asyncio.CancelledError as exc:
                if not future.cancelled():
                    raise
                self._cancelled.add(label)
                reason = exc.args[0] if exc.args else None
                await self._runner.run(_cancel_remote, self._key, label, reason)
                return
            except Exception as exc:
                resolution = exc
            await self._runner.run(
                _resolve_remote, self._key, label, resolution
            )
        finally:
            live = self._registry._live_hooks
            if label in live and live[label][0] is future:
                del live[label]
            self._tasks.pop(label, None)

    async def aclose(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class RemoteAgent(agents.Agent):
    """An agent that runs its loop in the ambient runner, if there is one.

    Override ``loop`` as usual; it's the loop that runs in the worker.

    When the model is an :class:`~ai.external.ExternalHarness`, it is opened
    for the run if it is not already open (both locally and in a runner). In
    a runner, the harness, its session, its CLI, and all tools run in the
    worker; ``harness.session.id`` and ``harness.session.messages`` sync back
    as JSON, and ``harness.session.send()`` / ``interrupt()`` forward to the
    worker while the remote run is active.
    """

    async def _loop(
        self, context: agents.Context
    ) -> AsyncGenerator[events.AgentEvent]:
        runner = runner_._runner.get()
        if runner is None or runner_._in_runner.get():
            async with _open_if_external(context.model):
                async with contextlib.aclosing(self.loop(context)) as stream:
                    async for event in stream:
                        yield event
            return
        harness = (
            context.model
            if isinstance(context.model, external.ExternalHarness)
            else None
        )
        if harness is not None and harness.session._stream_lock.locked():
            raise external.ExternalHarnessError(
                "an external harness runs one stream() at a time"
            )
        key = uuid.uuid4().hex
        bridge = _HookBridge(runner, key)
        tools = messages_.tool_context(self._tools)
        items = pydantic.TypeAdapter[
            events.AgentEvent | _Added | _SessionSync | _ExternalError
        ](events.AgentEvent | _Added | _SessionSync | _ExternalError)
        streaming = {
            t.name: (
                t.aggregator,
                pydantic.TypeAdapter(agent_._item_type(t.fn)),
            )
            for t in self._tools
            if t.aggregator is not None
        }
        lock: contextlib.AbstractAsyncContextManager[Any] = (
            harness.session._stream_lock
            if harness is not None
            else contextlib.nullcontext()
        )
        synced = False
        async with lock:
            if harness is not None:
                harness.session._remote = _RemoteSessionControl(runner, key)
            try:
                async with runner.iterate(
                    _remote_loop, self, context, key, free_running=True
                ) as s:
                    async for data in s:
                        item = items.validate_python(data, context=tools)
                        if isinstance(item, _Added):
                            context.messages.extend(item.messages)
                            continue
                        if isinstance(item, _SessionSync):
                            if harness is not None:
                                harness.session.id = item.session_id
                                harness.session.messages = list(
                                    item.session_messages
                                )
                                synced = True
                            continue
                        if isinstance(item, _ExternalError):
                            raise _reconstruct_external_error(item)
                        if (
                            isinstance(item, events.PartialToolCallResult)
                            and item.label is None
                            and item.tool_name in streaming
                        ):
                            factory, adapter = streaming[item.tool_name]
                            item = item.model_copy(
                                update={
                                    "aggregator_factory": factory,
                                    "value": adapter.validate_python(
                                        item.value
                                    ),
                                }
                            )
                        if not isinstance(
                            item, events.HookEvent
                        ) or bridge.forward(item):
                            yield item
            finally:
                if harness is not None:
                    harness.session._remote = None
                await bridge.aclose()
                if not synced and harness is not None:
                    with contextlib.suppress(Exception):
                        async with asyncio.timeout(_REMOTE_CLOSE_TIMEOUT):
                            sync_data = await runner.run(_wait_closed, key)
                        if sync_data is not None:
                            sync = _SessionSync.model_validate(
                                sync_data, context=tools
                            )
                            harness.session.id = sync.session_id
                            harness.session.messages = list(
                                sync.session_messages
                            )
