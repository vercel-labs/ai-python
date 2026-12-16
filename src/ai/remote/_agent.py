"""`RemoteAgent`: an agent whose loop runs in the ambient runner."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import uuid
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Sequence,
)
from typing import Any, cast

import pydantic

from .. import agents, models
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


@dataclasses.dataclass
class _State:
    """A state that the worker copy of the model sent."""

    state: dict[str, pydantic.JsonValue]


# The hook registries of the loops running in this process, by key, so
# that hooks can be resolved and cancelled from the other side.
_registries: dict[str, hooks_.HookRegistry] = {}

# The worker copies of the models that moved, by the key of the run, so
# that the host can call them.
_models: dict[str, runner_.RemoteModelLike] = {}


@contextlib.asynccontextmanager
async def _open_copy(
    model: object, key: str
) -> AsyncIterator[Callable[[], dict[str, pydantic.JsonValue] | None]]:
    """Run in the worker: open the copy of a model that moves."""
    if not isinstance(model, runner_.RemoteModelLike):
        yield lambda: None
        return
    async with model.open_remote() as changed:
        _models[key] = model
        try:
            yield changed
        finally:
            del _models[key]


async def _call_copy[M, *Ts](
    key: str, func: Callable[[M, *Ts], Awaitable[None]], args: tuple[*Ts]
) -> None:
    if (model := _models.get(key)) is None:
        raise RuntimeError("the remote run ended")
    await func(cast("M", model), *args)


@dataclasses.dataclass(frozen=True)
class _Call:
    """A `runner_.RemoteCall` to the worker copy of one run's model."""

    runner: runner_.RunnerLike
    key: str

    async def __call__[M, *Ts](
        self, func: Callable[[M, *Ts], Awaitable[None]], /, *args: *Ts
    ) -> None:
        await self.runner.run(_call_copy, self.key, func, args)


async def _remote_loop(
    agent: RemoteAgent, context: agents.Context, key: str
) -> AsyncGenerator[events.AgentEvent | _Added | _State | dict[str, Any]]:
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
    try:
        async with (
            _open_copy(context.model, key) as changed,
            contextlib.aclosing(runtime_.run(agent.loop(context))) as stream,
        ):
            try:
                async for event in stream:
                    if not isinstance(event, _Added) and event.replay:
                        # Not serialized with the event, but validated.
                        yield {
                            **event.model_dump(mode="json"),
                            "replay": True,
                        }
                    else:
                        yield event
                    if (state := changed()) is not None:
                        yield _State(state)
            except Exception:
                if (state := changed()) is not None:
                    yield _State(state)
                raise
            if (state := changed()) is not None:
                yield _State(state)
    finally:
        del _registries[key]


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
    A model that implements :class:`~ai.remote.RemoteModelLike` goes with it.
    """

    async def _loop(
        self, context: agents.Context
    ) -> AsyncGenerator[events.AgentEvent]:
        runner = runner_._runner.get()
        if runner is None or runner_._in_runner.get():
            async with contextlib.aclosing(self.loop(context)) as stream:
                async for event in stream:
                    yield event
            return
        key = uuid.uuid4().hex
        bridge = _HookBridge(runner, key)
        tools = messages_.tool_context(self._tools)
        items = pydantic.TypeAdapter[events.AgentEvent | _Added | _State](
            events.AgentEvent | _Added | _State
        )
        model = context.model
        moving = model if isinstance(model, runner_.RemoteModelLike) else None
        streaming = {
            t.name: (
                t.aggregator,
                pydantic.TypeAdapter(agent_._item_type(t.fn)),
            )
            for t in self._tools
            if t.aggregator is not None
        }
        try:
            async with (
                moving.bind_remote(_Call(runner, key))
                if moving is not None
                else contextlib.nullcontext(),
                runner.iterate(
                    _remote_loop, self, context, key, free_running=True
                ) as s,
            ):
                async for data in s:
                    item = items.validate_python(data, context=tools)
                    if isinstance(item, _Added):
                        context.messages.extend(item.messages)
                        continue
                    if isinstance(item, _State):
                        if moving is None:
                            raise RuntimeError(
                                "the worker sent a state for a model "
                                "that does not move"
                            )
                        moving.load_remote_state(item.state, self._tools)
                        continue
                    if (
                        isinstance(item, events.PartialToolCallResult)
                        and item.label is None
                        and item.tool_name in streaming
                    ):
                        factory, adapter = streaming[item.tool_name]
                        item = item.model_copy(
                            update={
                                "aggregator_factory": factory,
                                "value": adapter.validate_python(item.value),
                            }
                        )
                    if not isinstance(item, events.HookEvent) or bridge.forward(
                        item
                    ):
                        yield item
        finally:
            await bridge.aclose()
