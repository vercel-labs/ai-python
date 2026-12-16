"""Run tools, or an agent's whole loop, in a runner.

A runner runs functions somewhere else, such as in another process or
a sandbox; anything with ``run`` and ``iterate`` methods will do (see
:class:`RunnerLike`).  Make one ambient with :func:`use_runner`::

    async with ai.remote.use_runner(runner):
        async with agent.run(model, messages) as stream:
            ...

Then a tool declared with ``execution_strategy="remote"`` or
``"remote-enabled"`` runs in the worker, and a :class:`RemoteAgent`
runs its whole loop there, tools included; events, messages added to
the context, and hooks come back, and hooks are resolved or cancelled
here as usual.  Code running in the worker runs every tool in place.
With no ambient runner, everything runs here, except that a
``"remote"`` tool fails.

The agent, its context and its tools are pickled to the worker, so
they must be picklable there.  Nothing the worker sends is unpickled,
since what runs there may not be trusted: events and tool results come
back as JSON and are validated here, tool results against the tool's
return type.  A tool without one gets its result as plain JSON data.

A model that implements :class:`RemoteModelLike` moves with a
:class:`RemoteAgent`: its copy in the worker lives for the run, the
host reaches it with a :class:`RemoteCall`, and its state comes back
as JSON.  ``ai.stream`` and ``ai.Agent`` leave every model here.

Get a runner for a place: :class:`LocalRunner` starts a worker process
on this machine, and :class:`VercelSandboxRunner` starts one in a Vercel
Sandbox.  For another place, subclass :class:`Runner` and implement
``connect()``, which starts ``python -m ai.remote.worker`` there and
yields its stdin and stdout.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ..agents.runner import (
    RemoteCall,
    RemoteIterator,
    RemoteModelLike,
    RunnerLike,
    use_runner,
)
from ._agent import RemoteAgent, with_resolved_key
from ._protocol import RemoteError

if TYPE_CHECKING:
    from ._runner import Runner  # noqa: TC004
    from .local import LocalRunner  # noqa: TC004
    from .vercel import VercelSandboxRunner  # noqa: TC004

__all__ = [
    "LocalRunner",
    "RemoteAgent",
    "RemoteCall",
    "RemoteError",
    "RemoteIterator",
    "RemoteModelLike",
    "Runner",
    "RunnerLike",
    "VercelSandboxRunner",
    "use_runner",
    "with_resolved_key",
]

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "LocalRunner": (".local", "LocalRunner"),
    "Runner": ("._runner", "Runner"),
    "VercelSandboxRunner": (".vercel", "VercelSandboxRunner"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        module_name, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
