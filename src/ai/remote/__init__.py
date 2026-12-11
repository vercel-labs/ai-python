"""Run tools, or an agent's whole loop, in a runner.

A runner runs functions somewhere else, such as in another process or
a sandbox; anything with ``run`` and ``iterate`` methods will do (see
:class:`Runner`).  Make one ambient with :func:`use_runner`::

    async with ai.remote.use_runner(runner):
        async with agent.run(model, messages) as stream:
            ...

Then a tool declared with ``execution_strategy="remote"`` or
``"remote-enabled"`` runs in the runner, and a :class:`RemoteAgent`
runs its whole loop there, tools included; events, messages added to
the context, and hooks come back, and hooks are resolved or cancelled
here as usual.  Code running in the runner runs every tool in place.
With no ambient runner, everything runs here, except that a
``"remote"`` tool fails.

The agent, its context and its tools are pickled to the runner, so
they must be picklable there.  Nothing the runner sends is unpickled,
since what runs there may not be trusted: events and tool results come
back as JSON and are validated here, tool results against the tool's
return type.  A tool without one gets its result as plain JSON data.
"""

from __future__ import annotations

from ..agents.runner import RemoteIterator, Runner, use_runner
from ._agent import RemoteAgent, with_resolved_key

__all__ = [
    "RemoteAgent",
    "RemoteIterator",
    "Runner",
    "use_runner",
    "with_resolved_key",
]
