"""Run tools, or an agent's whole loop, in a runner."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ..agents.runner import RemoteIterator, RunnerLike, use_runner
from ._agent import RemoteAgent, with_resolved_key
from ._protocol import RemoteError

if TYPE_CHECKING:
    from ._runner import Runner  # noqa: TC004
    from .local import LocalRunner  # noqa: TC004
    from .vercel import VercelSandboxRunner  # noqa: TC004

__all__ = [
    "LocalRunner",
    "RemoteAgent",
    "RemoteError",
    "RemoteIterator",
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
