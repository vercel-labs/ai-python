"""Wire format and error handling shared between runner and worker."""

from __future__ import annotations

import builtins
import struct
import traceback
from typing import Any

import pydantic_core

LENGTH = struct.Struct(">Q")

WORKER_MODULE = "ai.remote.worker"


class RemoteError(Exception):
    """An exception raised in the worker that has no builtin type."""


def encode_reply(request_id: int, status: str, value: Any) -> bytes:
    """Frame a reply; raises if ``value`` can't be serialized."""
    data = pydantic_core.to_json([request_id, status, value])
    return LENGTH.pack(len(data)) + data


def format_error(exc: BaseException) -> dict[str, str]:
    cls = type(exc)
    name = cls.__qualname__
    if cls.__module__ != "builtins":
        name = f"{cls.__module__}.{name}"
    return {
        "type": name,
        "message": str(exc),
        "traceback": "".join(traceback.format_exception(exc)),
    }


def unwrap_reply(reply: tuple[str, Any]) -> Any:
    status, value = reply
    if status != "err":
        return value
    name, message = str(value["type"]), str(value["message"])
    exc: Exception = RemoteError(f"{name}: {message}")
    cls = getattr(builtins, name, None)
    if isinstance(cls, type) and issubclass(cls, Exception):
        try:
            exc = cls(message)
        except Exception:
            pass
    exc.add_note(f"Remote traceback:\n{value['traceback']}")
    raise exc
