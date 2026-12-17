"""Wire format and error handling shared between runner and worker."""

from __future__ import annotations

import builtins
import json
import struct
import traceback
from typing import Any

import pydantic_core

LENGTH = struct.Struct(">Q")
_BINARY_HEADER = struct.Struct(">BQ")
_KIND_JSON = 0
_KIND_BYTES = 1
_KIND_YIELD_BYTES = 2

WORKER_MODULE = "ai.remote.worker"


class RemoteError(Exception):
    """An exception raised in the worker that has no builtin type."""


def encode_reply(request_id: int, status: str, value: Any) -> bytes:
    """Frame a reply; raises if ``value`` can't be serialized."""
    if status == "ok" and isinstance(value, bytes):
        data = _BINARY_HEADER.pack(_KIND_BYTES, request_id) + value
    elif (
        status == "ok"
        and isinstance(value, tuple)
        and len(value) == 2
        and value[0] == "yield"
        and isinstance(value[1], bytes)
    ):
        data = _BINARY_HEADER.pack(_KIND_YIELD_BYTES, request_id) + value[1]
    else:
        data = b"\x00" + pydantic_core.to_json([request_id, status, value])
    return LENGTH.pack(len(data)) + data


def decode_reply(data: bytes) -> tuple[int, str, Any]:
    if not data:
        raise ValueError("empty reply frame")
    kind = data[0]
    if kind == _KIND_JSON:
        request_id, status, value = json.loads(data[1:])
        return request_id, status, value
    _, request_id = _BINARY_HEADER.unpack_from(data)
    raw = data[_BINARY_HEADER.size :]
    if kind == _KIND_BYTES:
        return request_id, "ok", raw
    if kind == _KIND_YIELD_BYTES:
        return request_id, "ok", ("yield", raw)
    raise ValueError(f"unknown reply kind: {kind}")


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
