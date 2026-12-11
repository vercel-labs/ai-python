"""Run functions in a Vercel sandbox, in an :mod:`ai.remote` worker.

Needs the ``sandbox`` extra: ``pip install 'ai[sandbox]'``.
"""

from __future__ import annotations

import base64
import importlib.metadata
import os
import posixpath
import shlex
import stat
import subprocess
import sys
import tomllib
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager, suppress
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream
from vercel.sandbox import SandboxApiError, SandboxStdinError

from .. import _protocol, _runner, _util

if TYPE_CHECKING:
    from vercel.sandbox import Command, Sandbox

__all__ = [
    "Base64ByteReceiveStream",
    "VercelSandboxRunner",
    "project_paths",
    "sync_dir",
    "sync_paths",
    "sync_workspace",
]

type StrPath = str | PathLike[str]


async def sync_dir(box: Sandbox, src_dir: StrPath, target_dir: str) -> None:
    """Copy a local directory to a sandbox.

    Skips .venv*, .env*, .git, .tau, symlinks, and files reached through
    symlinked directories below ``src_dir``.
    """
    await sync_paths(box, src_dir, target_dir, _walk(Path(src_dir)))


def _has_symlink(src: Path, rel: Path) -> bool:
    cur = src
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _read_regular_file(
    src: Path, src_resolved: Path, rel: Path
) -> tuple[bytes, int] | None:
    if rel.is_absolute() or os.pardir in rel.parts:
        return None
    if _has_symlink(src, rel):
        return None
    path = src / rel
    if not path.resolve().is_relative_to(src_resolved):
        return None
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        with os.fdopen(fd, "rb") as f:
            fd = -1
            return f.read(), stat.S_IMODE(st.st_mode)
    finally:
        if fd >= 0:
            os.close(fd)


def _walk(src: Path) -> list[Path]:
    paths = []
    for root, dirs, files in os.walk(src):
        root_path = Path(root)
        dirs[:] = [
            d
            for d in dirs
            if not _skipped(d) and not (root_path / d).is_symlink()
        ]
        for name in files:
            if not _skipped(name) and not (root_path / name).is_symlink():
                paths.append((root_path / name).relative_to(src))
    return paths


async def sync_paths(
    box: Sandbox, src_dir: StrPath, target_dir: str, paths: Iterable[StrPath]
) -> None:
    """Copy the given paths, relative to ``src_dir``, to a sandbox.

    Paths that aren't regular files inside ``src_dir``, symlinks, or paths
    through symlinked directories below ``src_dir`` are skipped.
    """
    src = Path(src_dir)
    src_resolved = src.resolve()
    await box.fs.mkdir(target_dir)
    async with box.fs.batch(cwd=target_dir) as batch:
        for rel in paths:
            rel_path = Path(rel)
            loaded = _read_regular_file(src, src_resolved, rel_path)
            if loaded is None:
                continue
            data, mode = loaded
            batch.write_bytes(rel_path.as_posix(), data, mode=mode)


def project_paths(src_dir: StrPath) -> list[Path]:
    """List a project's files: what git lists, else what ``sync_dir`` copies.

    Git lists tracked files and untracked ones it doesn't ignore; of
    those, what ``sync_dir`` would skip is still skipped.  The paths are
    relative to ``src_dir``, for ``sync_paths``.
    """
    try:
        listed = subprocess.run(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            cwd=src_dir,
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return _walk(Path(src_dir))
    src = Path(src_dir)
    paths: list[Path] = []
    for p in os.fsdecode(listed).split("\0"):
        if not p:
            continue
        rel = Path(p)
        if not any(_skipped(part) for part in rel.parts) and not _has_symlink(
            src, rel
        ):
            paths.append(rel)
    return paths


async def sync_workspace(
    box: Sandbox, src_dir: StrPath, target_dir: str
) -> dict[str, str]:
    """Copy a uv project to a sandbox, with its local path sources.

    Each path source goes where its relative path puts it from
    ``target_dir``, with the files ``project_paths`` lists.  That leaves out
    ``.git``, so for a source versioned by ``uv-dynamic-versioning``, the
    returned env sets the version to the one installed here; only one
    source can be.
    """
    await sync_dir(box, src_dir, target_dir)
    env: dict[str, str] = {}
    for name, path in _path_sources(Path(src_dir)):
        if path.is_absolute():
            raise ValueError(f"path source {name} is absolute: {path}")
        remote = posixpath.normpath(posixpath.join(target_dir, path.as_posix()))
        if remote == os.pardir or remote.startswith(os.pardir + "/"):
            raise ValueError(f"path source {name} is outside the sandbox")
        local = Path(src_dir, path)
        await sync_paths(box, local, remote, project_paths(local))
        if "uv-dynamic-versioning" in _pyproject(local).get("tool", {}):
            if _VERSION_BYPASS in env:
                raise ValueError(
                    "more than one path source uses uv-dynamic-versioning"
                )
            env[_VERSION_BYPASS] = importlib.metadata.version(name)
    return env


_VERSION_BYPASS = "UV_DYNAMIC_VERSIONING_BYPASS"


def _pyproject(project_dir: Path) -> dict[str, Any]:
    with open(project_dir / "pyproject.toml", "rb") as f:
        return tomllib.load(f)


def _path_sources(project_dir: Path) -> list[tuple[str, Path]]:
    sources = _pyproject(project_dir).get("tool", {}).get("uv", {})
    found = []
    for name, entry in sources.get("sources", {}).items():
        for source in entry if isinstance(entry, list) else [entry]:
            if "path" in source:
                found.append((name, Path(source["path"])))
    return found


def _skipped(name: str) -> bool:
    return name.startswith((".venv", ".env")) or name in (".git", ".tau")


def _remote_main(main_path: StrPath | None, src_dir: StrPath) -> str | None:
    """Where ``main_path``, or by default ``__main__``, is in the copy.

    By default, a ``__main__`` outside ``src_dir``, such as an installed
    script, isn't loaded.
    """
    explicit = main_path is not None
    if main_path is None:
        main_path = getattr(sys.modules["__main__"], "__file__", None)
        if main_path is None:
            return None
    remote_main = Path(os.path.relpath(main_path, src_dir))
    if remote_main.parts[0] == os.pardir:
        if explicit:
            raise ValueError(f"{main_path} is not inside {src_dir}")
        return None
    if any(_skipped(part) for part in remote_main.parts):
        if explicit:
            raise ValueError(f"{main_path} is not copied to the sandbox")
        return None
    return remote_main.as_posix()


# Sandbox command output doesn't yet pass arbitrary bytes through intact, so
# the worker's stdout is piped through this, which base64-encodes each chunk
# onto its own line.
_BASE64_CHUNK = 65536
_BASE64_ENCODER = f"""\
import base64, sys
while data := sys.stdin.buffer.read1({_BASE64_CHUNK}):
    sys.stdout.buffer.write(base64.b64encode(data) + b"\\n")
    sys.stdout.buffer.flush()
"""


def _project_path(
    target_dir: str, cwd: str, base_dir: str | None = None
) -> str:
    if posixpath.isabs(target_dir):
        return target_dir
    if not posixpath.isabs(cwd):
        return posixpath.relpath(target_dir, cwd)
    if base_dir is not None and posixpath.isabs(base_dir):
        return posixpath.normpath(posixpath.join(base_dir, target_dir))
    raise ValueError(
        "target_dir must be absolute when cwd is absolute "
        "and box.cwd is unknown"
    )


def _uv_args(*, project_dir: str | None = None, sync: bool = True) -> list[str]:
    worker = ["python", "-m", _protocol.WORKER_MODULE]
    args = ["uv", "run"]
    if project_dir is not None:
        args.extend(["--project", project_dir])
    if not sync:
        args.extend(["--no-sync", "--offline"])
    return [*args, "--python", _python_version(), *worker]


def _python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _worker_script(*, project_dir: str | None = None, sync: bool = True) -> str:
    worker = shlex.join(_uv_args(project_dir=project_dir, sync=sync))
    encoder_args = ["uv", "run", "--no-project"]
    if not sync:
        encoder_args.append("--offline")
    encoder = shlex.join(
        [
            *encoder_args,
            *["--python", _python_version()],
            *["python", "-c", _BASE64_ENCODER],
        ]
    )
    return f"set -o pipefail; {worker} | {encoder}"


class Base64ByteReceiveStream(ByteReceiveStream):
    """Decode newline-terminated base64 lines from a byte stream."""

    def __init__(self, stream: ByteReceiveStream) -> None:
        self._stream = stream
        self._lines = b""
        self._data = b""
        self._eof = False

    async def receive(self, max_bytes: int = 65536) -> bytes:
        while not self._data:
            line, newline, rest = self._lines.partition(b"\n")
            if len(line) > 2 * _BASE64_CHUNK:
                raise ValueError("worker sent an overlong base64 line")
            if newline:
                self._lines = rest
            elif self._eof:
                self._lines = b""
                if not line.strip():
                    raise anyio.EndOfStream
            else:
                try:
                    self._lines += await self._stream.receive()
                except anyio.EndOfStream:
                    self._eof = True
                continue
            self._data = base64.b64decode(line.strip(), validate=True)
        data, self._data = self._data[:max_bytes], self._data[max_bytes:]
        return data

    async def aclose(self) -> None:
        await self._stream.aclose()


_STDERR_TAIL = 65536


class VercelSandboxRunner(_runner.Runner):
    """A runner backed by a worker in a Vercel sandbox, run with ``uv run``.

    ``src_dir`` is a uv project that depends on ``ai`` and is copied to the
    sandbox with :func:`sync_workspace` when ``sync`` is true (default).
    ``main_path`` is a local path inside it, loaded as ``__main__`` in the
    worker so that functions defined there can be sent; it defaults to the
    local ``__main__``, when that's inside ``src_dir``.  Set ``sync=False``
    to attach without re-uploading, and ``cwd`` to run the worker in a
    directory separate from ``target_dir``.
    """

    def __init__(
        self,
        box: Sandbox,
        main_path: StrPath | None = None,
        *,
        src_dir: StrPath = ".",
        target_dir: str = "workspace",
        cwd: str | None = None,
        sync: bool = True,
        env: dict[str, str] | None = None,
        max_reply_bytes: int = _runner.DEFAULT_MAX_REPLY_BYTES,
        max_buffered_bytes: int = _runner.DEFAULT_MAX_BUFFERED_BYTES,
    ) -> None:
        project_dir = (
            None if cwd is None else _project_path(target_dir, cwd, box.cwd)
        )
        remote_main = _remote_main(main_path, src_dir)
        if remote_main is not None and project_dir is not None:
            remote_main = posixpath.join(project_dir, remote_main)
        super().__init__(
            remote_main,
            max_reply_bytes=max_reply_bytes,
            max_buffered_bytes=max_buffered_bytes,
        )
        self._box = box
        self._src_dir = src_dir
        self._target_dir = target_dir
        self._cwd = cwd
        self._sync = sync
        self._project_dir = project_dir
        self._env = env
        self._cmd: Command | None = None
        self._stderr = bytearray()
        self._stderr_done = anyio.Event()

    @asynccontextmanager
    async def connect(
        self,
    ) -> AsyncIterator[tuple[ByteSendStream, ByteReceiveStream]]:
        """Sync workspace (if enabled), start the worker, stop on exit."""
        work_dir = self._target_dir if self._cwd is None else self._cwd
        sync_env = (
            await sync_workspace(self._box, self._src_dir, self._target_dir)
            if self._sync
            else {}
        )
        cmd = await self._box.create_command(
            "bash",
            [
                "-c",
                _worker_script(project_dir=self._project_dir, sync=self._sync),
            ],
            cwd=work_dir,
            env={**sync_env, **(self._env or {})},
            stdin=subprocess.PIPE,
        )
        assert cmd.stdin is not None and cmd.stdout is not None
        raw_stderr = cmd.stderr
        assert raw_stderr is not None
        stdout = Base64ByteReceiveStream(cmd.stdout)
        stderr = bytearray()
        stderr_done = anyio.Event()
        self._cmd = cmd
        self._stderr = stderr
        self._stderr_done = stderr_done

        # The sandbox client buffers stderr until it's read, so it's read as it
        # comes, and only its end is kept.
        async def keep_stderr_tail() -> None:
            try:
                with suppress(Exception):
                    async for chunk in raw_stderr:
                        stderr.extend(chunk)
                        del stderr[:-_STDERR_TAIL]
            finally:
                stderr_done.set()

        task_group = anyio.create_task_group()
        await task_group.__aenter__()
        task_group.start_soon(keep_stderr_tail)
        try:
            try:
                yield cmd.stdin, stdout
            except BaseException:
                await _util.protected(cmd.kill())
                raise
            stdin = cmd.stdin

            async def stop() -> None:
                await stdin.aclose()
                with anyio.move_on_after(_runner._CLOSE_TIMEOUT) as scope:
                    await cmd.wait()
                if scope.cancelled_caught:
                    await cmd.kill()

            try:
                await _util.protected(stop())
            except (SandboxApiError, SandboxStdinError) as exc:
                # The sandbox may have stopped, as at its execution time limit.
                if not _session_gone(exc):
                    raise
            await stdout.aclose()
        finally:
            task_group.cancel_scope.cancel()
            await task_group.__aexit__(None, None, None)
            await raw_stderr.aclose()

    async def exit_message(self) -> str:
        if self._cmd is None:
            return await super().exit_message()
        returncode = await self._cmd.wait()
        await self._stderr_done.wait()
        text = self._stderr.decode(errors="replace")
        return f"worker exited with {returncode}\n{text}"


def _session_gone(exc: SandboxApiError | SandboxStdinError) -> bool:
    """Whether ``exc`` says the sandbox's session is gone (HTTP 410)."""
    cause = exc.cause if isinstance(exc, SandboxStdinError) else exc
    return isinstance(cause, SandboxApiError) and cause.status_code == 410
