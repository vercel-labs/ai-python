from __future__ import annotations

import contextlib
import shlex
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import anyio
import pytest
from anyio.abc import ByteReceiveStream, ByteSendStream

from ai import remote
from ai.remote import vercel as remote_vercel


class _NullSendStream(ByteSendStream):
    async def send(self, item: bytes) -> None:
        pass

    async def send_eof(self) -> None:
        pass

    async def aclose(self) -> None:
        pass


class _EmptyReceiveStream(ByteReceiveStream):
    async def receive(self, max_bytes: int = 65536) -> bytes:
        raise anyio.EndOfStream

    async def aclose(self) -> None:
        pass


class _FakeCommand:
    def __init__(self) -> None:
        self.stdin = _NullSendStream()
        self.stdout = _EmptyReceiveStream()
        self.stderr = _EmptyReceiveStream()

    async def wait(self) -> int:
        return 0

    async def kill(self) -> None:
        pass


class _FakeBatch:
    def __init__(self, written: list[tuple[str, str]]) -> None:
        self._written = written

    def write_bytes(self, rel: str, data: bytes, *, mode: int = 0o644) -> None:
        self._written.append((rel, f"{len(data)}:{mode}"))


class _FakeFS:
    def __init__(self) -> None:
        self.mkdirs: list[str] = []
        self.written: list[tuple[str, str]] = []

    async def mkdir(self, path: str) -> None:
        self.mkdirs.append(path)

    @contextlib.asynccontextmanager
    async def batch(self, *, cwd: str) -> AsyncIterator[_FakeBatch]:
        yield _FakeBatch(self.written)


class _FakeBox:
    def __init__(self, *, cwd: str | None = None) -> None:
        self.cwd = cwd
        self.fs = _FakeFS()
        self.commands: list[dict[str, Any]] = []

    async def create_command(
        self,
        cmd: str,
        args: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        stdin: Any = None,
    ) -> _FakeCommand:
        self.commands.append(
            {"cmd": cmd, "args": args, "cwd": cwd, "env": env, "stdin": stdin}
        )
        return _FakeCommand()


def _make_project(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    (tmp_path / "app.py").write_text("x = 1\n")
    return tmp_path


@pytest.mark.asyncio
async def test_vercel_runner_default_uploads(tmp_path: Path) -> None:
    proj = _make_project(tmp_path)
    box = _FakeBox()

    runner = remote.VercelSandboxRunner(
        cast("Any", box),
        src_dir=proj,
        target_dir="/vercel/agent",
    )
    async with runner.connect():
        pass

    assert box.fs.mkdirs == ["/vercel/agent"]
    assert {rel for rel, _ in box.fs.written} == {"pyproject.toml", "app.py"}
    assert len(box.commands) == 1
    assert box.commands[0]["cwd"] == "/vercel/agent"
    script = box.commands[0]["args"][1]
    assert "--no-sync" not in script
    assert "--project" not in script


@pytest.mark.asyncio
async def test_vercel_runner_skip_sync_and_separate_cwd(
    tmp_path: Path,
) -> None:
    proj = _make_project(tmp_path)
    box = _FakeBox()

    runner = remote.VercelSandboxRunner(
        cast("Any", box),
        src_dir=proj,
        target_dir="/vercel/agent",
        cwd="/vercel/work",
        sync=False,
        env={"FOO": "bar"},
    )
    async with runner.connect():
        pass

    assert box.fs.mkdirs == []
    assert box.fs.written == []
    assert len(box.commands) == 1
    assert box.commands[0]["cwd"] == "/vercel/work"
    assert box.commands[0]["env"] == {"FOO": "bar"}
    script = box.commands[0]["args"][1]
    assert "--project /vercel/agent" in script
    assert "--no-sync --offline" in script


@pytest.mark.asyncio
async def test_vercel_runner_default_matches_base_command(
    tmp_path: Path,
) -> None:
    proj = _make_project(tmp_path)
    box = _FakeBox(cwd="/vercel")

    runner = remote.VercelSandboxRunner(cast("Any", box), src_dir=proj)
    async with runner.connect():
        pass

    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    expected_worker = shlex.join(
        [
            "uv",
            "run",
            "--python",
            py,
            "python",
            "-m",
            "ai.remote.worker",
        ]
    )
    expected_encoder = shlex.join(
        [
            "uv",
            "run",
            "--no-project",
            "--python",
            py,
            "python",
            "-c",
            remote_vercel._BASE64_ENCODER,
        ]
    )
    assert box.commands == [
        {
            "cmd": "bash",
            "args": [
                "-c",
                f"set -o pipefail; {expected_worker} | {expected_encoder}",
            ],
            "cwd": "workspace",
            "env": {},
            "stdin": subprocess.PIPE,
        }
    ]


@pytest.mark.asyncio
async def test_vercel_runner_relative_target_with_absolute_cwd_uses_box_cwd(
    tmp_path: Path,
) -> None:
    proj = _make_project(tmp_path)
    box = _FakeBox(cwd="/vercel")

    runner = remote.VercelSandboxRunner(
        cast("Any", box),
        main_path=proj / "app.py",
        src_dir=proj,
        cwd="/vercel/work",
        sync=False,
    )
    assert runner._main_path == "/vercel/workspace/app.py"

    async with runner.connect():
        pass

    assert box.commands[0]["cwd"] == "/vercel/work"
    assert "--project /vercel/workspace" in box.commands[0]["args"][1]


@pytest.mark.asyncio
async def test_vercel_runner_relative_target_with_absolute_cwd_unknown_box_cwd(
    tmp_path: Path,
) -> None:
    proj = _make_project(tmp_path)
    box = _FakeBox(cwd=None)

    with pytest.raises(ValueError, match="target_dir must be absolute"):
        remote.VercelSandboxRunner(
            cast("Any", box),
            main_path=proj / "app.py",
            src_dir=proj,
            cwd="/vercel/work",
            sync=False,
        )

    assert box.fs.mkdirs == []
    assert box.commands == []


def test_vercel_runner_resolves_main_path_with_separate_cwd(
    tmp_path: Path,
) -> None:
    proj = _make_project(tmp_path)
    box = _FakeBox()

    r_default = remote.VercelSandboxRunner(
        cast("Any", box),
        main_path=proj / "app.py",
        src_dir=proj,
        target_dir="/vercel/agent",
    )
    assert r_default._main_path == "app.py"

    r_sep = remote.VercelSandboxRunner(
        cast("Any", box),
        main_path=proj / "app.py",
        src_dir=proj,
        target_dir="/vercel/agent",
        cwd="/vercel/work",
        sync=False,
    )
    assert r_sep._main_path == "/vercel/agent/app.py"
