from __future__ import annotations

import contextlib
import os
import stat
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest

from ai.remote import vercel


class _FakeBatch:
    def __init__(self, written: dict[str, tuple[bytes, int]]) -> None:
        self._written = written

    def write_bytes(self, path: str, data: bytes, *, mode: int) -> None:
        self._written[path] = (data, mode)


class _FakeFS:
    def __init__(self) -> None:
        self.dirs: list[str] = []
        self.written: dict[str, tuple[bytes, int]] = {}

    async def mkdir(self, path: str) -> None:
        self.dirs.append(path)

    @contextlib.asynccontextmanager
    async def batch(self, *, cwd: str) -> AsyncIterator[_FakeBatch]:
        yield _FakeBatch(self.written)


class _FakeBox:
    def __init__(self) -> None:
        self.fs = _FakeFS()


def _make_tree(tmp_path: Path) -> Path:
    outside = tmp_path / "outside.txt"
    outside.write_text("host-secret")

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "nested.txt").write_text("nested-secret")

    src = tmp_path / "project"
    src.mkdir()

    regular = src / "app.py"
    regular.write_bytes(b"print('hi')\n")
    regular.chmod(0o755)

    (src / ".env").write_text("API_KEY=secret")
    (src / "link_outside.txt").symlink_to(outside)
    (src / "link_env.txt").symlink_to(src / ".env")
    (src / "link_dir").symlink_to(outside_dir)

    inner_dir = src / "real_dir"
    inner_dir.mkdir()
    (inner_dir / "inside.txt").write_text("inside")
    (src / "link_inner_dir").symlink_to(inner_dir)

    return src


async def test_sync_dir_skips_symlinks_and_symlinked_dirs(
    tmp_path: Path,
) -> None:
    src = _make_tree(tmp_path)
    box = _FakeBox()

    await vercel.sync_dir(cast("Any", box), src, "workspace")

    assert set(box.fs.written) == {"app.py", "real_dir/inside.txt"}
    data, mode = box.fs.written["app.py"]
    assert data == b"print('hi')\n"
    assert mode == stat.S_IMODE((src / "app.py").stat().st_mode)


async def test_sync_paths_skips_symlinks_and_symlinked_dirs(
    tmp_path: Path,
) -> None:
    src = _make_tree(tmp_path)
    box = _FakeBox()

    await vercel.sync_paths(
        cast("Any", box),
        src,
        "workspace",
        [
            "app.py",
            "link_outside.txt",
            "link_env.txt",
            "link_dir/nested.txt",
            "link_inner_dir/inside.txt",
            "../outside.txt",
        ],
    )

    assert set(box.fs.written) == {"app.py"}
    data, mode = box.fs.written["app.py"]
    assert data == b"print('hi')\n"
    assert mode == stat.S_IMODE((src / "app.py").stat().st_mode)


async def test_sync_dir_without_o_nofollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    src = _make_tree(tmp_path)
    box = _FakeBox()

    await vercel.sync_dir(cast("Any", box), src, "workspace")

    assert set(box.fs.written) == {"app.py", "real_dir/inside.txt"}
    data, mode = box.fs.written["app.py"]
    assert data == b"print('hi')\n"
    assert mode == stat.S_IMODE((src / "app.py").stat().st_mode)
