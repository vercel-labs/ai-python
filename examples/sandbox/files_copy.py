"""Copy a directory tree in (obeying `.gitignore`) and out over a `Runner`.

Demonstrates:
1. Packing a git working tree (tracked + untracked, excluding ignored files)
   into a tar archive and unpacking it inside the runner.
2. Copying a tree with binary files out of the runner using raw `bytes`
   replies (`runner.run`).
3. Streaming a binary file out in chunks via `runner.iterate` (stays well
   below `max_reply_bytes` for large files).

Run with:
    uv run examples/sandbox/files_copy.py
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import subprocess
import tarfile
import tempfile
from collections.abc import Iterator
from pathlib import Path

from ai import remote


def _pack_git_tree(src: Path) -> bytes:
    out = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=src,
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        for rel in (p for p in os.fsdecode(out).split("\0") if p):
            path = src / rel
            if os.path.lexists(path):
                tf.add(path, arcname=rel)
    return buf.getvalue()


def _unpack_tar(archive: bytes, dest: str) -> list[str]:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tf:
        tf.extractall(dest, filter="data")
        return tf.getnames()


def _pack_tree(root: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        for p in sorted(Path(root).rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(root).as_posix())
    return buf.getvalue()


def _read_chunks(path: str, chunk_size: int = 16 * 1024) -> Iterator[bytes]:
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            yield chunk


async def copy_in(r: remote.Runner, src: Path, dest: str) -> list[str]:
    names: list[str] = await r.run(_unpack_tar, _pack_git_tree(src), dest)
    return names


async def copy_out_tree(
    r: remote.Runner, remote_dir: str, local_dir: Path
) -> None:
    raw = await r.run(_pack_tree, remote_dir)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
        tf.extractall(local_dir, filter="data")


async def copy_out_file_stream(
    r: remote.Runner, remote: str, local: Path
) -> None:
    with open(local, "wb") as f:
        async with r.iterate(_read_chunks, remote, free_running=True) as stream:
            async for chunk in stream:
                f.write(chunk)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aipy_files_copy_") as td:
        root = Path(td)
        host_src = root / "host_src"
        box_dst = root / "box_dst"
        host_out = root / "host_out"
        host_src.mkdir()
        box_dst.mkdir()
        host_out.mkdir()

        subprocess.run(["git", "init", "-q"], cwd=host_src, check=True)
        (host_src / ".gitignore").write_text("*.ignored\n.env\n")
        (host_src / "README.md").write_text("hello world\n")
        (host_src / "data.bin").write_bytes(bytes(range(256)) * 64)
        (host_src / "secret.ignored").write_text("do not copy")
        (host_src / ".env").write_text("API_KEY=nope")
        subprocess.run(
            ["git", "add", ".gitignore", "README.md"], cwd=host_src, check=True
        )

        async with remote.LocalRunner(main_path=__file__) as r:
            names = await copy_in(r, host_src, str(box_dst))
            print(f"copied in: {sorted(names)}")
            assert not (box_dst / "secret.ignored").exists()
            assert not (box_dst / ".env").exists()

            await copy_out_tree(r, str(box_dst), host_out)
            assert _sha256(host_src / "data.bin") == _sha256(
                host_out / "data.bin"
            )
            print("copied tree out: sha256 verified")

            streamed = root / "streamed.bin"
            await copy_out_file_stream(r, str(box_dst / "data.bin"), streamed)
            assert _sha256(host_src / "data.bin") == _sha256(streamed)
            print("streamed binary file out: sha256 verified")


if __name__ == "__main__":
    asyncio.run(main())
