"""Copy a directory tree in and out of a Vercel Sandbox using `box.fs` only.

Uses `vercel.sandbox` directly (no `ai` imports): uploads a tree with
`box.fs.batch`, creates a binary artifact inside the VM, and downloads the tree
back with `box.fs.listdir` and `box.fs.read_bytes`.

Requires `ai[sandbox]` and Vercel credentials in the environment (load
`.env.local` from a linked project for `VERCEL_OIDC_TOKEN`, or set
`VERCEL_TOKEN`, `VERCEL_TEAM_ID`, and `VERCEL_PROJECT_ID`).

Run with:
    uv run examples/sandbox/vercel_files.py
"""

from __future__ import annotations

import asyncio
import hashlib
import pathlib
import posixpath
import stat
import tempfile
import time
from contextlib import suppress
from typing import Any


async def copy_tree_in(
    box: Any, local_dir: pathlib.Path, remote_dir: str
) -> int:
    await box.fs.mkdir(remote_dir)
    count = 0
    async with box.fs.batch(cwd=remote_dir) as batch:
        for path in sorted(local_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(local_dir).as_posix()
                batch.write_bytes(
                    rel,
                    path.read_bytes(),
                    mode=stat.S_IMODE(path.stat().st_mode),
                )
                count += 1
    return count


async def copy_tree_out(
    box: Any, remote_dir: str, local_dir: pathlib.Path
) -> int:
    local_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    stack = [remote_dir]
    while stack:
        cur = stack.pop()
        for entry in await box.fs.listdir(cur):
            rpath = posixpath.join(cur, entry.path)
            rel = posixpath.relpath(rpath, remote_dir)
            lpath = local_dir / rel
            if entry.kind == "directory":
                lpath.mkdir(parents=True, exist_ok=True)
                stack.append(rpath)
            elif entry.kind == "file":
                lpath.parent.mkdir(parents=True, exist_ok=True)
                lpath.write_bytes(await box.fs.read_bytes(rpath))
                count += 1
    return count


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def main() -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    name = f"aipy-proto-files-{int(time.time())}"
    box: Any = None
    with tempfile.TemporaryDirectory(prefix="aipy_vercel_files_") as td:
        root = pathlib.Path(td)
        src_dir = root / "in"
        dst_dir = root / "out"
        (src_dir / "nested").mkdir(parents=True)
        (src_dir / "hello.txt").write_text("hello from host\n")
        in_bin = bytes(range(256)) * 32
        (src_dir / "nested" / "in.bin").write_bytes(in_bin)

        try:
            box = await vsb.create_sandbox(
                name=name, persistent=False, execution_time_limit=300
            )
            n_in = await copy_tree_in(box, src_dir, "/vercel/tree")
            await box.run_command(
                "python3",
                [
                    "-c",
                    (
                        "import pathlib; "
                        "pathlib.Path('/vercel/tree/out.bin').write_bytes("
                        "bytes(reversed(range(256))) * 16)"
                    ),
                ],
                check=True,
            )
            n_out = await copy_tree_out(box, "/vercel/tree", dst_dir)
            assert _sha256(src_dir / "nested" / "in.bin") == _sha256(
                dst_dir / "nested" / "in.bin"
            )
            assert (dst_dir / "out.bin").read_bytes() == bytes(
                reversed(range(256))
            ) * 16
            print(f"uploaded={n_in} downloaded={n_out} (sha256 verified)")
        finally:
            if box is not None:
                with suppress(Exception):
                    await box.stop()
                with suppress(Exception):
                    await box.destroy(delete_orphan_snapshots=True)


if __name__ == "__main__":
    asyncio.run(main())
