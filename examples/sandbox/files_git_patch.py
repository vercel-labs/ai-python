"""Bring remote agent edits back to the host using `git diff --binary`.

A `RemoteAgent` edits tracked text and binary files and adds new files inside a
runner. The host pulls the changes as an ASCII `git diff --cached --binary`
patch and applies it locally with `git apply --binary`.

Run with:
    uv run examples/sandbox/files_git_patch.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import ai
from ai import remote
from ai.types import messages


@ai.tool(execution_strategy="remote")
async def edit_repo(repo_dir: str) -> str:
    """Edit tracked text and binary files and add new text and binary files."""
    root = Path(repo_dir)
    (root / "app.py").write_text(
        "def greet() -> str:\n    return 'hello from box'\n"
    )
    (root / "asset.bin").write_bytes(bytes(reversed(range(256))) * 4)
    (root / "notes.txt").write_text("added in runner\n")
    (root / "new.bin").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)))
    return "edited 2, added 2"


def _git_binary_diff(repo_dir: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
    out = subprocess.check_output(
        ["git", "diff", "--cached", "--binary"], cwd=repo_dir
    )
    return out.decode("ascii")


async def pull_git_changes(
    r: remote.Runner, remote_repo: str, host_repo: Path
) -> int:
    patch = await r.run(_git_binary_diff, remote_repo)
    if patch:
        subprocess.run(
            ["git", "apply", "--binary"],
            input=patch.encode("ascii"),
            cwd=host_repo,
            check=True,
        )
    return len(patch)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aipy_git_patch_") as td:
        root = Path(td)
        host_repo = root / "host_repo"
        box_repo = root / "box_repo"
        host_repo.mkdir()

        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "example",
            "GIT_AUTHOR_EMAIL": "example@example.com",
            "GIT_COMMITTER_NAME": "example",
            "GIT_COMMITTER_EMAIL": "example@example.com",
        }
        subprocess.run(["git", "init", "-q"], cwd=host_repo, check=True)
        (host_repo / "app.py").write_text(
            "def greet() -> str:\n    return 'hello'\n"
        )
        (host_repo / "asset.bin").write_bytes(bytes(range(256)) * 4)
        subprocess.run(["git", "add", "-A"], cwd=host_repo, check=True)
        subprocess.run(
            ["git", "commit", "-q", "--no-gpg-sign", "-m", "init"],
            cwd=host_repo,
            env=git_env,
            check=True,
        )
        subprocess.run(
            ["git", "clone", "-q", str(host_repo), str(box_repo)], check=True
        )

        call = messages.ToolCallPart(
            tool_call_id="c1",
            tool_name="edit_repo",
            tool_args=json.dumps({"repo_dir": str(box_repo)}),
        )
        model = ai.testing.FakeModel(
            [
                ai.user_message("edit the repo"),
                ai.assistant_message("editing", call),
                ai.assistant_message("done"),
            ]
        )
        agent = remote.RemoteAgent(tools=[edit_repo])

        async with remote.LocalRunner(main_path=__file__) as r:
            async with remote.use_runner(r):
                async with agent.run(
                    model, [ai.user_message("edit the repo")]
                ) as stream:
                    async for _ in stream:
                        pass
            patch_bytes = await pull_git_changes(r, str(box_repo), host_repo)

        for name in ("app.py", "asset.bin", "notes.txt", "new.bin"):
            assert _sha256(host_repo / name) == _sha256(box_repo / name)
        print(f"applied {patch_bytes}-byte binary patch; all files match")


if __name__ == "__main__":
    asyncio.run(main())
