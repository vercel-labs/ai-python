"""Install the Claude Code CLI once, snapshot, and boot warm sandboxes.

1. Creates a base sandbox, installs `@anthropic-ai/claude-code` via `npm`, and
   syncs the Python project once via `VercelSandboxRunner`.
2. Takes a snapshot with `box.snapshot()`.
3. Starts a second sandbox from `SnapshotSource(snapshot_id=...)` and attaches
   with `VercelSandboxRunner(..., cwd=WORK_DIR, sync=False)` (no CLI install, no
   code upload).

Requires `ai[sandbox]` and Vercel credentials in the environment (load
`.env.local` from a linked project for `VERCEL_OIDC_TOKEN`, or set
`VERCEL_TOKEN`, `VERCEL_TEAM_ID`, and `VERCEL_PROJECT_ID`).

Run with:
    uv run examples/sandbox/vercel_cli_snapshot.py
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import pathlib
import shutil
import subprocess
import time
from contextlib import suppress
from typing import Any

import ai
from ai import remote

REPO = pathlib.Path(__file__).resolve().parents[2]
CODE_DIR = "/vercel/agent"
WORK_DIR = "/vercel/work"


@ai.tool
async def check_cli() -> dict[str, Any]:
    """Verify `claude` is on PATH inside the sandbox."""
    out = subprocess.run(
        ["claude", "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "claude_path": shutil.which("claude"),
        "claude_version": out,
    }


async def main() -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    ts = int(time.time())
    base_name = f"aipy-proto-snap-base-{ts}"
    warm_name = f"aipy-proto-snap-warm-{ts}"
    box1: Any = None
    box2: Any = None
    snap: Any = None

    try:
        box1 = await vsb.create_sandbox(
            name=base_name, persistent=True, execution_time_limit=600
        )
        await box1.fs.mkdir(WORK_DIR)
        await box1.run_command(
            "npm",
            ["install", "-g", "@anthropic-ai/claude-code"],
            sudo=True,
            check=True,
        )
        async with remote.VercelSandboxRunner(
            box1,
            main_path=__file__,
            src_dir=REPO,
            target_dir=CODE_DIR,
            env={
                "UV_DYNAMIC_VERSIONING_BYPASS": importlib.metadata.version("ai")
            },
        ):
            pass

        snap = await box1.snapshot()
        print(f"created snapshot {snap.id}")

        box2 = await vsb.create_sandbox(
            name=warm_name,
            source=vsb.SnapshotSource(snapshot_id=snap.id),
            persistent=False,
            execution_time_limit=300,
        )
        async with (
            remote.VercelSandboxRunner(
                box2,
                main_path=__file__,
                src_dir=REPO,
                target_dir=CODE_DIR,
                cwd=WORK_DIR,
                sync=False,
            ) as r2,
            remote.use_runner(r2),
        ):
            model = ai.testing.FakeModel(
                [
                    ai.user_message("check cli"),
                    ai.assistant_message(
                        "checking", ai.testing.tool_call(check_cli)
                    ),
                    ai.assistant_message("done"),
                ]
            )
            async with remote.RemoteAgent(tools=[check_cli]).run(
                model, [ai.user_message("check cli")]
            ) as stream:
                async for _ in stream:
                    pass
            info = next(
                p.result for m in stream.messages for p in m.tool_results
            )
            print("warm sandbox:", info)
            assert info["cwd"] == WORK_DIR
            assert info["claude_path"] is not None
    finally:
        for box in (box2, box1):
            if box is not None:
                with suppress(Exception):
                    await box.stop()
                with suppress(Exception):
                    await box.destroy(delete_orphan_snapshots=True)
        if snap is not None:
            with suppress(Exception):
                await snap.delete()


if __name__ == "__main__":
    asyncio.run(main())
