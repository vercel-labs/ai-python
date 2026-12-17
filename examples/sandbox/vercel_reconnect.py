"""Keep a persistent Vercel Sandbox and reconnect from a new host process.

Subcommands:
  run1 <name>     Create persistent sandbox, sync code, write state, stop.
  run2 <name>     Resume sandbox by name and attach with
                  `VercelSandboxRunner(..., cwd=WORK_DIR, sync=False)` (no
                  re-upload, separate working directory), then read state.
  cleanup <name>  Destroy sandbox and delete orphan snapshots.

Requires `ai[sandbox]` and Vercel credentials in the environment (load
`.env.local` from a linked project for `VERCEL_OIDC_TOKEN`, or set
`VERCEL_TOKEN`, `VERCEL_TEAM_ID`, and `VERCEL_PROJECT_ID`).

Run with:
    uv run examples/sandbox/vercel_reconnect.py run1 my-sandbox
    uv run examples/sandbox/vercel_reconnect.py run2 my-sandbox
    uv run examples/sandbox/vercel_reconnect.py cleanup my-sandbox
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import pathlib
import sys
from contextlib import suppress
from typing import Any

import ai
from ai import remote

REPO = pathlib.Path(__file__).resolve().parents[2]
CODE_DIR = "/vercel/agent"
WORK_DIR = "/vercel/work"


@ai.tool
async def write_state(token: str) -> dict[str, Any]:
    """Write a state file into `WORK_DIR`."""
    work = pathlib.Path(WORK_DIR)
    work.mkdir(parents=True, exist_ok=True)
    path = work / "state.txt"
    path.write_text(f"state={token}\n")
    return {"pid": os.getpid(), "cwd": os.getcwd(), "path": str(path)}


@ai.tool
async def read_state() -> dict[str, Any]:
    """Read the state file from `WORK_DIR`."""
    text = (pathlib.Path(WORK_DIR) / "state.txt").read_text().strip()
    return {"pid": os.getpid(), "cwd": os.getcwd(), "state": text}


async def cmd_run1(name: str) -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    box = await vsb.create_sandbox(
        name=name, persistent=True, execution_time_limit=300
    )
    async with (
        remote.VercelSandboxRunner(
            box,
            main_path=__file__,
            src_dir=REPO,
            target_dir=CODE_DIR,
            env={
                "UV_DYNAMIC_VERSIONING_BYPASS": importlib.metadata.version("ai")
            },
        ) as r,
        remote.use_runner(r),
    ):
        model = ai.testing.FakeModel(
            [
                ai.user_message("write state"),
                ai.assistant_message(
                    "writing",
                    ai.testing.tool_call(write_state, token="RECONNECT-42"),
                ),
                ai.assistant_message("done"),
            ]
        )
        async with remote.RemoteAgent(tools=[write_state]).run(
            model, [ai.user_message("write state")]
        ) as stream:
            async for _ in stream:
                pass
        print(
            "run1:", [p.result for m in stream.messages for p in m.tool_results]
        )

    await box.stop()
    print(f"stopped {name} (status={box.status})")


async def cmd_run2(name: str) -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    box = await vsb.resume_sandbox(name=name)
    async with (
        remote.VercelSandboxRunner(
            box,
            main_path=__file__,
            src_dir=REPO,
            target_dir=CODE_DIR,
            cwd=WORK_DIR,
            sync=False,
        ) as r,
        remote.use_runner(r),
    ):
        model = ai.testing.FakeModel(
            [
                ai.user_message("read state"),
                ai.assistant_message(
                    "reading", ai.testing.tool_call(read_state)
                ),
                ai.assistant_message("done"),
            ]
        )
        async with remote.RemoteAgent(tools=[read_state]).run(
            model, [ai.user_message("read state")]
        ) as stream:
            async for _ in stream:
                pass
        info = next(p.result for m in stream.messages for p in m.tool_results)
        print("run2:", info)
        assert info["cwd"] == WORK_DIR
        assert info["state"] == "state=RECONNECT-42"
    await box.stop()


async def cmd_cleanup(name: str) -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    box = await vsb.get_sandbox(name=name)
    with suppress(Exception):
        await box.stop()
    snap_ids = {
        snap.id
        async for snap in vsb.query_snapshots(name=name)
        if snap.status != "deleted"
    }
    if box.current_snapshot_id is not None:
        snap_ids.add(box.current_snapshot_id)
    await box.destroy(delete_orphan_snapshots=True)
    async for snap in vsb.query_snapshots(name=name):
        if snap.status != "deleted":
            snap_ids.add(snap.id)

    deleted: list[str] = []
    for snap_id in sorted(snap_ids):
        snap = await vsb.get_snapshot(snapshot_id=snap_id)
        if snap.status != "deleted":
            await snap.delete()
        assert (
            snap.status == "deleted"
        ), f"snapshot {snap_id} still {snap.status}"
        deleted.append(snap_id)
    print(f"destroyed {name}; deleted snapshots: {deleted}")


if __name__ == "__main__":
    action, sb_name = sys.argv[1], sys.argv[2]
    dispatch = {
        "run1": cmd_run1,
        "run2": cmd_run2,
        "cleanup": cmd_cleanup,
    }
    asyncio.run(dispatch[action](sb_name))
