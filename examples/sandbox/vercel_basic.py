"""Run a `RemoteAgent` with a tool inside a Vercel Sandbox.

Creates an ephemeral Vercel Sandbox, syncs this project via
`VercelSandboxRunner`, and runs a `RemoteAgent` tool inside the Linux VM.

Requires `ai[sandbox]` and Vercel credentials in the environment (load
`.env.local` from a linked project for `VERCEL_OIDC_TOKEN`, or set
`VERCEL_TOKEN`, `VERCEL_TEAM_ID`, and `VERCEL_PROJECT_ID`).

Run with:
    uv run examples/sandbox/vercel_basic.py
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import pathlib
import platform
import socket
import time
from contextlib import suppress
from typing import Any

import ai
from ai import remote

REPO = pathlib.Path(__file__).resolve().parents[2]


@ai.tool
async def where_am_i() -> dict[str, Any]:
    """Report process id, working directory, and OS inside the sandbox."""
    return {
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "hostname": socket.gethostname(),
        "system": platform.system(),
    }


async def main() -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    name = f"aipy-proto-basic-{int(time.time())}"
    box = await vsb.create_sandbox(
        name=name, persistent=False, execution_time_limit=300
    )
    try:
        async with (
            remote.VercelSandboxRunner(
                box,
                main_path=__file__,
                src_dir=REPO,
                env={
                    "UV_DYNAMIC_VERSIONING_BYPASS": (
                        importlib.metadata.version("ai")
                    )
                },
            ) as r,
            remote.use_runner(r),
        ):
            model = ai.testing.FakeModel(
                [
                    ai.user_message("report your pid and cwd"),
                    ai.assistant_message(
                        "checking", ai.testing.tool_call(where_am_i)
                    ),
                    ai.assistant_message("done"),
                ]
            )
            async with remote.RemoteAgent(tools=[where_am_i]).run(
                model, [ai.user_message("report your pid and cwd")]
            ) as stream:
                async for _ in stream:
                    pass
            results = [
                p.result
                for m in stream.messages
                for p in m.tool_results
                if p.tool_name == "where_am_i"
            ]
            print("remote tool result:", results[0])
            assert results[0]["system"] == "Linux"
    finally:
        with suppress(Exception):
            await box.stop()
        with suppress(Exception):
            await box.destroy(delete_orphan_snapshots=True)


if __name__ == "__main__":
    asyncio.run(main())
