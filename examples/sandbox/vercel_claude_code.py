"""Run `ClaudeCode` in a persistent Vercel Sandbox with egress key injection.

Shows the end-to-end pattern:
1. `run1 <name>`: creates a persistent sandbox, installs `claude`, syncs the
   project, injects the AI Gateway credential at egress (`NetworkPolicy`), and
   runs a `RemoteAgent` + `ClaudeCode` turn with a host-approved `@ai.tool`.
   Prints the `session_id` and stops (snapshots) the sandbox.
2. `run2 <name> <session_id>`: resumes the sandbox by name in a new host
   process, attaches with `VercelSandboxRunner(..., cwd=WORK_DIR, sync=False)`,
   and continues the session with `ClaudeCode(resume=session_id)`.
3. `cleanup <name>`: destroys the sandbox and orphan snapshots.

Requires `ai[sandbox,claude-code]`, Vercel credentials in the environment (load
`.env.local` from a linked project for `VERCEL_OIDC_TOKEN`, or set
`VERCEL_TOKEN`, `VERCEL_TEAM_ID`, and `VERCEL_PROJECT_ID`), and a funded AI
Gateway token (`VERCEL_OIDC_TOKEN` or `AI_GATEWAY_API_KEY`).

Run with:
    uv run examples/sandbox/vercel_claude_code.py run1 my-box
    uv run examples/sandbox/vercel_claude_code.py run2 my-box <session_id>
    uv run examples/sandbox/vercel_claude_code.py cleanup my-box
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
from ai import external, remote

REPO = pathlib.Path(__file__).resolve().parents[2]
CODE_DIR = "/vercel/agent"
WORK_DIR = "/vercel/work"
PLACEHOLDER = "placeholder-not-a-secret"


@ai.tool(require_approval=True)
async def read_vault(filename: str) -> str:
    """Read a file from the sandbox working directory."""
    cwd = os.path.realpath(os.getcwd())
    text = (pathlib.Path(cwd) / filename).read_text().strip()
    return f"{text} (pid={os.getpid()} cwd={cwd})"


def _gateway_policy(vsb: Any, token: str) -> Any:
    return vsb.NetworkPolicy.custom(
        allow={
            "ai-gateway.vercel.sh": [
                vsb.NetworkPolicyRule(
                    transform=(
                        vsb.NetworkPolicyTransform(
                            headers={
                                "Authorization": f"Bearer {token}",
                                "x-api-key": token,
                            }
                        ),
                    )
                )
            ],
        }
    )


def _claude_env() -> dict[str, str]:
    return {
        "ANTHROPIC_BASE_URL": "https://ai-gateway.vercel.sh",
        "ANTHROPIC_AUTH_TOKEN": PLACEHOLDER,
        "ANTHROPIC_API_KEY": "",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }


def _is_gateway_402(exc: BaseException) -> bool:
    if isinstance(exc, BaseExceptionGroup):
        return any(_is_gateway_402(sub) for sub in exc.exceptions)
    text = str(exc)
    return "402" in text and "credit" in text.lower()


async def cmd_run1(name: str) -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    token = (
        os.environ.get("AI_GATEWAY_API_KEY") or os.environ["VERCEL_OIDC_TOKEN"]
    )
    box = await vsb.create_sandbox(
        name=name, persistent=True, execution_time_limit=600
    )
    try:
        await box.fs.mkdir(WORK_DIR)
        await box.fs.write_text(f"{WORK_DIR}/vault.txt", "QUARTZ-739\n")
        await box.run_command(
            "npm",
            ["install", "-g", "@anthropic-ai/claude-code"],
            sudo=True,
            check=True,
        )
        async with remote.VercelSandboxRunner(
            box,
            main_path=__file__,
            src_dir=REPO,
            target_dir=CODE_DIR,
            env={
                "UV_DYNAMIC_VERSIONING_BYPASS": importlib.metadata.version("ai")
            },
        ):
            pass

        await box.update(network_policy=_gateway_policy(vsb, token))
        env = _claude_env()
        async with (
            remote.VercelSandboxRunner(
                box,
                main_path=__file__,
                src_dir=REPO,
                target_dir=CODE_DIR,
                cwd=WORK_DIR,
                sync=False,
                env=env,
            ) as r,
            remote.use_runner(r),
        ):
            try:
                async with (
                    external.ClaudeCode(
                        cwd=WORK_DIR,
                        model_name="anthropic/claude-haiku-4.5",
                        allowed_tools=[],
                        provider=external.ClaudeCodeProvider(env=env),
                    ) as harness,
                    remote.RemoteAgent(tools=[read_vault]).run(
                        harness,
                        [
                            ai.user_message(
                                "Call read_vault on vault.txt and report "
                                "what it returned."
                            )
                        ],
                    ) as stream,
                ):
                    async for ev in stream:
                        if isinstance(ev, ai.events.PendingHookEvent):
                            print(f"[host] approving {ev.hook.hook_id}")
                            ai.resolve_hook(
                                ev.hook, ai.tools.ToolApproval(granted=True)
                            )
            except BaseException as exc:
                if _is_gateway_402(exc):
                    raise SystemExit(
                        "AI Gateway accepted the egress-injected key, "
                        "but the account has no credit (HTTP 402)."
                    ) from None
                raise
            print(f"session_id={harness.session.id}")
            print(f"reply={stream.messages[-1].text.strip()}")
    finally:
        await box.stop()
        print(f"stopped {name}")


async def cmd_run2(name: str, session_id: str) -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    token = (
        os.environ.get("AI_GATEWAY_API_KEY") or os.environ["VERCEL_OIDC_TOKEN"]
    )
    box = await vsb.resume_sandbox(name=name)
    try:
        await box.update(network_policy=_gateway_policy(vsb, token))
        env = _claude_env()
        async with (
            remote.VercelSandboxRunner(
                box,
                main_path=__file__,
                src_dir=REPO,
                target_dir=CODE_DIR,
                cwd=WORK_DIR,
                sync=False,
                env=env,
            ) as r,
            remote.use_runner(r),
        ):
            async with (
                external.ClaudeCode(
                    cwd=WORK_DIR,
                    resume=session_id,
                    model_name="anthropic/claude-haiku-4.5",
                    allowed_tools=[],
                    provider=external.ClaudeCodeProvider(env=env),
                ) as harness,
                remote.RemoteAgent().run(
                    harness,
                    [
                        ai.user_message(
                            "What secret was in vault.txt? Reply with "
                            "only the code."
                        )
                    ],
                ) as stream,
            ):
                async for _ in stream:
                    pass
            print(f"session_id={harness.session.id}")
            print(f"reply={stream.messages[-1].text.strip()}")
    finally:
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
    action = sys.argv[1]
    if action == "run1":
        asyncio.run(cmd_run1(sys.argv[2]))
    elif action == "run2":
        asyncio.run(cmd_run2(sys.argv[2], sys.argv[3]))
    elif action == "cleanup":
        asyncio.run(cmd_cleanup(sys.argv[2]))
    else:
        raise SystemExit(
            "usage: run1 <name> | run2 <name> <sid> | cleanup <name>"
        )
