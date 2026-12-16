"""Move a `Codex` conversation remote -> local -> remote.

Shows the core rule: open the harness on the host with `async with harness:`
(no CLI starts there); `ai.Agent` runs the CLI on the host, while
`ai.remote.RemoteAgent` moves the harness to the ambient runner.

Turn 1 runs `RemoteAgent` + `Codex` + `@ai.tool(require_approval=True)` inside
runner 1 (isolated `cwd` and `CODEX_HOME`), while approval happens on the host.
Turn 1's store is deleted before Turn 2.

Turn 2 continues locally on the host with `ai.Agent` inside `async with h2:`
(seeded via `history=`), adds a new fact, and deletes Turn 2's store.

Turn 3 moves to a second fresh remote runner and recalls all facts from turns
1 and 2 via `history=`.

Run with:
    uv run examples/external/remote_agent_handoff.py

Pass `--sandbox` to swap `LocalRunner` for `VercelSandboxRunner(box)` on Vercel
Sandbox (requires `ai[sandbox]`, Vercel credentials in the environment — load
`.env.local` from a linked project or set `VERCEL_TOKEN`, `VERCEL_TEAM_ID`,
and `VERCEL_PROJECT_ID` — and `OPENAI_API_KEY`).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import os
import pathlib
import random
import shutil
import tempfile
from collections.abc import AsyncIterator
from typing import Any

import ai
from ai import external, remote

REPO = pathlib.Path(__file__).resolve().parents[2]


def _configure_worker(cwd: str, codex_home: str) -> dict[str, Any]:
    os.chdir(cwd)
    os.environ["CODEX_HOME"] = codex_home
    return _worker_info()


def _worker_info() -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "cwd": os.path.realpath(os.getcwd()),
        "codex_home": os.environ.get("CODEX_HOME", ""),
    }


def _write_secret_file(filename: str, value: str) -> str:
    path = pathlib.Path(os.getcwd()) / filename
    path.write_text(value + "\n")
    return str(path.resolve())


def _prepare_place(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    cwd, store = root / "cwd", root / "store"
    cwd.mkdir(parents=True, exist_ok=True)
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    store.chmod(0o700)
    src = (
        pathlib.Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser()
        / "auth.json"
    )
    if src.is_file():
        dst = store / "auth.json"
        dst.unlink(missing_ok=True)
        with src.open("rb") as inp:
            fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(inp, out)
    return cwd, store


@ai.tool(require_approval=True)
async def read_sandbox_secret(filename: str) -> str:
    """Read a secret file in the runner's cwd and report the tool process id."""
    cwd = os.path.realpath(os.getcwd())
    secret = (pathlib.Path(cwd) / filename).read_text().strip()
    return f"{secret} (tool_pid={os.getpid()} tool_cwd={cwd})"


@contextlib.asynccontextmanager
async def open_runner(
    *, use_sandbox: bool, root: pathlib.Path
) -> AsyncIterator[tuple[remote.Runner, dict[str, Any]]]:
    """Open a VercelSandboxRunner or an isolated LocalRunner."""
    if use_sandbox:
        import vercel.sandbox as vsb  # noqa: PLC0415

        env = {
            "OPENAI_API_KEY": os.environ["OPENAI_API_KEY"],
            "CODEX_HOME": "/tmp/codex-home",
            "UV_DYNAMIC_VERSIONING_BYPASS": importlib.metadata.version("ai"),
        }
        async with vsb.create_sandbox(env=env) as box:
            await box.run_command(
                "npm",
                ["install", "-g", "@openai/codex"],
                sudo=True,
                check=True,
            )
            await box.run_command(
                "bash",
                [
                    "-c",
                    'mkdir -p "$CODEX_HOME" && '
                    "printenv OPENAI_API_KEY | codex login --with-api-key",
                ],
                env=env,
                check=True,
            )
            async with remote.VercelSandboxRunner(
                box, main_path=__file__, src_dir=REPO, env=env
            ) as r:
                yield r, await r.run(_worker_info)
        return

    cwd, store = _prepare_place(root)
    async with remote.LocalRunner(main_path=__file__) as r:
        yield r, await r.run(_configure_worker, str(cwd), str(store))


async def run_handoff(
    *,
    use_sandbox: bool,
    work_root: pathlib.Path,
    model_name: str | None,
) -> None:
    host_pid = os.getpid()
    vault_secret = (
        f"{random.choice(['COBALT', 'AMBER', 'QUARTZ', 'ONYX'])}"
        f"-{random.randrange(10, 99)}"
    )
    codename = random.choice(["ORION", "LYRA", "VEGA", "DRACO"])
    city = random.choice(["REYKJAVIK", "OSLO", "TALLINN", "BERGEN"])
    print(
        f"HOST pid={host_pid} sandbox={use_sandbox} "
        f"facts=({vault_secret}, {codename}, {city})"
    )

    r1_root = work_root / "remote1"
    loc_root = work_root / "local"
    r2_root = work_root / "remote2"

    try:
        # -- Turn 1: remote runner 1 + runner-executed @ai.tool + host hook ---
        print("\n=== TURN 1: REMOTE (runner 1, whole RemoteAgent) ===")
        async with (
            open_runner(use_sandbox=use_sandbox, root=r1_root) as (r1, info1),
            remote.use_runner(r1),
        ):
            secret_path = await r1.run(
                _write_secret_file, "sandbox_secret.txt", vault_secret
            )
            hooks_approved = 0
            async with (
                external.Codex(cwd=info1["cwd"], model_name=model_name) as h1,
                remote.RemoteAgent(tools=[read_sandbox_secret]).run(
                    h1,
                    [
                        ai.user_message(
                            "Call the read_sandbox_secret tool with filename "
                            "'sandbox_secret.txt' (do not use shell commands "
                            "to read it). Remember the secret it returns AND "
                            f"remember that the project codename is "
                            f"{codename}. Reply in one short sentence with "
                            "both values."
                        )
                    ],
                ) as stream1,
            ):
                async for event in stream1:
                    if isinstance(event, ai.events.PendingHookEvent):
                        hooks_approved += 1
                        print(
                            f"  [host approval] granting {event.hook.hook_id}"
                        )
                        ai.resolve_hook(
                            event.hook, ai.tools.ToolApproval(granted=True)
                        )
            sid1 = h1.session.id
            history = list(h1.session.messages)
            tool_results = [
                str(part.result)
                for msg in stream1.messages
                for part in msg.tool_results
                if part.tool_name == "read_sandbox_secret"
            ]
            print(f"  worker: {info1}")
            print(f"  secret file in runner: {secret_path}")
            print(f"  tool results: {tool_results}")
            print(f"  session.id: {sid1}")
            print(f"  host approvals granted: {hooks_approved}")
            print(f"  reply: {history[-1].text.strip()}")
            assert sid1 is not None and hooks_approved == 1
            assert any(
                f"tool_pid={info1['pid']}" in res and vault_secret in res
                for res in tool_results
            ), f"tool did not run inside runner: {tool_results}"
            assert info1["pid"] != host_pid
        shutil.rmtree(r1_root, ignore_errors=True)
        assert not r1_root.exists()
        print("  deleted remote1 store before Turn 2")

        # -- Turn 2: local on host (ai.Agent in `async with harness:`) --------
        print("\n=== TURN 2: LOCAL (host, ai.Agent in async with harness) ===")
        loc_cwd, loc_store = _prepare_place(loc_root)
        h2 = external.Codex(
            cwd=str(loc_cwd),
            model_name=model_name,
            history=history,
            provider=external.CodexProvider(env={"CODEX_HOME": str(loc_store)}),
        )
        async with h2:
            async with ai.Agent().run(
                h2,
                [
                    *h2.session.messages,
                    ai.user_message(
                        f"Remember one more fact: the launch city is {city}. "
                        "Reply with exactly: OK"
                    ),
                ],
            ) as stream2:
                async for _ in stream2:
                    pass
        sid2 = h2.session.id
        history = list(h2.session.messages)
        print(f"  host pid={host_pid} cwd={loc_cwd} store={loc_store}")
        print(f"  session.id: {sid2}")
        print(f"  reply: {stream2.messages[-1].text.strip()}")
        assert sid2 is not None and sid2 != sid1
        shutil.rmtree(loc_root, ignore_errors=True)
        assert not loc_root.exists()
        print("  deleted local store before Turn 3")

        # -- Turn 3: remote runner 2 (fresh dir & store, earlier stores gone) -
        print("\n=== TURN 3: REMOTE (runner 2, fresh dir & store) ===")
        assert not r1_root.exists() and not loc_root.exists()
        async with (
            open_runner(use_sandbox=use_sandbox, root=r2_root) as (r2, info2),
            remote.use_runner(r2),
        ):
            async with (
                external.Codex(
                    cwd=info2["cwd"], model_name=model_name, history=history
                ) as h3,
                remote.RemoteAgent().run(
                    h3,
                    [
                        *h3.session.messages,
                        ai.user_message(
                            "Without using tools, state: (1) the secret from "
                            "sandbox_secret.txt, (2) the project codename, and "
                            "(3) the launch city. Reply on one line."
                        ),
                    ],
                ) as stream3,
            ):
                async for _ in stream3:
                    pass
            sid3 = h3.session.id
            reply3 = stream3.messages[-1].text.strip()
            print(f"  worker: {info2}")
            print(f"  session.id: {sid3}")
            print(f"  reply: {reply3}")
            assert sid3 is not None and len({sid1, sid2, sid3}) == 3
            upper = reply3.upper()
            assert vault_secret in upper, f"missing Turn 1 tool fact: {reply3}"
            assert codename in upper, f"missing Turn 1 fact: {reply3}"
            assert city in upper, f"missing Turn 2 fact: {reply3}"
    finally:
        for root in (r1_root, loc_root, r2_root):
            shutil.rmtree(root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sandbox",
        action="store_true",
        help="Run remote turns in Vercel Sandbox via VercelSandboxRunner(box).",
    )
    parser.add_argument(
        "--work-dir",
        type=pathlib.Path,
        default=None,
        help="Scratch directory for isolated cwds and stores.",
    )
    parser.add_argument(
        "--model", default=None, help="Optional Codex model override."
    )
    args = parser.parse_args()
    if args.work_dir is not None:
        args.work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        asyncio.run(
            run_handoff(
                use_sandbox=args.sandbox,
                work_root=args.work_dir,
                model_name=args.model,
            )
        )
    else:
        with tempfile.TemporaryDirectory(
            prefix="ai-remote-agent-handoff-"
        ) as tmp:
            asyncio.run(
                run_handoff(
                    use_sandbox=args.sandbox,
                    work_root=pathlib.Path(tmp),
                    model_name=args.model,
                )
            )


if __name__ == "__main__":
    main()
