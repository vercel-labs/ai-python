"""Steer, interrupt, and resume a remote `Codex` session from the host.

Runs `Codex` inside `ai.remote.RemoteAgent` over `LocalRunner`:
1. Steers an active turn from the host with `harness.session.send(...)`.
2. Interrupts a long turn from the host with `harness.session.interrupt()`.
3. Resumes the same session and recalls a fact from before the interrupt.

Requires a logged-in `codex` CLI (`~/.codex/auth.json` or `CODEX_HOME`).

Run with:
    uv run examples/external/remote_steering.py
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import shutil
import tempfile

import ai
from ai import external, remote


def _configure_worker(cwd: str, codex_home: str) -> dict[str, str | int]:
    os.chdir(cwd)
    os.environ["CODEX_HOME"] = codex_home
    return {"pid": os.getpid(), "cwd": os.path.realpath(os.getcwd())}


async def main() -> None:
    auth_src = (
        pathlib.Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser()
        / "auth.json"
    )
    if not auth_src.is_file():
        raise SystemExit(f"{auth_src} not found; log in with `codex` first.")

    with tempfile.TemporaryDirectory(prefix="aipy_remote_steer_") as td:
        work = pathlib.Path(td)
        cwd = work / "cwd"
        codex_home = work / "codex_home"
        cwd.mkdir()
        codex_home.mkdir(mode=0o700)
        dst_auth = codex_home / "auth.json"
        with auth_src.open("rb") as inp:
            fd = os.open(dst_auth, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(inp, out)

        async with (
            remote.LocalRunner(main_path=__file__) as r,
            remote.use_runner(r),
            external.Codex(cwd=str(cwd)) as harness,
        ):
            info = await r.run(_configure_worker, str(cwd), str(codex_home))
            print(f"host_pid={os.getpid()} runner_pid={info['pid']}")

            # 1. Steer during a turn
            print("\n--- Turn 1: steer during a turn ---")
            steered = False
            async with asyncio.timeout(120):
                async with remote.RemoteAgent().run(
                    harness,
                    [
                        ai.user_message(
                            "Remember the secret code KESTREL-74. "
                            "Run `sleep 4` using your shell tool, then reply "
                            "with only the word FINISHED."
                        )
                    ],
                ) as stream1:
                    async for ev in stream1:
                        if not steered and isinstance(
                            ev, ai.events.BuiltinToolStart
                        ):
                            steered = True
                            print(f"  saw {ev.tool_name}, sending steer...")
                            await harness.session.send(
                                ai.user_message(
                                    "Change of plan: do NOT say FINISHED. "
                                    "After the command ends, reply with only "
                                    "the word MANGO-92."
                                )
                            )
            sid = harness.session.id
            print(f"  session_id={sid} reply={stream1.messages[-1].text!r}")
            assert sid is not None and steered

            # 2. Interrupt during a turn
            print("\n--- Turn 2: interrupt during a turn ---")
            interrupted = False
            async with asyncio.timeout(120):
                async with remote.RemoteAgent().run(
                    harness,
                    [
                        *harness.session.messages,
                        ai.user_message(
                            "Write the integers from 1 to 300, one per line."
                        ),
                    ],
                ) as stream2:
                    async for ev in stream2:
                        if not interrupted and isinstance(
                            ev, ai.events.TextDelta
                        ):
                            interrupted = True
                            print("  calling interrupt()...")
                            await harness.session.interrupt()
            print(
                f"  session_id={harness.session.id} "
                f"metadata={stream2.messages[-1].provider_metadata}"
            )
            assert interrupted and harness.session.id == sid

            # 3. Resume and recall a fact from before the interrupt
            print("\n--- Turn 3: resume and recall ---")
            async with asyncio.timeout(120):
                async with remote.RemoteAgent().run(
                    harness,
                    [
                        *harness.session.messages,
                        ai.user_message(
                            "What was the secret code from the first message? "
                            "Reply with only the code."
                        ),
                    ],
                ) as stream3:
                    async for _ in stream3:
                        pass
            reply3 = stream3.messages[-1].text.strip()
            print(f"  session_id={harness.session.id} reply={reply3!r}")
            assert harness.session.id == sid
            assert "KESTREL-74" in reply3.upper()


if __name__ == "__main__":
    asyncio.run(main())
