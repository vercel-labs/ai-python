"""List Codex sessions in a directory using `codex app-server` JSON-RPC.

Starts a short local `ai.external.Codex` turn in a scratch directory, then
queries `codex app-server` (`thread/list`) to find the saved session id.
Inside a remote runner, run `list_codex_threads` via `await runner.run(...)`.

For Claude Code, `claude_agent_sdk.list_sessions(directory=cwd)` does the same
in one call.

Requires a logged-in `codex` CLI (`~/.codex/auth.json` or `CODEX_HOME`).

Run with:
    uv run examples/external/list_sessions.py
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import shutil
import tempfile
from typing import Any

import ai
from ai import external


async def list_codex_threads(
    codex_exe: str, cwd: str, env: dict[str, str]
) -> list[dict[str, Any]]:
    """Query `codex app-server` for sessions under `cwd`."""
    proc = await asyncio.create_subprocess_exec(
        codex_exe,
        "app-server",
        cwd=cwd,
        env={**os.environ, **env},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdin = proc.stdin
    stdout = proc.stdout
    assert stdin is not None and stdout is not None

    async def call(req_id: int, method: str, params: dict[str, Any]) -> Any:
        msg = json.dumps(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        )
        stdin.write((msg + "\n").encode())
        await stdin.drain()
        while True:
            line = await asyncio.wait_for(stdout.readline(), timeout=15)
            if not line:
                raise RuntimeError("codex app-server closed stdout")
            data = json.loads(line)
            if data.get("id") == req_id:
                if "error" in data:
                    raise RuntimeError(f"rpc error: {data['error']}")
                return data.get("result") or {}

    try:
        await call(
            1,
            "initialize",
            {"clientInfo": {"name": "ai-example", "version": "0.1"}},
        )
        stdin.write(
            (
                json.dumps({"jsonrpc": "2.0", "method": "initialized"}) + "\n"
            ).encode()
        )
        await stdin.drain()
        res = await call(
            2, "thread/list", {"cwd": os.path.realpath(cwd), "limit": 20}
        )
        return list(res.get("data") or [])
    finally:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except TimeoutError:
            proc.kill()
            await proc.wait()


async def main() -> None:
    auth_src = (
        pathlib.Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser()
        / "auth.json"
    )
    if not auth_src.is_file():
        raise SystemExit(f"{auth_src} not found; log in with `codex` first.")

    with tempfile.TemporaryDirectory(prefix="aipy_list_sessions_") as td:
        root = pathlib.Path(td)
        codex_home = root / "codex_home"
        work_dir = root / "work"
        codex_home.mkdir(mode=0o700)
        work_dir.mkdir()
        dst_auth = codex_home / "auth.json"
        with auth_src.open("rb") as inp:
            fd = os.open(dst_auth, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(inp, out)

        env = {"CODEX_HOME": str(codex_home)}
        harness = external.Codex(
            cwd=str(work_dir), provider=external.CodexProvider(env=env)
        )
        async with harness:
            msg = await asyncio.wait_for(
                ai.generate(
                    harness, [ai.user_message("Reply with only the word OK.")]
                ),
                timeout=45,
            )
            sid = harness.session.id
        print(f"created session_id={sid} reply={msg.text.strip()!r}")
        assert sid is not None

        exe = harness.provider.executable or "codex"
        threads = await list_codex_threads(exe, harness.cwd, env)
        ids = [t.get("id") for t in threads]
        print(f"found {len(threads)} session(s): {ids}")
        assert sid in ids


if __name__ == "__main__":
    asyncio.run(main())
