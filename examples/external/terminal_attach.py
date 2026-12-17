"""Attach an interactive terminal to an existing Codex session.

Runs `codex resume <session_id>` in the current terminal. For a session inside
a Vercel Sandbox, bridge your local TTY to `box.open_interactive(...)` instead.

Note: `codex resume` spawns a background `codex app-server --managed-daemon`
process that stays running after the TUI exits. This script prints a reminder
so you can stop it if you used a scratch `CODEX_HOME`.

Run with:
    uv run examples/external/terminal_attach.py <session_id> [cwd]
"""

from __future__ import annotations

import argparse
import os
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_id", help="Codex session/thread id to resume.")
    parser.add_argument(
        "cwd",
        nargs="?",
        default=".",
        help="Working directory of the session (default: current directory).",
    )
    parser.add_argument(
        "--executable",
        default="codex",
        help="Path to the codex binary (default: codex).",
    )
    args = parser.parse_args()

    cmd = [args.executable, "resume", args.session_id]
    try:
        subprocess.run(cmd, cwd=args.cwd, env=os.environ.copy(), check=False)
    finally:
        codex_home = os.environ.get("CODEX_HOME")
        scope = f" (for CODEX_HOME={codex_home})" if codex_home else ""
        print(
            "\nNote: `codex resume` may leave a background "
            "`codex app-server --managed-daemon` process running. "
            "Find its PID with "
            "`pgrep -fl 'codex app-server.*--managed-daemon'`"
            f"{scope} and stop only that PID with `kill <pid>`."
        )


if __name__ == "__main__":
    main()
