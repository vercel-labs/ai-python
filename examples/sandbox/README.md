# Sandbox and Remote Harness Parity

These examples show how `ai.remote.RemoteAgent` and `ai.remote` cover
the capabilities of closed PR #318 without a separate sandbox adapter layer.
The rule is: `ai.Agent` runs locally (inside `async with harness:`), and
`ai.remote.RemoteAgent` runs the whole agent loop and harness inside a runner.

| Capability | How we have it | File |
| --- | --- | --- |
| Run and stream | Sully's #350 (base) for `ai.Agent` tools and `RemoteAgent`; a change in this branch for an external harness in `RemoteAgent` (live VM proof of an external harness used a model stub because the gateway account has no credit) | `src/ai/remote/_agent.py`, `examples/sandbox/vercel_basic.py`, `examples/sandbox/vercel_claude_code.py` |
| Resume | a change in this branch (live VM proof of an external harness used a model stub because the gateway account has no credit) | `src/ai/remote/_agent.py`, `tests/external/test_remote_agent.py`, `examples/sandbox/vercel_claude_code.py` |
| Move by history | already on `main`, with an example in this branch | `src/ai/external/_harness.py`, `examples/external/remote_agent_handoff.py` |
| Steer and stop | a change in this branch | `src/ai/remote/_agent.py`, `src/ai/external/_session.py`, `src/ai/external/_harness.py`, `examples/external/remote_steering.py` |
| Copy files | a change in this branch (raw `bytes` frame) and examples in this branch | `src/ai/remote/_protocol.py`, `src/ai/remote/_runner.py`, `examples/sandbox/files_copy.py`, `examples/sandbox/files_git_patch.py`, `examples/sandbox/vercel_files.py` |
| Keep and reconnect | a change in this branch (`VercelSandboxRunner(..., cwd=..., sync=False)`) and an example in this branch | `src/ai/remote/vercel/__init__.py`, `examples/sandbox/vercel_reconnect.py` |
| Key out of the VM | an example in this branch (verified up to AI Gateway egress auth; does not cover login-file auth such as Codex `auth.json`) | `examples/sandbox/vercel_key_injection.py`, `examples/sandbox/vercel_claude_code.py` |
| CLI install | an example in this branch | `examples/sandbox/vercel_cli_snapshot.py` |
| Approval of the CLI's own tools | not done (`@ai.tool(require_approval=True)` host approval works; built-in CLI tool approval is not wired) | `src/ai/remote/_agent.py`, `examples/external/remote_agent_handoff.py` |
| Fork | already on `main` (by message history; see below) | `src/ai/external/_harness.py` |
| Terminal attach | an example in this branch (local PTY via `codex resume`; in a Vercel Sandbox use `box.open_interactive`, not verified live) | `examples/external/terminal_attach.py` |
| Detach | not done (reconnect between turns works; mid-turn detach needs a runner design change because stdin EOF cancels tasks) | `src/ai/remote/_runner.py` |
| List sessions | an example in this branch | `examples/external/list_sessions.py` |

## Fork a session

Forking uses message history on `main` today:

```python
branch_a = ai.external.Codex(history=list(harness.session.messages))
branch_b = ai.external.Codex(history=list(harness.session.messages))
```
