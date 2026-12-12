"""Whole-ExternalHarness remote execution via `ai.remote.RemoteAgent`.

Every test runs a real second process (`LocalRunner`) and a real fake CLI
executable speaking the native protocol (`claude-agent-sdk` for Claude Code,
JSON-RPC app-server for Codex), never an in-process fake runner.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import pathlib
import pickle
import stat
import sys
import textwrap
from collections.abc import AsyncIterator
from typing import Any

import pytest

import ai
from ai import external, remote

sdk = pytest.importorskip("claude_agent_sdk")

from ai.external.claude_code import ClaudeCode, ClaudeCodeProvider  # noqa: E402
from ai.external.codex import Codex, CodexProvider  # noqa: E402

# -- Fake CLIs (real subprocesses speaking the native protocols) --------------

_FAKE_CLAUDE_BODY = textwrap.dedent(
    """\
    import json
    import os
    import pathlib
    import re
    import sys
    import unicodedata
    import urllib.request


    def emit(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()


    def parse_args(argv):
        sid = resume = mcp_cfg = None
        i = 1
        while i < len(argv):
            a = argv[i]
            if a.startswith("--session-id="):
                sid = a.split("=", 1)[1]
            elif a.startswith("--resume="):
                resume = a.split("=", 1)[1]
            elif a == "--mcp-config" and i + 1 < len(argv):
                mcp_cfg = json.loads(argv[i + 1])
                i += 1
            i += 1
        return sid, resume, mcp_cfg


    def session_path(sid):
        cfg = os.environ.get("CLAUDE_CONFIG_DIR")
        if not cfg:
            return None
        cwd = unicodedata.normalize("NFC", os.path.realpath(os.getcwd()))
        if len(cwd) <= 200:
            key = re.sub(r"[^a-zA-Z0-9]", "-", cwd)
        else:
            import claude_agent_sdk

            key = claude_agent_sdk.project_key_for_directory(cwd)
        return pathlib.Path(cfg) / "projects" / key / f"{sid}.jsonl"


    def load_prior(sid):
        path = session_path(sid)
        if path is None or not path.is_file():
            return []
        prior = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            msg = rec.get("message") or {}
            content = msg.get("content", "")
            if isinstance(content, list):
                text = " ".join(
                    b.get("text", "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            else:
                text = str(content)
            if text:
                prior.append(f"{msg.get('role', '')}:{text}")
        return prior


    def append_record(sid, role, text):
        path = session_path(sid)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "type": role,
            "isSidechain": False,
            "sessionId": sid,
            "cwd": os.getcwd(),
            "uuid": "00000000-0000-4000-8000-000000000000",
            "message": {"role": role, "content": text},
        }
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\\n")


    def call_mcp(mcp_cfg, name, arguments):
        servers = mcp_cfg.get("mcpServers") or {}
        srv = next(iter(servers.values()))
        url = srv["url"]
        token = os.environ.get("AI_PYTHON_MCP_TOKEN", "")
        payload = json.dumps({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        res = data["result"]
        return res["content"][0]["text"], bool(res.get("isError", False))


    def user_text(msg):
        content = (msg.get("message") or {}).get("content", "")
        if isinstance(content, str):
            return content
        return " ".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )


    def emit_text(sid, mid, text):
        emit({
            "type": "stream_event",
            "uuid": f"ms-{mid}",
            "session_id": sid,
            "event": {"type": "message_start", "message": {"id": mid}},
        })
        emit({
            "type": "stream_event",
            "uuid": f"cs-{mid}",
            "session_id": sid,
            "event": {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        })
        emit({
            "type": "stream_event",
            "uuid": f"cd-{mid}",
            "session_id": sid,
            "event": {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        })
        emit({
            "type": "stream_event",
            "uuid": f"ce-{mid}",
            "session_id": sid,
            "event": {"type": "content_block_stop", "index": 0},
        })


    def emit_result(sid, *, subtype="success", is_error=False, result=None):
        payload = {
            "type": "result",
            "subtype": subtype,
            "is_error": is_error,
            "duration_ms": 1,
            "duration_api_ms": 1,
            "num_turns": 1,
            "session_id": sid,
            "usage": {"input_tokens": 5, "output_tokens": 3},
        }
        if result is not None:
            payload["result"] = result
        emit(payload)


    def main():
        if "--version" in sys.argv:
            print("2.1.319 (Fake Claude Code)")
            return

        pid_file = os.environ.get("FAKE_CLAUDE_PID_FILE")
        if pid_file:
            pathlib.Path(pid_file).write_text(str(os.getpid()))

        sid, resume, mcp_cfg = parse_args(sys.argv)
        effective_sid = resume or sid or "00000000-0000-4000-8000-000000000001"
        prior = load_prior(effective_sid)
        msg_n = 0
        lines = iter(sys.stdin)

        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "control_request":
                req_id = msg["request_id"]
                sub = (msg.get("request") or {}).get("subtype")
                emit({
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": req_id,
                        "response": {},
                    },
                })
                if sub == "interrupt":
                    emit_result(
                        effective_sid,
                        subtype="error_during_execution",
                        is_error=True,
                    )
                continue
            if kind != "user":
                continue

            msg_n += 1
            uid = msg.get("uuid") or f"u-{msg_n}"
            text_in = user_text(msg)
            emit({
                "type": "user",
                "uuid": uid,
                "message": {"role": "user", "content": text_in},
            })
            append_record(effective_sid, "user", text_in)

            if "crash" in text_in:
                sys.stderr.write("fatal fake claude crash\\n")
                sys.stderr.flush()
                sys.exit(2)

            if "auth_error" in text_in:
                emit_result(
                    effective_sid,
                    subtype="error",
                    is_error=True,
                    result="Please run /login",
                )
                continue

            if "turn_error" in text_in:
                emit_result(
                    effective_sid,
                    subtype="error",
                    is_error=True,
                    result="synthetic claude boom",
                )
                continue

            if "wait_cancel" in text_in:
                emit_text(effective_sid, f"wc-{msg_n}", "streaming...")
                for extra in lines:
                    extra = extra.strip()
                    if not extra:
                        continue
                    ctl = json.loads(extra)
                    if ctl.get("type") == "control_request":
                        req_id = ctl["request_id"]
                        sub = (ctl.get("request") or {}).get("subtype")
                        emit({
                            "type": "control_response",
                            "response": {
                                "subtype": "success",
                                "request_id": req_id,
                                "response": {},
                            },
                        })
                        if sub == "interrupt":
                            emit_result(
                                effective_sid,
                                subtype="error_during_execution",
                                is_error=True,
                            )
                            break
                continue

            tool_note = ""
            if "call_tool:" in text_in and mcp_cfg:
                tname = text_in.split("call_tool:", 1)[1].split()[0]
                t_out, t_err = call_mcp(mcp_cfg, tname, {"name": "box.txt"})
                tool_note = f" tool({tname})={t_out!r} err={t_err}"

            reply = (
                f"pid={os.getpid()} ppid={os.getppid()} cwd={os.getcwd()} "
                f"box={os.environ.get('RUNNER_BOX', '')} "
                f"store={os.environ.get('CLAUDE_CONFIG_DIR', '')} "
                f"sid={effective_sid} resumed={bool(resume)} "
                f"prior={json.dumps(prior)}{tool_note}"
            )
            prior.append(f"user:{text_in}")
            prior.append(f"assistant:{reply}")
            append_record(effective_sid, "assistant", reply)
            emit_text(effective_sid, f"m-txt-{msg_n}", reply)
            emit_result(effective_sid)


    if __name__ == "__main__":
        main()
    """
)

_FAKE_CODEX_BODY = textwrap.dedent(
    """\
    import json
    import os
    import pathlib
    import sys
    import urllib.request
    import uuid


    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()


    def parse_mcp_url(argv):
        i = 1
        while i < len(argv):
            if argv[i] == "-c" and i + 1 < len(argv):
                kv = argv[i + 1]
                if kv.startswith("mcp_servers.ai_sdk.url="):
                    val = kv.split("=", 1)[1]
                    return json.loads(val)
                i += 1
            i += 1
        return None


    def thread_path(tid):
        home = os.environ.get("CODEX_HOME")
        if not home:
            return None
        return pathlib.Path(home) / "threads" / f"{tid}.json"


    def load_thread(tid):
        p = thread_path(tid)
        if p is None or not p.is_file():
            return None
        return json.loads(p.read_text())


    def save_thread(data):
        p = thread_path(data["id"])
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))


    def call_mcp(url, name, arguments):
        token = os.environ.get("AI_PYTHON_MCP_TOKEN", "")
        payload = json.dumps({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        res = data["result"]
        return res["content"][0]["text"], bool(res.get("isError", False))


    def main():
        if "--version" in sys.argv:
            print("codex-cli 0.160.1")
            return
        pid_file = os.environ.get("FAKE_CODEX_PID_FILE")
        if pid_file:
            pathlib.Path(pid_file).write_text(str(os.getpid()))

        mcp_url = parse_mcp_url(sys.argv)
        thread = None
        resumed = False
        turn_n = 0
        lines = iter(sys.stdin)

        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            msg = json.loads(raw)
            method = msg.get("method")
            rid = msg.get("id")
            params = msg.get("params") or {}

            if method == "initialize":
                send({"id": rid, "result": {}})
            elif method == "thread/start":
                tid = f"thr-{uuid.uuid4().hex[:8]}"
                thread = {
                    "id": tid,
                    "cwd": params.get("cwd") or os.path.realpath(os.getcwd()),
                    "prior": [],
                }
                resumed = False
                save_thread(thread)
                send({"id": rid, "result": {"thread": {"id": tid}}})
            elif method == "thread/read":
                tid = params.get("threadId", "")
                found = load_thread(tid)
                if found is None:
                    send({
                        "id": rid,
                        "error": {
                            "code": -32000,
                            "message": f"no thread {tid}",
                        },
                    })
                else:
                    send({"id": rid, "result": {"thread": found}})
            elif method == "thread/resume":
                tid = params.get("threadId", "")
                found = load_thread(tid)
                if found is None:
                    send({
                        "id": rid,
                        "error": {
                            "code": -32000,
                            "message": f"no thread {tid}",
                        },
                    })
                else:
                    thread = found
                    resumed = True
                    send({"id": rid, "result": {"thread": {"id": tid}}})
            elif method == "thread/inject_items":
                assert thread is not None
                for it in params.get("items") or []:
                    role = it.get("role", "")
                    parts = it.get("content") or []
                    txt = " ".join(
                        p.get("text", "")
                        for p in parts
                        if isinstance(p, dict) and p.get("text")
                    )
                    if txt:
                        thread["prior"].append(f"{role}:{txt}")
                save_thread(thread)
                send({"id": rid, "result": {}})
            elif method == "turn/start":
                assert thread is not None
                turn_n += 1
                tid = f"turn-{turn_n}"
                text = " ".join(
                    p.get("text", "")
                    for p in params.get("input") or []
                    if p.get("type") == "text"
                )
                send({"id": rid, "result": {"turn": {"id": tid}}})

                if "crash" in text:
                    sys.stderr.write("fatal fake codex crash\\n")
                    sys.stderr.flush()
                    os._exit(2)

                if "turn_error" in text:
                    send({
                        "method": "turn/completed",
                        "params": {
                            "threadId": thread["id"],
                            "turn": {
                                "id": tid,
                                "status": "failed",
                                "error": {"message": "synthetic codex boom"},
                            },
                        },
                    })
                    continue

                if "wait_cancel" in text:
                    send({
                        "method": "item/agentMessage/delta",
                        "params": {
                            "threadId": thread["id"],
                            "turnId": tid,
                            "itemId": f"item-{turn_n}",
                            "delta": "streaming...",
                        },
                    })
                    for extra in lines:
                        extra = extra.strip()
                        if not extra:
                            continue
                        req = json.loads(extra)
                        if req.get("method") == "turn/interrupt":
                            send({"id": req.get("id"), "result": {}})
                            send({
                                "method": "turn/completed",
                                "params": {
                                    "threadId": thread["id"],
                                    "turn": {
                                        "id": tid,
                                        "status": "interrupted",
                                    },
                                },
                            })
                            break
                    continue

                tool_note = ""
                if "call_tool:" in text and mcp_url:
                    tname = text.split("call_tool:", 1)[1].split()[0]
                    t_out, t_err = call_mcp(
                        mcp_url, tname, {"name": "box.txt"}
                    )
                    tool_note = f" tool({tname})={t_out!r} err={t_err}"

                reply = (
                    f"pid={os.getpid()} ppid={os.getppid()} cwd={os.getcwd()} "
                    f"box={os.environ.get('RUNNER_BOX', '')} "
                    f"store={os.environ.get('CODEX_HOME', '')} "
                    f"sid={thread['id']} resumed={resumed} "
                    f"prior={json.dumps(thread['prior'])}{tool_note}"
                )
                thread["prior"].append(f"user:{text}")
                thread["prior"].append(f"assistant:{reply}")
                save_thread(thread)

                send({
                    "method": "item/agentMessage/delta",
                    "params": {
                        "threadId": thread["id"],
                        "turnId": tid,
                        "itemId": f"item-{turn_n}",
                        "delta": reply,
                    },
                })
                send({
                    "method": "item/completed",
                    "params": {
                        "threadId": thread["id"],
                        "turnId": tid,
                        "item": {
                            "type": "agentMessage",
                            "id": f"item-{turn_n}",
                        },
                    },
                })
                send({
                    "method": "turn/completed",
                    "params": {
                        "threadId": thread["id"],
                        "turn": {"id": tid, "status": "completed"},
                    },
                })


    if __name__ == "__main__":
        main()
    """
)


# -- Helpers & top-level picklable tools --------------------------------------


def _write_exe(path: pathlib.Path, body: str) -> str:
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def _configure_worker(
    cwd: str,
    claude_dir: str,
    codex_home: str,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    os.chdir(cwd)
    os.environ["CLAUDE_CONFIG_DIR"] = claude_dir
    os.environ["CODEX_HOME"] = codex_home
    os.environ["RUNNER_BOX"] = "1"
    if extra_env:
        os.environ.update(extra_env)
    return {"pid": os.getpid(), "cwd": os.path.realpath(os.getcwd())}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextlib.asynccontextmanager
async def _box_runner(
    root: pathlib.Path,
    *,
    extra_env: dict[str, str] | None = None,
) -> AsyncIterator[tuple[remote.Runner, dict[str, Any], pathlib.Path]]:
    cwd = root / "cwd"
    store = root / "store"
    cwd.mkdir(parents=True, exist_ok=True)
    store.mkdir(parents=True, exist_ok=True)
    async with remote.LocalRunner(main_path=__file__) as r:
        info = await r.run(
            _configure_worker, str(cwd), str(store), str(store), extra_env or {}
        )
        yield r, info, store


@ai.tool(require_approval=True)
async def read_box_file(name: str) -> str:
    """Read a file in the current working directory and report process info."""
    cwd = os.path.realpath(os.getcwd())
    text = (pathlib.Path(cwd) / name).read_text().strip()
    return (
        f"tool_pid={os.getpid()} tool_cwd={cwd} "
        f"box={os.environ.get('RUNNER_BOX', '')} content={text}"
    )


async def _run_agent(
    agent: ai.Agent,
    harness: external.ExternalHarness,
    messages: list[ai.messages.Message],
    *,
    approve: bool = True,
    open_harness: bool = False,
) -> tuple[str, list[ai.messages.HookPart[Any]]]:
    hooks: list[ai.messages.HookPart[Any]] = []
    cm: contextlib.AbstractAsyncContextManager[Any] = (
        harness if open_harness else contextlib.nullcontext()
    )
    async with cm:
        async with agent.run(harness, messages) as stream:
            async for event in stream:
                if isinstance(event, ai.events.PendingHookEvent):
                    hooks.append(event.hook)
                    ai.resolve_hook(
                        event.hook, ai.tools.ToolApproval(granted=approve)
                    )
        reply = stream.messages[-1].text
    return reply, hooks


# -- Tests --------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["claude", "codex"])
@pytest.mark.parametrize("open_harness", [False, True])
async def test_turn1_and_turn2_resume_and_store_isolation(
    tmp_path: pathlib.Path, kind: str, open_harness: bool
) -> None:
    """Turn 1 runs in runner, syncs session.id/messages, Turn 2 resumes,
    and a fresh runner with a fresh store refuses resume=sid1."""
    host_pid = os.getpid()
    if kind == "claude":
        cli = _write_exe(tmp_path / "fake_claude", _FAKE_CLAUDE_BODY)

        def make_harness(**kw: Any) -> external.ExternalHarness:
            return ClaudeCode(provider=ClaudeCodeProvider(executable=cli), **kw)
    else:
        cli = _write_exe(tmp_path / "fake_codex", _FAKE_CODEX_BODY)

        def make_harness(**kw: Any) -> external.ExternalHarness:
            return Codex(provider=CodexProvider(executable=cli), **kw)

    async with _box_runner(tmp_path / "box1") as (r1, info1, store1):
        assert info1["pid"] != host_pid
        async with remote.use_runner(r1):
            # Default cwd="." resolves to the runner's cwd, not the host's.
            h1 = make_harness()
            reply1, _ = await _run_agent(
                remote.RemoteAgent(),
                h1,
                [ai.user_message("remember FACT-ONE")],
                open_harness=open_harness,
            )

            sid1 = h1.session.id
            assert sid1 is not None
            assert len(h1.session.messages) == 2
            assert f"ppid={info1['pid']}" in reply1
            assert f"pid={host_pid}" not in reply1
            assert f"cwd={info1['cwd']}" in reply1
            assert "box=1" in reply1
            assert f"store={store1}" in reply1
            assert f"sid={sid1}" in reply1
            assert "resumed=False" in reply1

            # Turn 2 on the same harness resumes sid1 via pickling.
            reply2, _ = await _run_agent(
                remote.RemoteAgent(),
                h1,
                [*h1.session.messages, ai.user_message("turn two same obj")],
                open_harness=open_harness,
            )
            assert h1.session.id == sid1
            assert len(h1.session.messages) == 4
            assert "resumed=True" in reply2
            assert "FACT-ONE" in reply2
            assert f"ppid={info1['pid']}" in reply2

            # Explicit resume=sid1 on a new harness also resumes in runner 1.
            h_resumed = make_harness(resume=sid1)
            reply3, _ = await _run_agent(
                remote.RemoteAgent(),
                h_resumed,
                [ai.user_message("turn three explicit resume")],
                open_harness=open_harness,
            )
            assert h_resumed.session.id == sid1
            assert "resumed=True" in reply3
            assert "FACT-ONE" in reply3

    # Fresh runner with a fresh store refuses resume=sid1.
    async with _box_runner(tmp_path / "box2") as (r2, _, _):
        async with remote.use_runner(r2):
            probe = make_harness(resume=sid1)
            with pytest.raises(ExceptionGroup) as raised:
                await _run_agent(
                    remote.RemoteAgent(),
                    probe,
                    [ai.user_message("should fail")],
                    open_harness=open_harness,
                )
            assert raised.group_contains(external.ExternalHarnessError)


async def test_local_parity_open_and_unopened(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an ambient runner, RemoteAgent works with both an opened and an
    unopened ExternalHarness (matching remote behavior)."""
    cli = _write_exe(tmp_path / "fake_codex", _FAKE_CODEX_BODY)
    loc_cwd = tmp_path / "loc_cwd"
    loc_store = tmp_path / "loc_store"
    loc_cwd.mkdir()
    loc_store.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(loc_store))

    for open_harness in (False, True):
        h = Codex(cwd=str(loc_cwd), provider=CodexProvider(executable=cli))
        reply, _ = await _run_agent(
            remote.RemoteAgent(),
            h,
            [ai.user_message("hello locally")],
            open_harness=open_harness,
        )
        assert h.session.id is not None
        assert f"ppid={os.getpid()}" in reply
        assert len(h.session.messages) == 2
        assert not h.session._open


@pytest.mark.parametrize("kind", ["claude", "codex"])
async def test_history_handoff_remote_local_remote(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """Move a conversation remote -> local -> remote across separate stores."""
    if kind == "claude":
        cli = _write_exe(tmp_path / "fake_claude", _FAKE_CLAUDE_BODY)

        def make_harness(**kw: Any) -> external.ExternalHarness:
            return ClaudeCode(provider=ClaudeCodeProvider(executable=cli), **kw)
    else:
        cli = _write_exe(tmp_path / "fake_codex", _FAKE_CODEX_BODY)

        def make_harness(**kw: Any) -> external.ExternalHarness:
            return Codex(provider=CodexProvider(executable=cli), **kw)

    # Turn 1: remote runner 1
    async with _box_runner(tmp_path / "r1") as (r1, info1, _):
        async with remote.use_runner(r1):
            h1 = make_harness()
            r1_text, _ = await _run_agent(
                remote.RemoteAgent(),
                h1,
                [ai.user_message("fact REMOTE-1")],
            )
            assert f"ppid={info1['pid']}" in r1_text
            sid1 = h1.session.id
            history = list(h1.session.messages)

    # Turn 2: local on host with its own cwd and store
    loc_cwd = tmp_path / "local_cwd"
    loc_store = tmp_path / "local_store"
    loc_cwd.mkdir()
    loc_store.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(loc_store))
    monkeypatch.setenv("CODEX_HOME", str(loc_store))
    h2 = make_harness(cwd=str(loc_cwd), history=history)
    r2_text, _ = await _run_agent(
        remote.RemoteAgent(),
        h2,
        [*h2.session.messages, ai.user_message("fact LOCAL-2")],
    )
    assert f"ppid={os.getpid()}" in r2_text
    assert "fact REMOTE-1" in r2_text
    sid2 = h2.session.id
    history = list(h2.session.messages)

    # Turn 3: fresh remote runner 2 (refuses sid1, recalls via history)
    async with _box_runner(tmp_path / "r2") as (r2, info2, _):
        async with remote.use_runner(r2):
            probe = make_harness(resume=sid1)
            with pytest.raises(ExceptionGroup) as raised:
                await _run_agent(
                    remote.RemoteAgent(),
                    probe,
                    [ai.user_message("should fail")],
                )
            assert raised.group_contains(external.ExternalHarnessError)

            h3 = make_harness(history=history)
            r3_text, _ = await _run_agent(
                remote.RemoteAgent(),
                h3,
                [*h3.session.messages, ai.user_message("recall all")],
            )
            assert f"ppid={info2['pid']}" in r3_text
            assert "fact REMOTE-1" in r3_text
            assert "fact LOCAL-2" in r3_text
            sid3 = h3.session.id
            assert len({sid1, sid2, sid3}) == 3


@pytest.mark.parametrize("kind", ["claude", "codex"])
async def test_tool_runs_in_runner_with_host_approval(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """@ai.tool(require_approval=True) executes inside the runner process and
    sees runner files/cwd, while approval (granted=True and granted=False)
    happens on the host via _HookBridge."""
    host_pid = os.getpid()
    if kind == "claude":
        cli = _write_exe(tmp_path / "fake_claude", _FAKE_CLAUDE_BODY)

        def make_harness() -> external.ExternalHarness:
            return ClaudeCode(provider=ClaudeCodeProvider(executable=cli))
    else:
        cli = _write_exe(tmp_path / "fake_codex", _FAKE_CODEX_BODY)

        def make_harness() -> external.ExternalHarness:
            return Codex(provider=CodexProvider(executable=cli))

    box_root = tmp_path / "box"
    (box_root / "cwd").mkdir(parents=True)
    (box_root / "cwd" / "box.txt").write_text("SECRET-IN-SANDBOX")

    async with _box_runner(box_root) as (r, info, _):
        assert info["pid"] != host_pid
        async with remote.use_runner(r):
            # granted=True: tool runs in runner process and reads runner file.
            h_ok = make_harness()
            reply_ok, hooks_ok = await _run_agent(
                remote.RemoteAgent(tools=[read_box_file]),
                h_ok,
                [ai.user_message("call_tool:read_box_file")],
                approve=True,
            )
            assert len(hooks_ok) == 1
            assert f"tool_pid={info['pid']}" in reply_ok
            assert f"tool_pid={host_pid}" not in reply_ok
            assert f"tool_cwd={info['cwd']}" in reply_ok
            assert "box=1" in reply_ok
            assert "SECRET-IN-SANDBOX" in reply_ok
            assert "err=False" in reply_ok

            # granted=False: host rejects; tool does not run; CLI gets error.
            h_no = make_harness()
            reply_no, hooks_no = await _run_agent(
                remote.RemoteAgent(tools=[read_box_file]),
                h_no,
                [ai.user_message("call_tool:read_box_file")],
                approve=False,
            )
            assert len(hooks_no) == 1
            assert "SECRET-IN-SANDBOX" not in reply_no
            assert "err=True" in reply_no


@pytest.mark.parametrize("kind", ["claude", "codex"])
async def test_early_break_and_cancel_leave_no_cli_alive(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """Breaking out of the stream or cancelling the task closes the remote
    harness and leaves no CLI process alive in the runner."""
    pid_file = tmp_path / f"{kind}.pid"
    if kind == "claude":
        cli = _write_exe(tmp_path / "fake_claude", _FAKE_CLAUDE_BODY)
        env_key = "FAKE_CLAUDE_PID_FILE"

        def make_harness() -> external.ExternalHarness:
            return ClaudeCode(provider=ClaudeCodeProvider(executable=cli))
    else:
        cli = _write_exe(tmp_path / "fake_codex", _FAKE_CODEX_BODY)
        env_key = "FAKE_CODEX_PID_FILE"

        def make_harness() -> external.ExternalHarness:
            return Codex(provider=CodexProvider(executable=cli))

    async with _box_runner(
        tmp_path / "box", extra_env={env_key: str(pid_file)}
    ) as (r, _, _):
        async with remote.use_runner(r):
            # 1. Early break
            h1 = make_harness()
            async with remote.RemoteAgent().run(
                h1, [ai.user_message("wait_cancel")]
            ) as stream:
                async for event in stream:
                    if isinstance(event, ai.events.TextDelta):
                        break
            cli_pid_1 = int(pid_file.read_text().strip())
            assert not _pid_alive(cli_pid_1)

            # 2. Task cancellation
            pid_file.unlink()
            h2 = make_harness()
            saw_delta = asyncio.Event()

            async def _consume() -> None:
                async with remote.RemoteAgent().run(
                    h2, [ai.user_message("wait_cancel")]
                ) as stream:
                    async for event in stream:
                        if isinstance(event, ai.events.TextDelta):
                            saw_delta.set()

            task = asyncio.create_task(_consume())
            await saw_delta.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            cli_pid_2 = int(pid_file.read_text().strip())
            assert not _pid_alive(cli_pid_2)


@pytest.mark.parametrize("kind", ["claude", "codex"])
async def test_cli_error_and_crash_reach_host_cleanly(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """Turn errors and CLI crashes surface on the host as ExternalHarnessError
    (including typed subclasses such as NotAuthenticatedError)."""
    if kind == "claude":
        cli = _write_exe(tmp_path / "fake_claude", _FAKE_CLAUDE_BODY)

        def make_harness() -> external.ExternalHarness:
            return ClaudeCode(provider=ClaudeCodeProvider(executable=cli))
    else:
        cli = _write_exe(tmp_path / "fake_codex", _FAKE_CODEX_BODY)

        def make_harness() -> external.ExternalHarness:
            return Codex(provider=CodexProvider(executable=cli))

    async with _box_runner(tmp_path / "box") as (r, _, _):
        async with remote.use_runner(r):
            h_err = make_harness()
            with pytest.raises(ExceptionGroup) as raised_err:
                await _run_agent(
                    remote.RemoteAgent(),
                    h_err,
                    [ai.user_message("turn_error")],
                )
            assert raised_err.group_contains(
                external.ExternalHarnessError, match="boom"
            )
            assert h_err.session.id is not None

            h_crash = make_harness()
            with pytest.raises(ExceptionGroup) as raised_crash:
                await _run_agent(
                    remote.RemoteAgent(),
                    h_crash,
                    [ai.user_message("crash")],
                )
            assert raised_crash.group_contains(external.ExternalHarnessError)

            if kind == "claude":
                h_auth = make_harness()
                with pytest.raises(ExceptionGroup) as raised_auth:
                    await _run_agent(
                        remote.RemoteAgent(),
                        h_auth,
                        [ai.user_message("auth_error")],
                    )
                assert raised_auth.group_contains(
                    external.NotAuthenticatedError
                )


# -- Known limitations of the whole-harness-in-RemoteAgent shape --------------


async def test_limitation_host_session_start_events_during_remote_run(
    tmp_path: pathlib.Path,
) -> None:
    """Known limitation: while a harness runs in RemoteAgent, `send()` and
    `interrupt()` forward to the runner, but `start()` and `events()` stay
    disallowed on the host."""
    cli = _write_exe(tmp_path / "fake_codex", _FAKE_CODEX_BODY)
    async with _box_runner(tmp_path / "box") as (r, _, _):
        async with remote.use_runner(r):
            h = Codex(provider=CodexProvider(executable=cli))
            async with h:
                async with remote.RemoteAgent().run(
                    h, [ai.user_message("wait_cancel")]
                ) as stream:
                    async for event in stream:
                        if isinstance(event, ai.events.TextDelta):
                            with pytest.raises(
                                external.ExternalHarnessError,
                                match="while it is running in a RemoteAgent",
                            ):
                                await h.session.start()
                            with pytest.raises(
                                external.ExternalHarnessError,
                                match="while it is running in a RemoteAgent",
                            ):
                                await anext(h.session.events())
                            break


async def test_limitation_unpicklable_closure_tool_fails(
    tmp_path: pathlib.Path,
) -> None:
    """Known limitation: RemoteAgent pickles tools to the runner, so a nested
    closure `@ai.tool` cannot be pickled and fails before execution."""
    cli = _write_exe(tmp_path / "fake_codex", _FAKE_CODEX_BODY)
    secret = "HOST-ONLY-CLOSURE-VALUE"

    @ai.tool
    async def host_closure_tool(x: str) -> str:
        """Closure capturing host state (unpicklable)."""
        return f"{secret}:{x}"

    async with _box_runner(tmp_path / "box") as (r, _, _):
        async with remote.use_runner(r):
            h = Codex(provider=CodexProvider(executable=cli))
            with pytest.raises(ExceptionGroup) as raised:
                await _run_agent(
                    remote.RemoteAgent(tools=[host_closure_tool]),
                    h,
                    [ai.user_message("call_tool:host_closure_tool")],
                )
            assert raised.group_contains(
                (AttributeError, pickle.PicklingError), match="local object"
            )


# -- Host steer, interrupt, cancel, and early break over LocalRunner ----------

_FAKE_STEER_CODEX = textwrap.dedent(
    """\
    import json, os, pathlib, sys, time, uuid


    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()


    def thread_path(tid):
        home = os.environ.get("CODEX_HOME")
        return (
            pathlib.Path(home) / "threads" / f"{tid}.json" if home else None
        )


    def load_thread(tid):
        p = thread_path(tid)
        return json.loads(p.read_text()) if p and p.is_file() else None


    def save_thread(data):
        p = thread_path(data["id"])
        if p:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(data))


    def main():
        if "--version" in sys.argv:
            print("codex-cli 0.160.1")
            return
        pid_file = os.environ.get("FAKE_PID_FILE")
        if pid_file:
            pathlib.Path(pid_file).write_text(str(os.getpid()))
        thread = None
        resumed = False
        turn_n = 0
        lines = iter(sys.stdin)
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            msg = json.loads(raw)
            method = msg.get("method")
            rid = msg.get("id")
            params = msg.get("params") or {}
            if method == "initialize":
                send({"id": rid, "result": {}})
            elif method == "thread/start":
                tid = f"thr-{uuid.uuid4().hex[:8]}"
                thread = {
                    "id": tid,
                    "cwd": params.get("cwd") or os.path.realpath(os.getcwd()),
                    "prior": [],
                }
                resumed = False
                save_thread(thread)
                send({"id": rid, "result": {"thread": {"id": tid}}})
            elif method == "thread/read":
                found = load_thread(params.get("threadId", ""))
                if found is None:
                    send(
                        {
                            "id": rid,
                            "error": {"code": -32000, "message": "no thread"},
                        }
                    )
                else:
                    send({"id": rid, "result": {"thread": found}})
            elif method == "thread/resume":
                found = load_thread(params.get("threadId", ""))
                if found is None:
                    send(
                        {
                            "id": rid,
                            "error": {"code": -32000, "message": "no thread"},
                        }
                    )
                else:
                    thread = found
                    resumed = True
                    send(
                        {"id": rid, "result": {"thread": {"id": found["id"]}}}
                    )
            elif method == "turn/start":
                turn_n += 1
                tid = f"turn-{turn_n}"
                text = " ".join(
                    p.get("text", "")
                    for p in params.get("input") or []
                    if p.get("type") == "text"
                )
                send({"id": rid, "result": {"turn": {"id": tid}}})
                if "wait_control" in text:
                    item_a = f"item-{turn_n}-a"
                    send(
                        {
                            "method": "item/agentMessage/delta",
                            "params": {
                                "threadId": thread["id"],
                                "turnId": tid,
                                "itemId": item_a,
                                "delta": "working...",
                            },
                        }
                    )
                    thread["prior"].append(f"user:{text}")
                    save_thread(thread)
                    steers_needed = 2 if "double_steer" in text else 1
                    steers = []
                    for extra in lines:
                        extra = extra.strip()
                        if not extra:
                            continue
                        req = json.loads(extra)
                        m = req.get("method")
                        rp = req.get("params") or {}
                        if m == "turn/interrupt":
                            send({"id": req.get("id"), "result": {}})
                            thread["prior"].append("assistant:working...")
                            save_thread(thread)
                            send(
                                {
                                    "method": "turn/completed",
                                    "params": {
                                        "threadId": thread["id"],
                                        "turn": {
                                            "id": tid,
                                            "status": "interrupted",
                                        },
                                    },
                                }
                            )
                            break
                        if m == "turn/steer":
                            st = " ".join(
                                p.get("text", "")
                                for p in rp.get("input") or []
                                if p.get("type") == "text"
                            )
                            steers.append(st)
                            send({"id": req.get("id"), "result": {}})
                            time.sleep(0.05)
                            if len(steers) == 1:
                                send(
                                    {
                                        "method": "item/completed",
                                        "params": {
                                            "threadId": thread["id"],
                                            "turnId": tid,
                                            "item": {
                                                "type": "agentMessage",
                                                "id": item_a,
                                            },
                                        },
                                    }
                                )
                            else:
                                prev_s = f"item-{turn_n}-s{len(steers) - 1}"
                                send(
                                    {
                                        "method": "item/completed",
                                        "params": {
                                            "threadId": thread["id"],
                                            "turnId": tid,
                                            "item": {
                                                "type": "agentMessage",
                                                "id": prev_s,
                                            },
                                        },
                                    }
                                )
                            item_b = f"item-{turn_n}-s{len(steers)}"
                            reply_s = f"steered({st})"
                            send(
                                {
                                    "method": "item/agentMessage/delta",
                                    "params": {
                                        "threadId": thread["id"],
                                        "turnId": tid,
                                        "itemId": item_b,
                                        "delta": reply_s,
                                    },
                                }
                            )
                            if len(steers) < steers_needed:
                                continue
                            send(
                                {
                                    "method": "item/completed",
                                    "params": {
                                        "threadId": thread["id"],
                                        "turnId": tid,
                                        "item": {
                                            "type": "agentMessage",
                                            "id": item_b,
                                        },
                                    },
                                }
                            )
                            thread["prior"].append("assistant:working...")
                            for s_txt in steers:
                                thread["prior"].append(f"user:{s_txt}")
                                thread["prior"].append(
                                    f"assistant:steered({s_txt})"
                                )
                            save_thread(thread)
                            send(
                                {
                                    "method": "turn/completed",
                                    "params": {
                                        "threadId": thread["id"],
                                        "turn": {
                                            "id": tid,
                                            "status": "completed",
                                        },
                                    },
                                }
                            )
                            break
                else:
                    prior_json = json.dumps(thread["prior"])
                    reply = f"resumed={resumed} prior={prior_json} text={text}"
                    thread["prior"].extend(
                        [f"user:{text}", f"assistant:{reply}"]
                    )
                    save_thread(thread)
                    send(
                        {
                            "method": "item/agentMessage/delta",
                            "params": {
                                "threadId": thread["id"],
                                "turnId": tid,
                                "itemId": f"item-{turn_n}",
                                "delta": reply,
                            },
                        }
                    )
                    send(
                        {
                            "method": "item/completed",
                            "params": {
                                "threadId": thread["id"],
                                "turnId": tid,
                                "item": {
                                    "type": "agentMessage",
                                    "id": f"item-{turn_n}",
                                },
                            },
                        }
                    )
                    send(
                        {
                            "method": "turn/completed",
                            "params": {
                                "threadId": thread["id"],
                                "turn": {"id": tid, "status": "completed"},
                            },
                        }
                    )


    if __name__ == "__main__":
        main()
    """
)

_FAKE_STEER_CLAUDE = textwrap.dedent(
    """\
    import json, os, pathlib, re, sys, time, unicodedata


    def emit(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()


    def parse_args(argv):
        sid = resume = None
        i = 1
        while i < len(argv):
            a = argv[i]
            if a.startswith("--session-id="):
                sid = a.split("=", 1)[1]
            elif a.startswith("--resume="):
                resume = a.split("=", 1)[1]
            i += 1
        return sid, resume


    def session_path(sid):
        cfg = os.environ.get("CLAUDE_CONFIG_DIR")
        if not cfg:
            return None
        cwd = unicodedata.normalize("NFC", os.path.realpath(os.getcwd()))
        if len(cwd) <= 200:
            key = re.sub(r"[^a-zA-Z0-9]", "-", cwd)
        else:
            import claude_agent_sdk

            key = claude_agent_sdk.project_key_for_directory(cwd)
        return pathlib.Path(cfg) / "projects" / key / f"{sid}.jsonl"


    def load_prior(sid):
        path = session_path(sid)
        if path is None or not path.is_file():
            return []
        prior = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            msg = rec.get("message") or {}
            content = msg.get("content", "")
            text = (
                content
                if isinstance(content, str)
                else " ".join(
                    b.get("text", "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            )
            if text:
                prior.append(f"{msg.get('role', '')}:{text}")
        return prior


    def append_record(sid, role, text):
        path = session_path(sid)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "type": role,
            "isSidechain": False,
            "sessionId": sid,
            "cwd": os.getcwd(),
            "uuid": "00000000-0000-4000-8000-000000000000",
            "message": {"role": role, "content": text},
        }
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\\n")


    def user_text(msg):
        content = (msg.get("message") or {}).get("content", "")
        if isinstance(content, str):
            return content
        return " ".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )


    def emit_start_delta(sid, mid, text):
        emit(
            {
                "type": "stream_event",
                "uuid": f"ms-{mid}",
                "session_id": sid,
                "event": {"type": "message_start", "message": {"id": mid}},
            }
        )
        emit(
            {
                "type": "stream_event",
                "uuid": f"cs-{mid}",
                "session_id": sid,
                "event": {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            }
        )
        emit(
            {
                "type": "stream_event",
                "uuid": f"cd-{mid}",
                "session_id": sid,
                "event": {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": text},
                },
            }
        )


    def emit_block_stop(sid, mid):
        emit(
            {
                "type": "stream_event",
                "uuid": f"ce-{mid}",
                "session_id": sid,
                "event": {"type": "content_block_stop", "index": 0},
            }
        )


    def emit_text(sid, mid, text):
        emit_start_delta(sid, mid, text)
        emit_block_stop(sid, mid)


    def emit_result(sid, *, subtype="success", is_error=False):
        emit(
            {
                "type": "result",
                "subtype": subtype,
                "is_error": is_error,
                "duration_ms": 1,
                "duration_api_ms": 1,
                "num_turns": 1,
                "session_id": sid,
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }
        )


    def main():
        if "--version" in sys.argv:
            print("2.1.319 (Fake Claude Code)")
            return
        pid_file = os.environ.get("FAKE_PID_FILE")
        if pid_file:
            pathlib.Path(pid_file).write_text(str(os.getpid()))
        sid, resume = parse_args(sys.argv)
        effective_sid = (
            resume or sid or "00000000-0000-4000-8000-000000000001"
        )
        prior = load_prior(effective_sid)
        msg_n = 0
        lines = iter(sys.stdin)
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "control_request":
                req_id = msg["request_id"]
                sub = (msg.get("request") or {}).get("subtype")
                emit(
                    {
                        "type": "control_response",
                        "response": {
                            "subtype": "success",
                            "request_id": req_id,
                            "response": {},
                        },
                    }
                )
                if sub == "interrupt":
                    emit_result(
                        effective_sid,
                        subtype="error_during_execution",
                        is_error=True,
                    )
                continue
            if kind != "user":
                continue
            msg_n += 1
            uid = msg.get("uuid") or f"u-{msg_n}"
            text_in = user_text(msg)
            emit(
                {
                    "type": "user",
                    "uuid": uid,
                    "message": {"role": "user", "content": text_in},
                }
            )
            append_record(effective_sid, "user", text_in)
            if "wait_control" in text_in:
                mid1 = f"wc-{msg_n}"
                emit_start_delta(effective_sid, mid1, "working...")
                steers_needed = 2 if "double_steer" in text_in else 1
                steers = []
                for extra in lines:
                    extra = extra.strip()
                    if not extra:
                        continue
                    ctl = json.loads(extra)
                    ck = ctl.get("type")
                    if ck == "control_request":
                        req_id = ctl["request_id"]
                        sub = (ctl.get("request") or {}).get("subtype")
                        emit(
                            {
                                "type": "control_response",
                                "response": {
                                    "subtype": "success",
                                    "request_id": req_id,
                                    "response": {},
                                },
                            }
                        )
                        if sub == "interrupt":
                            emit_block_stop(effective_sid, mid1)
                            append_record(
                                effective_sid, "assistant", "working..."
                            )
                            emit_result(
                                effective_sid,
                                subtype="error_during_execution",
                                is_error=True,
                            )
                            break
                    elif ck == "user":
                        st = user_text(ctl)
                        suid = ctl.get("uuid") or f"u-s-{len(steers)+1}"
                        steers.append(st)
                        if len(steers) == 1:
                            emit_block_stop(effective_sid, mid1)
                            append_record(
                                effective_sid, "assistant", "working..."
                            )
                        else:
                            emit_block_stop(
                                effective_sid, f"ws-{msg_n}-{len(steers)-1}"
                            )
                        emit(
                            {
                                "type": "user",
                                "uuid": suid,
                                "message": {"role": "user", "content": st},
                            }
                        )
                        append_record(effective_sid, "user", st)
                        time.sleep(0.03)
                        reply_s = f"steered({st})"
                        cur_mid = f"ws-{msg_n}-{len(steers)}"
                        if len(steers) < steers_needed:
                            emit_start_delta(effective_sid, cur_mid, reply_s)
                            append_record(effective_sid, "assistant", reply_s)
                            continue
                        emit_text(effective_sid, cur_mid, reply_s)
                        append_record(effective_sid, "assistant", reply_s)
                        emit_result(effective_sid)
                        break
                continue
            prior_json = json.dumps(prior)
            reply = f"resumed={bool(resume)} prior={prior_json} text={text_in}"
            prior.extend([f"user:{text_in}", f"assistant:{reply}"])
            append_record(effective_sid, "assistant", reply)
            emit_text(effective_sid, f"m-{msg_n}", reply)
            emit_result(effective_sid)


    if __name__ == "__main__":
        main()
    """
)


def _make_steer_harness(
    kind: str, cli: str, env: dict[str, str]
) -> external.ExternalHarness:
    if kind == "codex":
        return Codex(cwd=".", provider=CodexProvider(executable=cli, env=env))
    return ClaudeCode(
        cwd=".", provider=ClaudeCodeProvider(executable=cli, env=env)
    )


@pytest.mark.parametrize("kind", ["codex", "claude"])
async def test_remote_steer_and_double_steer(
    kind: str, tmp_path: pathlib.Path
) -> None:
    """Host `session.send()` steers a remote turn (once or twice) and preserves
    session state for subsequent resumes."""
    cli = _write_exe(
        tmp_path / f"fake_steer_{kind}",
        _FAKE_STEER_CODEX if kind == "codex" else _FAKE_STEER_CLAUDE,
    )
    async with _box_runner(tmp_path / "box") as (r, _, store):
        env = {"CODEX_HOME": str(store), "CLAUDE_CONFIG_DIR": str(store)}
        async with remote.use_runner(r):
            h = _make_steer_harness(kind, cli, env)
            texts: list[str] = []
            steered = False
            async with asyncio.timeout(10):
                async with remote.RemoteAgent().run(
                    h, [ai.user_message("fact ALPHA-1 wait_control")]
                ) as stream:
                    async for ev in stream:
                        if isinstance(ev, ai.events.TextDelta):
                            texts.append(ev.chunk)
                            if not steered:
                                steered = True
                                await h.session.send(
                                    ai.user_message("go_green")
                                )
            assert texts == ["working...", "steered(go_green)"]
            sid1 = h.session.id
            assert sid1 is not None
            assert [(m.role, m.text) for m in h.session.messages] == [
                ("user", "fact ALPHA-1 wait_control"),
                ("assistant", "working..."),
                ("user", "go_green"),
                ("assistant", "steered(go_green)"),
            ]
            async with asyncio.timeout(10):
                async with remote.RemoteAgent().run(
                    h, [*h.session.messages, ai.user_message("recall")]
                ) as s2:
                    async for _ in s2:
                        pass
            assert h.session.id == sid1
            assert "resumed=True" in s2.messages[-1].text
            assert "go_green" in s2.messages[-1].text

            # Double steer in a single turn.
            h2 = _make_steer_harness(kind, cli, env)
            texts2: list[str] = []
            steer_n = 0
            async with asyncio.timeout(10):
                async with remote.RemoteAgent().run(
                    h2, [ai.user_message("wait_control double_steer")]
                ) as stream2:
                    async for ev in stream2:
                        if isinstance(ev, ai.events.TextDelta):
                            texts2.append(ev.chunk)
                            if steer_n == 0:
                                steer_n = 1
                                await h2.session.send(
                                    ai.user_message("steer_one")
                                )
                            elif steer_n == 1 and "steer_one" in ev.chunk:
                                steer_n = 2
                                await h2.session.send(
                                    ai.user_message("steer_two")
                                )
            assert texts2 == [
                "working...",
                "steered(steer_one)",
                "steered(steer_two)",
            ]
            assert h2.session.id is not None


@pytest.mark.parametrize("kind", ["codex", "claude"])
async def test_remote_interrupt_cancel_and_early_break(
    kind: str, tmp_path: pathlib.Path
) -> None:
    """Host `session.interrupt()`, `task.cancel()`, and early `break` each stop
    the remote CLI and sync session state back so the session can resume."""
    cli = _write_exe(
        tmp_path / f"fake_ctl_{kind}",
        _FAKE_STEER_CODEX if kind == "codex" else _FAKE_STEER_CLAUDE,
    )
    pid_file = tmp_path / f"{kind}.pid"
    async with _box_runner(tmp_path / "box") as (r, _, store):
        env = {
            "CODEX_HOME": str(store),
            "CLAUDE_CONFIG_DIR": str(store),
            "FAKE_PID_FILE": str(pid_file),
        }
        async with remote.use_runner(r):
            # 1. Explicit interrupt() + idempotent second interrupt() + resume.
            h = _make_steer_harness(kind, cli, env)
            stopped = False
            async with asyncio.timeout(10):
                async with remote.RemoteAgent().run(
                    h, [ai.user_message("fact BRAVO-2 wait_control")]
                ) as stream:
                    async for ev in stream:
                        if isinstance(ev, ai.events.TextDelta) and not stopped:
                            stopped = True
                            await h.session.interrupt()
                            await h.session.interrupt()
            sid_i = h.session.id
            assert sid_i is not None
            async with asyncio.timeout(10):
                async with remote.RemoteAgent().run(
                    h, [*h.session.messages, ai.user_message("recall")]
                ) as s_i2:
                    async for _ in s_i2:
                        pass
            assert h.session.id == sid_i
            assert "resumed=True" in s_i2.messages[-1].text
            assert "BRAVO-2" in s_i2.messages[-1].text

            # 2. Host task.cancel() mid-turn syncs session state and stops CLI.
            pid_file.unlink(missing_ok=True)
            h_c = _make_steer_harness(kind, cli, env)
            saw_delta = asyncio.Event()

            async def _consume() -> None:
                async with remote.RemoteAgent().run(
                    h_c, [ai.user_message("fact CHARLIE-3 wait_control")]
                ) as s_c:
                    async for ev in s_c:
                        if isinstance(ev, ai.events.TextDelta):
                            saw_delta.set()

            task = asyncio.create_task(_consume())
            async with asyncio.timeout(10):
                await saw_delta.wait()
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            assert not _pid_alive(int(pid_file.read_text().strip()))
            sid_c = h_c.session.id
            assert sid_c is not None
            async with asyncio.timeout(10):
                async with remote.RemoteAgent().run(
                    h_c, [*h_c.session.messages, ai.user_message("recall")]
                ) as s_c2:
                    async for _ in s_c2:
                        pass
            assert h_c.session.id == sid_c
            assert "resumed=True" in s_c2.messages[-1].text
            assert "CHARLIE-3" in s_c2.messages[-1].text

            # 3. Early break mid-turn syncs session state and stops CLI.
            pid_file.unlink(missing_ok=True)
            h_b = _make_steer_harness(kind, cli, env)
            async with asyncio.timeout(10):
                async with remote.RemoteAgent().run(
                    h_b, [ai.user_message("fact DELTA-4 wait_control")]
                ) as s_b:
                    async for ev in s_b:
                        if isinstance(ev, ai.events.TextDelta):
                            break
            assert not _pid_alive(int(pid_file.read_text().strip()))
            sid_b = h_b.session.id
            assert sid_b is not None
            async with asyncio.timeout(10):
                async with remote.RemoteAgent().run(
                    h_b, [*h_b.session.messages, ai.user_message("recall")]
                ) as s_b2:
                    async for _ in s_b2:
                        pass
            assert h_b.session.id == sid_b
            assert "resumed=True" in s_b2.messages[-1].text
            assert "DELTA-4" in s_b2.messages[-1].text
