"""An external harness under an ambient runner: where its CLI runs.

Each test runs a real worker process (`LocalRunner`) and a fake `codex
app-server` executable. The fake writes each step it takes, with its parent
pid, to a log: the parent is the host or the worker.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import pathlib
import stat
import sys
import textwrap
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Any

import pydantic
import pytest

import ai
from ai import external, remote
from ai.external import _remote
from ai.external.codex import Codex, CodexProvider

FAKE_CODEX = textwrap.dedent(
    """\
    import atexit, json, os, pathlib, signal, sys, time, urllib.request, uuid

    HOME = pathlib.Path(os.environ["CODEX_HOME"])
    if os.environ.get("FAKE_SLOW_EXIT"):  # as a real CLI can be
        signal.signal(signal.SIGTERM, lambda *_: sys.exit())
        atexit.register(time.sleep, 0.3)

    def log(**entry):
        with open(os.environ["FAKE_LOG"], "a") as f:
            f.write(json.dumps({"ppid": os.getppid(), **entry}) + "\\n")

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()

    def note(method, thread, **params):
        send({"method": method, "params": {"threadId": thread, **params}})

    def say(thread, turn, item, text):
        note("item/agentMessage/delta", thread, turn=turn,
             turnId=turn, itemId=item, delta=text)

    def done(thread, turn, item):
        note("item/completed", thread, turnId=turn,
             item={"type": "agentMessage", "id": item})

    def end(thread, turn, status="completed", error=None):
        t = {"id": turn, "status": status}
        if error:
            t["error"] = {"message": error}
        note("turn/completed", thread, turn=t)

    def text_of(params):
        return " ".join(p["text"] for p in params["input"] if "text" in p)

    def call_tool(name):
        argv = sys.argv
        url = next(json.loads(a.split("=", 1)[1]) for a in argv
                   if a.startswith("mcp_servers.ai_sdk.url="))
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": name, "arguments": {}}})
        token = os.environ["AI_PYTHON_MCP_TOKEN"]
        request = urllib.request.Request(url, data=body.encode(), headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())["result"]["content"][0]["text"]

    if "--version" in sys.argv:
        print("codex-cli 0.160.1")
        sys.exit()
    log(step="start", pid=os.getpid())
    thread, turns, lines = "", 0, iter(sys.stdin)
    for line in lines:
        msg = json.loads(line)
        method, rid = msg.get("method"), msg.get("id")
        params = msg.get("params")
        if method == "thread/start":
            thread = f"thr-{uuid.uuid4().hex[:8]}"
            (HOME / thread).write_text(json.dumps({"cwd": params["cwd"]}))
            log(step="new", thread=thread)
            send({"id": rid, "result": {"thread": {"id": thread}}})
        elif method == "thread/read":
            saved = json.loads((HOME / params["threadId"]).read_text())
            send({"id": rid, "result": {"thread": saved}})
        elif method == "thread/resume":
            thread = params["threadId"]
            log(step="resume", thread=thread)
            send({"id": rid, "result": {"thread": {"id": thread}}})
        elif method == "turn/start":
            turns += 1
            turn, text = f"turn-{turns}", text_of(params)
            log(step="turn", text=text)
            send({"id": rid, "result": {"turn": {"id": turn}}})
            if text.startswith("tool:"):
                say(thread, turn, "a", "tool said " + call_tool(text[5:]))
            elif text == "boom":
                say(thread, turn, "a", "partial")
                time.sleep(0.3)
                end(thread, turn, "failed", "mid-turn boom")
                continue
            elif text == "wait":
                say(thread, turn, "a", "working")
                for line in lines:
                    req = json.loads(line)
                    send({"id": req["id"], "result": {}})
                    if req["method"] == "turn/interrupt":
                        end(thread, turn, "interrupted")
                        break
                    if req["method"] == "turn/steer":
                        done(thread, turn, "a")
                        steer = text_of(req["params"])
                        say(thread, turn, "b", "steered:" + steer)
                        done(thread, turn, "b")
                        end(thread, turn)
                        break
                continue
            else:
                say(thread, turn, "a", "echo:" + text)
            done(thread, turn, "a")
            end(thread, turn)
        elif rid is not None:
            send({"id": rid, "result": {}})
    """
)


@ai.tool(execution_strategy="remote")
async def where() -> str:
    """Say in which process this runs."""
    return f"pid={os.getpid()}"


class Fake:
    """The fake CLI, its log, and the harnesses that run it."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.log_path = root / "log.jsonl"
        self.cli = root / "codex"
        self.cli.write_text(f"#!{sys.executable}\n{FAKE_CODEX}")
        self.cli.chmod(self.cli.stat().st_mode | stat.S_IXUSR)
        (root / "home").mkdir()

    def harness(self, **env: str) -> Codex:
        env |= {"CODEX_HOME": str(self.root / "home")}
        env |= {"FAKE_LOG": str(self.log_path)}
        return Codex(
            cwd=str(self.root),
            provider=CodexProvider(executable=str(self.cli), env=env),
        )

    def log(self, step: str) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        entries = [
            json.loads(line) for line in self.log_path.read_text().splitlines()
        ]
        return [e for e in entries if e["step"] == step]


@pytest.fixture
def fake(tmp_path: pathlib.Path) -> Fake:
    return Fake(tmp_path)


# Not a fixture: the runner has to be closed in the task that opened it.
@contextlib.asynccontextmanager
async def _worker() -> AsyncIterator[int]:
    """Make a `LocalRunner` ambient; yield the pid of its worker."""
    async with (
        remote.LocalRunner(main_path=__file__) as runner,
        remote.use_runner(runner),
    ):
        yield await runner.run(os.getpid)


async def _run(
    agent: ai.Agent,
    harness: external.ExternalHarness,
    text: str,
    *,
    on_working: Callable[[], Awaitable[bool]] | None = None,
) -> str:
    """Run `agent` on `harness` with one more user message.

    At the delta "working", await `on_working()`, and stop reading if it
    returns True. Return the text of the last message.
    """
    messages = [*harness.session.messages, ai.user_message(text)]
    async with asyncio.timeout(10), agent.run(harness, messages) as stream:
        async for event in stream:
            if (
                isinstance(event, ai.events.TextDelta)
                and event.chunk == "working"
                and on_working is not None
                and await on_working()
            ):
                break
    return stream.messages[-1].text


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_stream_runs_the_cli_on_the_host(fake: Fake) -> None:
    async with _worker(), fake.harness() as harness:
        async with ai.stream(harness, [ai.user_message("hi")]) as s:
            async for _ in s:
                pass
    assert s.text == "echo:hi"
    assert [e["ppid"] for e in fake.log("turn")] == [os.getpid()]


async def test_agent_runs_the_cli_on_the_host_and_a_marked_tool_remote(
    fake: Fake,
) -> None:
    async with _worker() as worker, fake.harness() as harness:
        output = await _run(ai.Agent(tools=[where]), harness, "tool:where")
    assert output == f"tool said pid={worker}"
    assert [e["ppid"] for e in fake.log("turn")] == [os.getpid()]


async def test_remote_agent_runs_the_cli_in_the_worker(fake: Fake) -> None:
    async with _worker() as worker, fake.harness() as harness:
        output = await _run(remote.RemoteAgent(), harness, "hi")
    assert output == "echo:hi"
    assert [e["ppid"] for e in fake.log("start")] == [worker]


async def test_remote_agent_without_a_runner_runs_the_cli_here(
    fake: Fake,
) -> None:
    async with fake.harness() as harness:
        output = await _run(remote.RemoteAgent(), harness, "hi")
    assert output == "echo:hi"
    assert [e["ppid"] for e in fake.log("start")] == [os.getpid()]


async def test_a_host_steer_reaches_the_worker_cli(fake: Fake) -> None:
    async with _worker(), fake.harness() as harness:

        async def steer() -> bool:
            await harness.session.send(ai.user_message("left"))
            return False

        output = await _run(
            remote.RemoteAgent(), harness, "wait", on_working=steer
        )
        assert output == "steered:left"
        assert [(m.role, m.text) for m in harness.session.messages] == [
            ("user", "wait"),
            ("assistant", "working"),
            ("user", "left"),
            ("assistant", "steered:left"),
        ]


async def test_a_host_interrupt_stops_the_remote_turn(fake: Fake) -> None:
    async with _worker(), fake.harness() as harness:

        async def interrupt() -> bool:
            await harness.session.interrupt()
            return False

        output = await _run(
            remote.RemoteAgent(), harness, "wait", on_working=interrupt
        )
    assert output == "working"
    assert harness.session.messages[-1].provider_metadata == {
        "external": {"stop_reason": "interrupted"}
    }


async def test_the_host_refuses_cli_work_during_a_remote_run(
    fake: Fake,
) -> None:
    async with _worker() as worker, fake.harness() as harness:

        async def refused() -> bool:
            with pytest.raises(external.ExternalHarnessError):
                await harness.session.start()
            with pytest.raises(external.ExternalHarnessError):
                await anext(harness.session.events())
            with pytest.raises(external.ExternalHarnessError):
                async with ai.stream(harness, [ai.user_message("x")]) as s:
                    await anext(s)
            await harness.session.interrupt()
            return False

        await _run(remote.RemoteAgent(), harness, "wait", on_working=refused)
    assert [e["ppid"] for e in fake.log("start")] == [worker]


async def test_a_second_remote_run_continues_the_session(fake: Fake) -> None:
    async with _worker(), fake.harness() as harness:
        await _run(remote.RemoteAgent(), harness, "one")
        [new] = fake.log("new")
        assert harness.session.id == new["thread"]
        output = await _run(remote.RemoteAgent(), harness, "two")
    assert output == "echo:two"
    assert [e["thread"] for e in fake.log("resume")] == [new["thread"]]
    assert [e["text"] for e in fake.log("turn")] == ["one", "two"]
    assert [(m.role, m.text) for m in harness.session.messages] == [
        ("user", "one"),
        ("assistant", "echo:one"),
        ("user", "two"),
        ("assistant", "echo:two"),
    ]


async def test_a_remote_run_continues_a_host_session(fake: Fake) -> None:
    async with _worker() as worker, fake.harness() as harness:
        await _run(ai.Agent(), harness, "one")
        await _run(remote.RemoteAgent(), harness, "two")
    host_start, worker_start = fake.log("start")
    assert (host_start["ppid"], worker_start["ppid"]) == (os.getpid(), worker)
    assert not _alive(host_start["pid"])
    [new] = fake.log("new")
    assert [e["thread"] for e in fake.log("resume")] == [new["thread"]]
    assert [m.text for m in harness.session.messages] == [
        "one",
        "echo:one",
        "two",
        "echo:two",
    ]


async def _stop() -> bool:
    return True


async def test_stopping_to_read_keeps_the_session(fake: Fake) -> None:
    async with _worker(), fake.harness(FAKE_SLOW_EXIT="1") as harness:
        await _run(remote.RemoteAgent(), harness, "wait", on_working=_stop)
        [new] = fake.log("new")
        assert harness.session.id == new["thread"]
        assert [m.text for m in harness.session.messages] == ["wait"]
        # At once: the worker may still stop the last CLI.
        output = await _run(remote.RemoteAgent(), harness, "again")
    assert output == "echo:again"
    assert [e["thread"] for e in fake.log("resume")] == [new["thread"]]


async def test_stopping_to_read_ends_the_worker_cli(fake: Fake) -> None:
    async with _worker(), fake.harness() as harness:
        await _run(remote.RemoteAgent(), harness, "wait", on_working=_stop)
        [start] = fake.log("start")
        async with asyncio.timeout(5):
            while _alive(start["pid"]):
                await asyncio.sleep(0.01)


async def test_a_closed_harness_raises_before_the_worker(fake: Fake) -> None:
    async with _worker():
        with pytest.raises(ExceptionGroup) as raised:
            await _run(remote.RemoteAgent(), fake.harness(), "hi")
    assert raised.group_contains(external.ExternalHarnessError)
    assert fake.log("start") == []


async def test_a_remote_run_raises_during_a_host_model_call(
    fake: Fake,
) -> None:
    async with _worker(), fake.harness() as harness:
        async with ai.stream(harness, [ai.user_message("wait")]) as s:
            async for event in s:
                if isinstance(event, ai.events.TextDelta):
                    with pytest.raises(ExceptionGroup) as raised:
                        await _run(remote.RemoteAgent(), harness, "blocked")
                    assert raised.group_contains(external.ExternalHarnessError)
                    break
    assert [e["ppid"] for e in fake.log("start")] == [os.getpid()]


async def test_a_worker_turn_failure_leaves_the_error_reply_on_the_host(
    fake: Fake,
) -> None:
    async with _worker(), fake.harness() as harness:
        with pytest.raises(ExceptionGroup) as raised:
            await _run(remote.RemoteAgent(), harness, "boom")
    assert raised.group_contains(remote.RemoteError)
    assert [(m.role, m.text) for m in harness.session.messages] == [
        ("user", "boom"),
        ("assistant", "partial"),
    ]
    assert harness.session.messages[-1].provider_metadata == {
        "external": {"error": "codex turn failed: mid-turn boom"}
    }


async def test_two_remote_runs_cannot_bind_a_live_host_cli_at_once(
    fake: Fake,
) -> None:
    async with _worker() as worker, fake.harness(FAKE_SLOW_EXIT="1") as harness:
        await _run(ai.Agent(), harness, "host")
        results = await asyncio.gather(
            _run(remote.RemoteAgent(), harness, "first"),
            _run(remote.RemoteAgent(), harness, "second"),
            return_exceptions=True,
        )
    outputs = [r for r in results if isinstance(r, str)]
    errors = [r for r in results if isinstance(r, BaseException)]
    assert outputs in (["echo:first"], ["echo:second"])
    assert len(errors) == 1
    assert isinstance(errors[0], ExceptionGroup)
    assert (
        errors[0].subgroup(
            lambda exc: isinstance(exc, external.ExternalHarnessError)
            and "already" in str(exc)
        )
        is not None
    )
    assert [e["ppid"] for e in fake.log("start")] == [os.getpid(), worker]


class _Weather(pydantic.BaseModel):
    temp: int


@ai.tool
async def _weather() -> _Weather:
    """Return the temperature."""
    return _Weather(temp=72)


def test_remote_state_validates_tool_results_against_agent_tools(
    fake: Fake,
) -> None:
    harness = fake.harness()
    before = [ai.user_message("before")]
    harness.session.id = "thr-before"
    harness.session.messages = list(before)
    bad_state: dict[str, pydantic.JsonValue] = {
        "id": "thr-bad",
        "messages": [
            {
                "role": "tool",
                "parts": [
                    {
                        "kind": "tool_result",
                        "tool_call_id": "tc-1",
                        "tool_name": "_weather",
                        "result": {"temp": "hot"},
                    }
                ],
            }
        ],
    }

    with pytest.raises(pydantic.ValidationError, match="temp"):
        _remote.load(harness, bad_state, [_weather])

    assert harness.session.id == "thr-before"
    assert harness.session.messages == before


@ai.tool
async def _pair() -> tuple[int, str]:
    """Return a temperature and unit."""
    return (72, "F")


async def test_remote_agent_validates_session_tool_results_with_its_tools(
    fake: Fake,
) -> None:
    async with _worker(), fake.harness() as harness:
        output = await _run(
            remote.RemoteAgent(tools=[_pair]), harness, "tool:_pair"
        )
    assert output == 'tool said [72, "F"]'
    tool_results = [r for m in harness.session.messages for r in m.tool_results]
    assert [r.result for r in tool_results] == [(72, "F")]


class _QuietFollowUp(remote.RemoteAgent):
    async def loop(
        self, context: ai.agents.Context
    ) -> AsyncGenerator[ai.events.AgentEvent]:
        async for event in super().loop(context):
            yield event
        harness = context.model
        assert isinstance(harness, external.ExternalHarness)
        history = [*harness.session.messages, ai.user_message("quiet")]
        async with ai.stream(harness, history) as s:
            async for _ in s:
                pass


async def test_a_quiet_last_turn_reaches_the_host(fake: Fake) -> None:
    async with _worker(), fake.harness() as harness:
        await _run(_QuietFollowUp(), harness, "hi")
    assert [m.text for m in harness.session.messages] == [
        "hi",
        "echo:hi",
        "quiet",
        "echo:quiet",
    ]
