# External coding-agent CLIs (`ai.external`)

Experimental: may change or be removed. There is no guide page yet, so read
the examples below before writing code.

Read `https://ai-python.dev/docs/reference/external.md` for the full API
reference.

An external harness is a coding-agent CLI in the shape of a model:
`ai.external.ClaudeCode`, `ai.external.Codex`, `ai.external.Fx`, or
`ai.external.Pi`. Open it and pass it where a model goes:

```python
messages = [ai.user_message("Fix the tests")]

async with ai.external.Codex(cwd=".") as harness:
    async with ai.stream(harness, messages) as stream:
        async for event in stream:
            ...
```

## Rules

- Make model calls (`ai.stream`, `ai.generate`, `ai.Agent.run`) inside the
  `async with` block. The block holds one live CLI; a call outside it raises.
- One harness is one conversation with one session, `harness.session`. For two
  conversations, make two harnesses.
- As with a model, pass the whole history on each call. Build the next call
  from `harness.session.messages`.
- `ai.Agent(tools=[...]).run(harness, messages)` gives Python tools to the CLI
  through a local MCP bridge. The CLI's own tools arrive as
  `ai.events.BuiltinTool*` events.
- To continue later, save `harness.session.id` and pass it to a new harness as
  `resume=session_id`. `history=messages` starts a new session with a past
  (lossy).
- For direct control, use `await harness.session.send(message)`, iterate
  `harness.session.events()`, call `send` again to steer, and
  `await harness.session.interrupt()` to stop the turn.
- Settings are constructor fields: `cwd`, `model_name`, `instructions`,
  `tools`. Set the CLI path and environment with `provider=`, for example
  `ai.external.CodexProvider(executable=..., env=...)`.

## Examples

All under
`https://github.com/vercel-labs/ai-python/blob/main/examples/external/`:

| Task | Example |
|---|---|
| One prompt to a CLI | [basic.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/basic.py) |
| Watch a turn, then continue it | [streaming.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/streaming.py) |
| Give Python tools to the CLI | [agent_tools.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/agent_tools.py) |
| Use a CLI as a subagent tool | [as_tool.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/as_tool.py) |
| Save a session id and resume | [resume.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/resume.py) |
| Send, steer, read events, interrupt | [direct_control.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/direct_control.py) |
| Steer during a turn | [steering.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/steering.py) |
| Hand a conversation to another CLI | [handoff.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/handoff.py) |
| Run two harnesses as one stream | [combine.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/combine.py) |
| A harness turn inside a custom loop | [custom_loop.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/custom_loop.py) |
| Prompt, check, prompt again | [until_done.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/until_done.py) |
