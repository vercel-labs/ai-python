# External coding-agent CLIs

For experimental `ai.external` harnesses, read the canonical [external reference](https://ai-python.dev/docs/reference/external.md).
The reference covers permissions, settings, sessions, transcript conversion, Python tools, errors, events, and telemetry.

## Examples

| Task | Example |
| --- | --- |
| One prompt to a CLI | [basic.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/basic.py) |
| Watch a turn, then continue it | [streaming.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/streaming.py) |
| Give Python tools to the CLI | [agent_tools.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/agent_tools.py) |
| Use a CLI as a subagent tool | [as_tool.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/as_tool.py) |
| Save a session ID and resume | [resume.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/resume.py) |
| Send, steer, read events, interrupt | [direct_control.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/direct_control.py) |
| Steer during a turn | [steering.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/steering.py) |
| Hand a conversation to another CLI | [handoff.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/handoff.py) |
| Run two harnesses as one stream | [combine.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/combine.py) |
| A harness turn inside a custom loop | [custom_loop.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/custom_loop.py) |
| Prompt, check, prompt again | [until_done.py](https://github.com/vercel-labs/ai-python/blob/main/examples/external/until_done.py) |
