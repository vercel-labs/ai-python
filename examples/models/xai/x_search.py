"""xAI built-in X search (xai.tools.x_search)."""

import asyncio
import json

import ai
from ai.providers import xai

model = ai.get_model("xai:grok-4.7")

messages = [
    ai.system_message("Be concise."),
    ai.user_message("What has @xai posted recently?"),
]

tools = [xai.tools.x_search(allowed_x_handles=["xai"])]


async def main() -> None:
    if not model.provider.is_configured():
        print(f"[SKIP] {model.provider.name} provider is not configured")
        return

    params = ai.InferenceRequestParams(
        reasoning=ai.ReasoningParams(effort="low"),
    ).with_provider_params(xai.XAIParams(store=False, max_turns=2))

    async with ai.stream(model, messages, tools=tools, params=params) as s:
        async for event in s:
            match event:
                case ai.events.TextDelta():
                    print(event.chunk, end="", flush=True)
                case ai.events.BuiltinToolEnd():
                    args = json.loads(event.tool_call.tool_args or "{}")
                    print(f"\n[{event.tool_call.tool_name}] input: {args}")
                case ai.events.BuiltinToolResult():
                    print(
                        f"\n[{event.result.tool_name}] result: "
                        f"{event.result.result}"
                    )
    print()


if __name__ == "__main__":
    asyncio.run(main())
