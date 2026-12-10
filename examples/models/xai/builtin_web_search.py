"""xAI built-in web search with URL citations."""

import asyncio
import json

import ai
from ai.providers import xai

model = ai.get_model("xai:grok-4.7")

messages = [
    ai.system_message(
        "Use one web search and answer in one sentence with a citation."
    ),
    ai.user_message(
        "What is the latest stable Python 3 release listed on python.org?"
    ),
]

tools = [xai.tools.web_search(allowed_domains=["python.org"])]


async def main() -> None:
    if not model.provider.is_configured():
        print(f"[SKIP] {model.provider.name} provider is not configured")
        return

    params = ai.InferenceRequestParams(
        reasoning=ai.ReasoningParams(effort="low"),
        output=ai.OutputParams(
            include=frozenset({"web_search_call.action.sources"})
        ),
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
                case ai.events.TextEnd():
                    xai_meta = (event.provider_metadata or {}).get("xai", {})
                    annotations = xai_meta.get("annotations", [])
                    if annotations:
                        print("\nCitations:")
                        for cite in annotations:
                            print(
                                f"  - [{cite.get('title', '')}] "
                                f"{cite.get('url', '')}"
                            )
    print()


if __name__ == "__main__":
    asyncio.run(main())
