"""xAI request parameters — ReasoningParams and XAIParams."""

import asyncio

import ai
from ai.providers import xai

model = ai.get_model("xai:grok-4.7")

messages = [
    ai.system_message("Be concise."),
    ai.user_message("Explain why waterfalls look white in two sentences."),
]


async def main() -> None:
    if not model.provider.is_configured():
        print(f"[SKIP] {model.provider.name} provider is not configured")
        return

    params = ai.InferenceRequestParams(
        reasoning=ai.ReasoningParams(effort="low"),
        output=ai.OutputParams(max_tokens=200),
    ).with_provider_params(
        xai.XAIParams(
            store=False,
            max_turns=2,
        )
    )
    async with ai.stream(model, messages, params=params) as stream:
        async for event in stream:
            if isinstance(event, ai.events.TextDelta):
                print(event.chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
