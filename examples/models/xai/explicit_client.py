"""Explicit xAI provider with base_url, headers, probe, and model list."""

import asyncio
import os

import ai

messages = [ai.user_message("Say hello in five words or fewer.")]


async def main() -> None:
    provider = ai.get_provider(
        "xai",
        base_url=os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1"),
        headers={"X-Application": "ai-python-example"},
    )
    model = ai.Model(
        id=os.environ.get("XAI_MODEL", "grok-4.7"),
        provider=provider,
    )

    try:
        if not provider.is_configured():
            print(f"[SKIP] {provider.name} provider is not configured")
            return

        await ai.probe(model)
        models = await provider.list_models()
        print(f"Available models ({len(models)}): {', '.join(models[:5])}")

        async with ai.stream(model, messages) as s:
            async for event in s:
                if isinstance(event, ai.events.TextDelta):
                    print(event.chunk, end="", flush=True)
        print()
    finally:
        # Explicit providers need explicit cleanup.
        await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main())
