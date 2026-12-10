"""Explicit xAI provider with a custom httpx2 client, probe, and model list."""

import asyncio
import os

import httpx2 as httpx

import ai

messages = [ai.user_message("Say hello in five words or fewer.")]


async def main() -> None:
    http_client = httpx.AsyncClient(timeout=30.0)
    provider = ai.get_provider(
        "xai",
        base_url=os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1"),
        headers={"X-Application": "ai-python-example"},
        client=http_client,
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
        # Provider does not close a caller-owned httpx2.AsyncClient.
        await provider.aclose()
        await http_client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
