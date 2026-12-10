"""xAI Files API — upload, inspect, pass by file_id, download, and delete."""

import asyncio

import ai
from ai.providers import xai


async def main() -> None:
    provider = xai.XAIProvider()
    if not provider.is_configured():
        print(f"[SKIP] {provider.name} provider is not configured")
        return

    model = ai.Model(id="grok-4.7", provider=provider)
    uploaded: ai.messages.FilePart | None = None
    try:
        uploaded = await provider.files.upload(
            b"Project codename: COBALT-7742\nStatus: active\n",
            filename="notes.txt",
            media_type="text/plain",
            expires_after=3600,
        )
        meta = await provider.files.get(uploaded)
        print(f"Uploaded {meta.id} ({meta.filename}, {meta.bytes} bytes)")

        raw = await provider.files.download(uploaded)
        print(f"Downloaded {len(raw)} bytes")

        async with ai.stream(
            model,
            [
                ai.user_message(
                    "Reply with only the project codename from this file.",
                    uploaded,
                )
            ],
        ) as s:
            async for event in s:
                if isinstance(event, ai.events.TextDelta):
                    print(event.chunk, end="", flush=True)
        print()
    finally:
        if uploaded is not None:
            deleted = await provider.files.delete(uploaded)
            print(f"Deleted: {deleted}")
        await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main())
