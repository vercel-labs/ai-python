"""xAI text-to-video generation via ai.ops.generate_video()."""

import asyncio
import base64
import pathlib

import ai

model = ai.get_model("xai:grok-imagine-video-1.5-lite")


async def main() -> None:
    if not model.provider.is_configured():
        print(f"[SKIP] {model.provider.name} provider is not configured")
        return

    print(f"Generating video with {model.id}...")
    result = await ai.ops.generate_video(
        model,
        "A red fox walking slowly across snow.",
        params=ai.ops.VideoParams(
            duration=1,
            aspect_ratio="16:9",
            provider_options={
                "xai": {
                    "resolution": "480p",
                    "poll_timeout": 180,
                }
            },
        ),
    )

    video = result.value[0]
    data = (
        video.data
        if isinstance(video.data, bytes)
        else base64.b64decode(video.data)
    )
    out = pathlib.Path("xai_generated.mp4")
    out.write_bytes(data)
    meta = (result.provider_metadata or {}).get("xai", {})
    print(
        f"Saved {out} ({video.media_type}, {len(data)} bytes, "
        f"request_id={meta.get('request_id')})"
    )


if __name__ == "__main__":
    asyncio.run(main())
