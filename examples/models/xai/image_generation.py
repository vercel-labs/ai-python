"""xAI image generation and editing via ai.ops.generate_image()."""

import asyncio
import base64
import pathlib

import ai

model = ai.get_model("xai:grok-imagine-image")


def _image_bytes(part: ai.messages.FilePart) -> bytes:
    if isinstance(part.data, bytes):
        return part.data
    return base64.b64decode(part.data)


async def main() -> None:
    if not model.provider.is_configured():
        print(f"[SKIP] {model.provider.name} provider is not configured")
        return

    gen = await ai.ops.generate_image(
        model,
        "A minimalist red fox sitting in snow, flat geometric illustration.",
        params=ai.ops.ImageParams(
            n=1,
            aspect_ratio="16:9",
            provider_options={"xai": {"resolution": "1k"}},
        ),
    )
    generated = gen.value[0]
    gen_bytes = _image_bytes(generated)
    pathlib.Path("xai_generated.jpg").write_bytes(gen_bytes)
    print(f"Generated: {generated.media_type}, {len(gen_bytes)} bytes")

    edited = await ai.ops.generate_image(
        model,
        ai.ops.ImagePrompt(
            text="Change the background sky to starry night.",
            images=[generated],
        ),
    )
    edited_part = edited.value[0]
    edit_bytes = _image_bytes(edited_part)
    pathlib.Path("xai_edited.jpg").write_bytes(edit_bytes)
    print(f"Edited: {edited_part.media_type}, {len(edit_bytes)} bytes")


if __name__ == "__main__":
    asyncio.run(main())
