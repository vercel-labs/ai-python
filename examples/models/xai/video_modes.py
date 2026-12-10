"""xAI video generation, editing, extension, and reference-to-video modes.

Default run generates one 1-second 480p clip using the cheapest model
(grok-imagine-video-1.5-lite). Pass --mode to try other xAI video modes:

    uv run examples/models/xai/video_modes.py
    uv run examples/models/xai/video_modes.py --mode image-to-video \
        --input image.jpg
    uv run examples/models/xai/video_modes.py --mode reference-to-video \
        --input image.jpg
    uv run examples/models/xai/video_modes.py --mode edit-video \
        --video-url https://...
    uv run examples/models/xai/video_modes.py --mode extend-video \
        --video-url https://...
"""

import argparse
import asyncio
import base64
import pathlib
from typing import Any

import ai


def _build_request(
    args: argparse.Namespace,
) -> tuple[ai.Model, str | ai.ops.VideoPrompt, ai.ops.VideoParams]:
    xai_opts: dict[str, Any] = {
        "poll_interval": 3,
        "poll_timeout": 180,
    }

    if args.mode == "text-to-video":
        model = ai.get_model("xai:grok-imagine-video-1.5-lite")
        xai_opts["resolution"] = "480p"
        return (
            model,
            "A red fox walking slowly across snow.",
            ai.ops.VideoParams(
                duration=1,
                aspect_ratio="16:9",
                provider_options={"xai": xai_opts},
            ),
        )

    if args.mode == "image-to-video":
        if not args.input:
            raise SystemExit("--input is required for image-to-video")
        model = ai.get_model("xai:grok-imagine-video-1.5-lite")
        xai_opts["resolution"] = "480p"
        prompt = ai.ops.VideoPrompt(
            text="Gentle camera pan across the scene.",
            image=pathlib.Path(args.input).read_bytes(),
        )
        return (
            model,
            prompt,
            ai.ops.VideoParams(
                duration=1,
                aspect_ratio="16:9",
                provider_options={"xai": xai_opts},
            ),
        )

    if args.mode == "reference-to-video":
        if not args.input:
            raise SystemExit("--input is required for reference-to-video")
        model = ai.get_model("xai:grok-imagine-video-1.5")
        xai_opts["mode"] = "reference-to-video"
        xai_opts["resolution"] = "480p"
        prompt = ai.ops.VideoPrompt(
            text="The same subject turns toward the camera.",
            references=[pathlib.Path(args.input).read_bytes()],
        )
        return (
            model,
            prompt,
            ai.ops.VideoParams(
                duration=1,
                aspect_ratio="16:9",
                provider_options={"xai": xai_opts},
            ),
        )

    if args.mode in {"edit-video", "extend-video"}:
        if not args.video_url:
            raise SystemExit(f"--video-url is required for {args.mode}")
        model = ai.get_model("xai:grok-imagine-video")
        xai_opts["mode"] = args.mode
        xai_opts["video_url"] = args.video_url
        duration = 1 if args.mode == "extend-video" else None
        prompt_text = (
            "Continue the motion smoothly."
            if args.mode == "extend-video"
            else "Change the lighting to golden hour."
        )
        return (
            model,
            prompt_text,
            ai.ops.VideoParams(
                duration=duration,
                provider_options={"xai": xai_opts},
            ),
        )

    raise SystemExit(f"Unsupported mode: {args.mode}")


async def main() -> None:
    parser = argparse.ArgumentParser(description="xAI video modes example.")
    parser.add_argument(
        "--mode",
        default="text-to-video",
        choices=(
            "text-to-video",
            "image-to-video",
            "reference-to-video",
            "edit-video",
            "extend-video",
        ),
    )
    parser.add_argument("--input", help="Local image file path.")
    parser.add_argument(
        "--video-url", help="Source video https:// or data: URL."
    )
    args = parser.parse_args()

    model, prompt, params = _build_request(args)
    if not model.provider.is_configured():
        print(f"[SKIP] {model.provider.name} provider is not configured")
        return

    print(f"Starting xAI {args.mode} with {model.id}...")
    result = await ai.ops.generate_video(model, prompt, params=params)
    video = result.value[0]
    data = (
        video.data
        if isinstance(video.data, bytes)
        else base64.b64decode(video.data)
    )
    out = pathlib.Path(f"xai_{args.mode.replace('-', '_')}.mp4")
    out.write_bytes(data)
    meta = (result.provider_metadata or {}).get("xai", {})
    print(
        f"Saved {out} ({video.media_type}, {len(data)} bytes, "
        f"request_id={meta.get('request_id')})"
    )


if __name__ == "__main__":
    asyncio.run(main())
