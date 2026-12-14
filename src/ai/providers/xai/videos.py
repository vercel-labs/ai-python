"""xAI video generation, editing, and extension."""

from __future__ import annotations

import asyncio
import dataclasses
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, get_args

from ... import errors as ai_errors
from ... import types
from ...models.core.helpers import files as files_helper
from ...ops import items
from . import errors, images

if TYPE_CHECKING:
    from ...models.core import model as model_
    from ...ops import videos as videos_
    from . import client as client_

_VideoMode = Literal["edit-video", "extend-video", "reference-to-video"]
_VideoResolution = Literal["480p", "720p", "1080p"]

_VALID_MODES: dict[str, _VideoMode] = {v: v for v in get_args(_VideoMode)}
_VALID_RESOLUTIONS: dict[str, _VideoResolution] = {
    v: v for v in get_args(_VideoResolution)
}
_RESOLUTION_MAP: dict[str, str] = {
    "1920x1080": "1080p",
    "1280x720": "720p",
    "854x480": "480p",
    "640x480": "480p",
}
_KNOWN_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "video_url",
        "reference_image_urls",
        "reference_voice_ids",
        "keyframes",
        "resolution",
        "storage_options",
        "user",
        "poll_timeout",
    }
)
_MODE_SPECS: dict[_VideoMode | None, tuple[str, str, frozenset[str]]] = {
    None: ("/videos/generations", "video generation", frozenset()),
    "reference-to-video": (
        "/videos/generations",
        "reference-to-video",
        frozenset(),
    ),
    "edit-video": (
        "/videos/edits",
        "video editing",
        frozenset(
            {
                "duration",
                "aspect_ratio",
                "resolution",
                "generate_audio",
                "keyframes",
                "last_frame",
            }
        ),
    ),
    "extend-video": (
        "/videos/extensions",
        "video extension",
        frozenset(
            {
                "aspect_ratio",
                "resolution",
                "generate_audio",
                "keyframes",
                "last_frame",
                "user",
            }
        ),
    ),
}
_POLL_INTERVAL = 5.0
_DEFAULT_POLL_TIMEOUT = 600.0


@dataclasses.dataclass(frozen=True, kw_only=True)
class _VideoOptions:
    mode: _VideoMode | None = None
    video_url: str | None = None
    reference_image_urls: tuple[str, ...] = ()
    reference_voice_ids: tuple[str, ...] = ()
    keyframes: tuple[tuple[str, float], ...] = ()
    resolution: _VideoResolution | None = None
    storage_options: dict[str, Any] | None = None
    user: str | None = None
    poll_timeout: float = _DEFAULT_POLL_TIMEOUT
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


def _parse_str_list(
    raw: Any,
    *,
    name: str,
    opt_key: str,
    min_len: int = 0,
    max_len: int | None = None,
) -> tuple[str, ...]:
    prefix = f"provider_options[{opt_key!r}][{name!r}]"
    if isinstance(raw, str | bytes) or not isinstance(raw, Sequence):
        raise ValueError(f"{prefix} must be a sequence")
    parsed: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item:
            raise ValueError(f"{prefix} entries must be non-empty strings")
        parsed.append(item)
    if len(parsed) < min_len or (max_len is not None and len(parsed) > max_len):
        raise ValueError(f"{prefix} length out of bounds")
    return tuple(parsed)


def _parse_options(raw_opts: Any, *, opt_key: str = "xai") -> _VideoOptions:
    if raw_opts is None:
        return _VideoOptions()
    if not isinstance(raw_opts, Mapping):
        raise TypeError(f"provider_options[{opt_key!r}] must be a mapping")

    if "output" in raw_opts:
        raise ValueError(
            "The xAI video adapter returns the video as a file; "
            "for delivery to your own bucket, call the xAI API directly."
        )

    raw_mode = raw_opts.get("mode")
    mode: _VideoMode | None = None
    if raw_mode is not None:
        mode = _VALID_MODES.get(raw_mode) if isinstance(raw_mode, str) else None
        if mode is None:
            raise ValueError(f"Unsupported xAI video mode: {raw_mode!r}")

    video_url = raw_opts.get("video_url")
    if video_url is not None and (
        not isinstance(video_url, str) or not video_url
    ):
        raise ValueError(
            f"provider_options[{opt_key!r}]['video_url'] "
            "must be a non-empty string"
        )
    if mode in {"edit-video", "extend-video"} and video_url is None:
        raise ValueError(
            f"provider_options[{opt_key!r}]['video_url'] "
            f"is required for {mode!r} mode"
        )

    ref_image_urls: tuple[str, ...] = ()
    if raw_opts.get("reference_image_urls") is not None:
        ref_image_urls = _parse_str_list(
            raw_opts["reference_image_urls"],
            name="reference_image_urls",
            opt_key=opt_key,
            min_len=1,
            max_len=7,
        )

    ref_voice_ids: tuple[str, ...] = ()
    if raw_opts.get("reference_voice_ids") is not None:
        ref_voice_ids = _parse_str_list(
            raw_opts["reference_voice_ids"],
            name="reference_voice_ids",
            opt_key=opt_key,
            max_len=3,
        )

    keyframes: tuple[tuple[str, float], ...] = ()
    raw_keyframes = raw_opts.get("keyframes")
    if raw_keyframes is not None:
        if isinstance(raw_keyframes, str | bytes) or not isinstance(
            raw_keyframes, Sequence
        ):
            raise ValueError(
                f"provider_options[{opt_key!r}]['keyframes'] "
                "must be a sequence"
            )
        if len(raw_keyframes) > 4:
            raise ValueError(
                f"provider_options[{opt_key!r}]['keyframes'] "
                "accepts at most 4 keyframes"
            )
        parsed_kf: list[tuple[str, float]] = []
        for entry in raw_keyframes:
            if not isinstance(entry, Mapping):
                raise ValueError("Each keyframe must be a mapping")
            image_url = entry.get("image_url")
            ts = entry.get("timestamp_seconds")
            if not isinstance(image_url, str) or not image_url:
                raise ValueError("Each keyframe requires a non-empty image URL")
            if (
                isinstance(ts, bool)
                or not isinstance(ts, int | float)
                or ts <= 0
            ):
                raise ValueError(
                    "Each keyframe requires a positive timestamp in seconds"
                )
            parsed_kf.append((image_url, float(ts)))
        keyframes = tuple(parsed_kf)

    raw_resolution = raw_opts.get("resolution")
    resolution: _VideoResolution | None = None
    if raw_resolution is not None:
        resolution = (
            _VALID_RESOLUTIONS.get(raw_resolution)
            if isinstance(raw_resolution, str)
            else None
        )
        if resolution is None:
            raise ValueError(
                f"Unsupported xAI video resolution: {raw_resolution!r}"
            )

    storage_options = (
        images.parse_storage_options(
            raw_opts["storage_options"], opt_key=opt_key
        )
        if raw_opts.get("storage_options") is not None
        else None
    )

    user = raw_opts.get("user")
    if user is not None and not isinstance(user, str):
        raise ValueError(
            f"provider_options[{opt_key!r}]['user'] must be a string"
        )

    poll_timeout = _DEFAULT_POLL_TIMEOUT
    raw_timeout = raw_opts.get("poll_timeout")
    if raw_timeout is not None:
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, int | float)
            or raw_timeout <= 0
        ):
            raise ValueError(
                f"provider_options[{opt_key!r}]['poll_timeout'] "
                "must be positive"
            )
        poll_timeout = float(raw_timeout)

    extra = {
        k: v
        for k, v in raw_opts.items()
        if k not in _KNOWN_OPTION_KEYS and v is not None
    }
    return _VideoOptions(
        mode=mode,
        video_url=video_url,
        reference_image_urls=ref_image_urls,
        reference_voice_ids=ref_voice_ids,
        keyframes=keyframes,
        resolution=resolution,
        storage_options=storage_options,
        user=user,
        poll_timeout=poll_timeout,
        extra=extra,
    )


def _rebuild_api_error(
    exc: ai_errors.ProviderAPIError,
    *,
    provider: str,
    request_id: str,
) -> ai_errors.ProviderAPIError:
    msg = (
        exc.message
        if request_id in exc.message
        else f"{exc.message} (request_id={request_id})"
    )
    kwargs: dict[str, Any] = {
        "provider": provider,
        "request_id": request_id,
        "is_retryable": False,
        "retry_after": exc.retry_after,
        "http_context": exc.http_context,
        "body": exc.body,
        "code": exc.code,
        "param": exc.param,
        "error_type": exc.type,
    }
    if isinstance(exc, ai_errors.ProviderModelNotFoundError):
        return ai_errors.ProviderModelNotFoundError(
            msg, model_id=exc.model_id, **kwargs
        )
    return type(exc)(msg, **kwargs)


async def generate_video(
    client: client_.XAIClient,
    model: model_.Model,
    prompt: videos_.VideoPrompt,
    *,
    params: videos_.VideoParams,
    provider: str,
) -> items.Item[list[types.messages.FilePart]]:
    opt_key = provider if provider in params.provider_options else "xai"
    opts = _parse_options(params.provider_options.get(opt_key), opt_key=opt_key)

    warnings: list[items.Warning] = []
    frame_images = list(prompt.frame_images)
    references = list(prompt.references)

    if frame_images and references:
        warnings.append(
            items.Warning(
                message=(
                    "references were ignored because frame_images were "
                    "provided; frame_images and references cannot be combined."
                )
            )
        )
        references = []

    first_frame = next(
        (f.image for f in frame_images if f.frame_type == "first_frame"),
        None,
    )
    last_frame = next(
        (f.image for f in frame_images if f.frame_type == "last_frame"),
        None,
    )
    if prompt.image is not None and first_frame is not None:
        warnings.append(
            items.Warning(
                message=(
                    "image was ignored because a first_frame frame image was "
                    "provided; the first_frame image takes precedence as the "
                    "start image."
                )
            )
        )
    start_image = first_frame if first_frame is not None else prompt.image

    classified_refs = [images.media_kind_and_url(ref) for ref in references]
    has_image_ref = any(kind in {None, "image"} for kind, _ in classified_refs)
    has_audio_ref = any(kind == "audio" for kind, _ in classified_refs)

    if opts.mode is not None:
        effective_mode: _VideoMode | None = opts.mode
    elif opts.video_url is not None:
        effective_mode = "edit-video"
    elif has_image_ref or has_audio_ref or bool(opts.reference_image_urls):
        effective_mode = "reference-to-video"
    else:
        effective_mode = None

    endpoint, mode_label, unsupported = _MODE_SPECS[effective_mode]

    for feature, present, details in (
        (
            "fps",
            params.fps is not None,
            "xAI video models do not support custom FPS.",
        ),
        (
            "seed",
            params.seed is not None,
            "xAI video models do not support seed.",
        ),
        (
            "n",
            params.n > 1,
            "xAI video models do not support generating multiple "
            "videos per call. Only 1 video will be generated.",
        ),
        (
            "duration",
            params.duration is not None and "duration" in unsupported,
            f"xAI {mode_label} does not support custom duration.",
        ),
        (
            "aspect_ratio",
            params.aspect_ratio is not None and "aspect_ratio" in unsupported,
            f"xAI {mode_label} does not support custom aspect ratio.",
        ),
        (
            "resolution",
            (opts.resolution is not None or params.resolution is not None)
            and "resolution" in unsupported,
            f"xAI {mode_label} does not support custom resolution.",
        ),
        (
            "generate_audio",
            params.generate_audio is not None
            and "generate_audio" in unsupported,
            f"xAI {mode_label} does not support generate_audio.",
        ),
        (
            "keyframes",
            bool(opts.keyframes) and "keyframes" in unsupported,
            f"xAI {mode_label} does not support keyframes.",
        ),
    ):
        if present:
            warnings.append(
                items.Warning(
                    kind="unsupported", feature=feature, details=details
                )
            )

    body: dict[str, Any] = {"model": model.id}
    if prompt.text is not None:
        body["prompt"] = prompt.text

    if "duration" not in unsupported and params.duration is not None:
        body["duration"] = params.duration

    if "aspect_ratio" not in unsupported and params.aspect_ratio is not None:
        body["aspect_ratio"] = params.aspect_ratio

    if "resolution" not in unsupported:
        if opts.resolution is not None:
            body["resolution"] = opts.resolution
        elif params.resolution is not None:
            mapped = _RESOLUTION_MAP.get(params.resolution)
            if mapped is not None:
                body["resolution"] = mapped
            else:
                warnings.append(
                    items.Warning(
                        kind="unsupported",
                        feature="resolution",
                        details=(
                            f'Unrecognized resolution "{params.resolution}". '
                            f"Use provider_options[{opt_key!r}]['resolution'] "
                            'with "480p", "720p", or "1080p" instead.'
                        ),
                    )
                )

    if (
        "generate_audio" not in unsupported
        and params.generate_audio is not None
    ):
        body["generate_audio"] = params.generate_audio

    if opts.storage_options is not None:
        body["storage_options"] = opts.storage_options

    if "keyframes" not in unsupported and opts.keyframes:
        body["keyframes"] = [
            {"image": {"url": url}, "timestamp_s": ts}
            for url, ts in opts.keyframes
        ]

    if (
        effective_mode in {"edit-video", "extend-video"}
        and opts.video_url is not None
    ):
        body["video"] = {"url": opts.video_url}

    if start_image is not None:
        start_kind, start_url = images.media_kind_and_url(start_image)
        if start_kind == "video":
            feature = "frame_images" if first_frame is not None else "image"
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature=feature,
                    details=(
                        "xAI does not accept a video as a start/frame image. "
                        "The video was ignored. Use "
                        f"provider_options[{opt_key!r}]['mode'] = "
                        '"extend-video" to continue from a video instead.'
                    ),
                )
            )
        else:
            body["image"] = {"url": start_url}

    if last_frame is not None:
        last_kind, last_url = images.media_kind_and_url(last_frame)
        if "last_frame" in unsupported or last_kind == "video":
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="frame_images",
                    details=(
                        "xAI only accepts an image last_frame for video "
                        "generation. The last frame was ignored."
                    ),
                )
            )
        else:
            body["last_frame"] = {"url": last_url}

    if effective_mode == "reference-to-video":
        ref_images: list[dict[str, str]] = []
        ref_audios: list[dict[str, str]] = []
        if classified_refs:
            for kind, url in classified_refs:
                if kind == "audio":
                    ref_audios.append({"url": url})
                elif kind in {None, "image"}:
                    ref_images.append({"url": url})
                else:
                    warnings.append(
                        items.Warning(
                            kind="unsupported",
                            feature="references",
                            details=(
                                "xAI reference-to-video does not accept video "
                                "references. The video reference was ignored. "
                                f"Use provider_options[{opt_key!r}]['mode'] = "
                                '"extend-video" to continue from a video.'
                            ),
                        )
                    )
        elif opts.reference_image_urls:
            ref_images = [{"url": url} for url in opts.reference_image_urls]

        if ref_images:
            body["reference_images"] = ref_images
        elif not ref_audios:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="reference_images",
                    details=(
                        "xAI reference-to-video requires at least one image "
                        "reference. The video will be generated without "
                        "reference images."
                    ),
                )
            )

        voice_refs = [{"voice_id": vid} for vid in opts.reference_voice_ids]
        all_audio_refs = [*ref_audios, *voice_refs]
        if all_audio_refs:
            if len(all_audio_refs) > 3:
                warnings.append(
                    items.Warning(
                        kind="unsupported",
                        feature="references",
                        details=(
                            "xAI reference-to-video supports at most 3 audio "
                            "references. Only the first 3 were used."
                        ),
                    )
                )
            body["reference_audios"] = all_audio_refs[:3]
    else:
        if classified_refs:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="references",
                    details=(
                        "xAI only supports references for reference-to-video "
                        "generation. The references were ignored."
                        if has_image_ref or has_audio_ref
                        else "xAI reference-to-video requires at least one "
                        "image or audio reference. The references were ignored."
                    ),
                )
            )
        if opts.reference_voice_ids:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="reference_voice_ids",
                    details=(
                        "xAI only supports reference voices for "
                        "reference-to-video generation. The reference voices "
                        "were ignored."
                    ),
                )
            )

    if "user" not in unsupported and opts.user is not None:
        body["user"] = opts.user

    body.update(opts.extra)

    create_resp = await client.request(
        "POST", endpoint, json=body, model_id=model.id
    )
    try:
        create_data = create_resp.json()
    except ValueError as exc:
        raise ai_errors.ProviderResponseError(
            "Invalid JSON in xAI video create response",
            provider=provider,
            body=create_resp.text,
            is_retryable=False,
        ) from exc

    request_id = (
        create_data.get("request_id")
        if isinstance(create_data, Mapping)
        else None
    )
    if not isinstance(request_id, str) or not request_id:
        raise ai_errors.ProviderResponseError(
            "No request_id returned from xAI video API.",
            provider=provider,
            body=create_data,
            is_retryable=False,
        )

    poll_path = f"/videos/{urllib.parse.quote(request_id, safe='')}"
    loop = asyncio.get_running_loop()
    deadline = loop.time() + opts.poll_timeout
    last_poll_err: ai_errors.ProviderAPIError | None = None

    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise last_poll_err or ai_errors.ProviderTimeoutError(
                f"xAI video generation timed out after {opts.poll_timeout:g}s "
                f"(request_id={request_id})",
                provider=provider,
                request_id=request_id,
                is_retryable=False,
            )

        poll_err: ai_errors.ProviderAPIError | None = None
        status_data: Any = None
        try:
            async with asyncio.timeout(remaining):
                resp = await client.request("GET", poll_path)
        except TimeoutError as exc:
            raise ai_errors.ProviderTimeoutError(
                f"xAI video generation timed out after {opts.poll_timeout:g}s "
                f"(request_id={request_id})",
                provider=provider,
                request_id=request_id,
                is_retryable=False,
            ) from exc
        except ai_errors.ProviderAPIError as exc:
            rebuilt = _rebuild_api_error(
                exc, provider=provider, request_id=request_id
            )
            if not exc.is_retryable:
                raise rebuilt from exc
            poll_err = rebuilt
        else:
            # xAI answers HTTP 202 while running, sometimes with an empty body.
            if resp.status_code == 202:
                pending: dict[str, Any] = {"status": "pending"}
                if not resp.content or not resp.text.strip():
                    status_data = pending
                else:
                    try:
                        parsed = resp.json()
                    except ValueError:
                        parsed = None
                    status_data = (
                        parsed if isinstance(parsed, Mapping) else pending
                    )
            else:
                try:
                    status_data = resp.json()
                except ValueError as exc:
                    raise ai_errors.ProviderResponseError(
                        "Invalid JSON in xAI video status response "
                        f"(request_id={request_id})",
                        provider=provider,
                        request_id=request_id,
                        body=resp.text,
                        is_retryable=False,
                    ) from exc

        if poll_err is not None:
            last_poll_err = poll_err
            sleep_delay = max(_POLL_INTERVAL, poll_err.retry_after or 0.0)
        else:
            last_poll_err = None
            if not isinstance(status_data, Mapping):
                raise ai_errors.ProviderResponseError(
                    "Unexpected xAI video status response shape "
                    f"(request_id={request_id})",
                    provider=provider,
                    request_id=request_id,
                    body=status_data,
                    is_retryable=False,
                )

            status = status_data.get("status")
            if status == "expired":
                raise ai_errors.ProviderResponseError(
                    f"Video generation request expired. "
                    f"(request_id={request_id})",
                    provider=provider,
                    request_id=request_id,
                    body=dict(status_data),
                    code="expired",
                    is_retryable=False,
                )
            if status == "failed":
                if isinstance(status_data.get("error"), Mapping):
                    err = errors.map_stream_error(
                        status_data, provider=provider
                    )
                    raise _rebuild_api_error(
                        err, provider=provider, request_id=request_id
                    )
                raise ai_errors.ProviderResponseError(
                    f"Video generation failed. (request_id={request_id})",
                    provider=provider,
                    request_id=request_id,
                    body=dict(status_data),
                    is_retryable=False,
                )

            raw_video = status_data.get("video")
            video: Mapping[str, Any] = (
                raw_video if isinstance(raw_video, Mapping) else {}
            )
            if status == "done" or (status is None and bool(video.get("url"))):
                if video.get("respect_moderation") is False:
                    raise ai_errors.ProviderResponseError(
                        "Video generation was blocked due to a "
                        "content policy violation. "
                        f"(request_id={request_id})",
                        provider=provider,
                        request_id=request_id,
                        body=dict(status_data),
                        code="content_policy_violation",
                        is_retryable=False,
                    )

                raw_file_output = video.get("file_output")
                file_output = (
                    raw_file_output
                    if isinstance(raw_file_output, Mapping)
                    else None
                )
                video_url = video.get("url") or (
                    file_output.get("public_url") if file_output else None
                )
                if not isinstance(video_url, str) or not video_url:
                    raise ai_errors.ProviderResponseError(
                        "Video generation completed but no video URL was "
                        f"returned. (request_id={request_id})",
                        provider=provider,
                        request_id=request_id,
                        body=dict(status_data),
                        is_retryable=False,
                    )

                downloaded, content_type = await files_helper.download(
                    video_url
                )
                header_type = (
                    content_type
                    if content_type and content_type.startswith("video/")
                    else None
                )
                media_type = (
                    header_type
                    or types.media.detect_video_media_type(downloaded)
                    or "video/mp4"
                )
                file_parts = [
                    types.messages.FilePart(
                        data=downloaded, media_type=media_type
                    )
                ]

                xai_meta: dict[str, Any] = {
                    "request_id": request_id,
                    "video_url": video_url,
                }
                if video.get("duration") is not None:
                    xai_meta["duration"] = video["duration"]
                usage = status_data.get("usage")
                if (
                    isinstance(usage, Mapping)
                    and usage.get("cost_in_usd_ticks") is not None
                ):
                    xai_meta["cost_in_usd_ticks"] = usage["cost_in_usd_ticks"]
                if status_data.get("progress") is not None:
                    xai_meta["progress"] = status_data["progress"]
                if file_output is not None:
                    xai_meta["file_output"] = {
                        key: file_output[key]
                        for key in images.FILE_OUTPUT_KEYS
                        if file_output.get(key) is not None
                    }
                if video.get("storage_error") is not None:
                    xai_meta["storage_error"] = video["storage_error"]

                return items.Item(
                    value=file_parts,
                    warnings=warnings,
                    provider_metadata={"xai": xai_meta},
                )
            sleep_delay = _POLL_INTERVAL

        remaining = deadline - loop.time()
        if remaining > 0:
            await asyncio.sleep(min(sleep_delay, remaining))


__all__ = ["generate_video"]
