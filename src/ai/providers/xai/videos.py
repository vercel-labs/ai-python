"""xAI video generation, editing, and extension."""

from __future__ import annotations

import asyncio
import dataclasses
import mimetypes
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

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

_VALID_MODES: frozenset[str] = frozenset(
    {"edit-video", "extend-video", "reference-to-video"}
)
_VALID_RESOLUTIONS: frozenset[str] = frozenset({"480p", "720p", "1080p"})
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
        "output",
        "storage_options",
        "user",
        "poll_interval",
        "poll_timeout",
    }
)
_DEFAULT_POLL_INTERVAL = 5.0
_DEFAULT_POLL_TIMEOUT = 600.0


@dataclasses.dataclass(frozen=True, kw_only=True)
class _VideoOptions:
    mode: _VideoMode | None = None
    video_url: str | None = None
    reference_image_urls: tuple[str, ...] = ()
    reference_voice_ids: tuple[str, ...] = ()
    keyframes: tuple[tuple[str, float], ...] = ()
    resolution: _VideoResolution | None = None
    upload_url: str | None = None
    storage_options: dict[str, Any] | None = None
    user: str | None = None
    poll_interval: float = _DEFAULT_POLL_INTERVAL
    poll_timeout: float = _DEFAULT_POLL_TIMEOUT
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


def _is_positive_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and value > 0
    )


def _validate_upload_url(value: Any) -> str:
    if not isinstance(value, str) or not value or "#" in value:
        raise ValueError("Invalid upload URL")
    parsed = urllib.parse.urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or parsed.fragment != ""
    ):
        raise ValueError("Invalid upload URL")
    return value


def _parse_str_list(
    raw: Any,
    *,
    name: str,
    min_len: int = 0,
    max_len: int | None = None,
) -> tuple[str, ...]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Sequence):
        raise ValueError(
            f"provider_options['xai'][{name!r}] must be a sequence"
        )
    parsed: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"provider_options['xai'][{name!r}] entries must be "
                "non-empty strings"
            )
        parsed.append(item)
    if len(parsed) < min_len or (max_len is not None and len(parsed) > max_len):
        raise ValueError(
            f"provider_options['xai'][{name!r}] length out of bounds"
        )
    return tuple(parsed)


def _parse_keyframes(raw: Any) -> tuple[tuple[str, float], ...]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Sequence):
        raise ValueError(
            "provider_options['xai']['keyframes'] must be a sequence"
        )
    if len(raw) > 4:
        raise ValueError(
            "provider_options['xai']['keyframes'] accepts at most 4 keyframes"
        )
    parsed: list[tuple[str, float]] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            raise ValueError("Each keyframe must be a mapping")
        image_url = entry.get("image_url")
        ts = entry.get("timestamp_seconds")
        if not isinstance(image_url, str) or not image_url:
            raise ValueError("Each keyframe requires a non-empty image URL")
        if not _is_positive_number(ts):
            raise ValueError(
                "Each keyframe requires a positive timestamp in seconds"
            )
        parsed.append((image_url, float(ts)))
    return tuple(parsed)


def _parse_options(raw_opts: Any) -> _VideoOptions:
    if raw_opts is None:
        return _VideoOptions()
    if not isinstance(raw_opts, Mapping):
        raise ValueError("provider_options['xai'] must be a mapping")

    has_output = raw_opts.get("output") is not None
    validation_failed = False
    try:
        mode = raw_opts.get("mode")
        if mode is not None:
            if not isinstance(mode, str) or mode not in _VALID_MODES:
                raise ValueError(f"Unsupported xAI video mode: {mode!r}")

        video_url = raw_opts.get("video_url")
        if video_url is not None and (
            not isinstance(video_url, str) or not video_url
        ):
            raise ValueError(
                "provider_options['xai']['video_url'] "
                "must be a non-empty string"
            )
        if mode in {"edit-video", "extend-video"} and video_url is None:
            raise ValueError(
                "provider_options['xai']['video_url'] "
                f"is required for {mode!r} mode"
            )

        ref_image_urls: tuple[str, ...] = ()
        if raw_opts.get("reference_image_urls") is not None:
            ref_image_urls = _parse_str_list(
                raw_opts["reference_image_urls"],
                name="reference_image_urls",
                min_len=1,
                max_len=7,
            )

        ref_voice_ids: tuple[str, ...] = ()
        if raw_opts.get("reference_voice_ids") is not None:
            ref_voice_ids = _parse_str_list(
                raw_opts["reference_voice_ids"],
                name="reference_voice_ids",
                max_len=3,
            )

        keyframes: tuple[tuple[str, float], ...] = ()
        if raw_opts.get("keyframes") is not None:
            keyframes = _parse_keyframes(raw_opts["keyframes"])

        resolution = raw_opts.get("resolution")
        if resolution is not None:
            if (
                not isinstance(resolution, str)
                or resolution not in _VALID_RESOLUTIONS
            ):
                raise ValueError(
                    f"Unsupported xAI video resolution: {resolution!r}"
                )

        upload_url: str | None = None
        if has_output:
            output_opt = raw_opts["output"]
            if not isinstance(output_opt, Mapping):
                raise ValueError("Invalid output option")
            upload_url = _validate_upload_url(output_opt.get("upload_url"))

        storage_options = (
            images._parse_storage_options(raw_opts["storage_options"])
            if raw_opts.get("storage_options") is not None
            else None
        )

        user = raw_opts.get("user")
        if user is not None and not isinstance(user, str):
            raise ValueError("provider_options['xai']['user'] must be a string")

        poll_interval = _DEFAULT_POLL_INTERVAL
        if raw_opts.get("poll_interval") is not None:
            if not _is_positive_number(raw_opts["poll_interval"]):
                raise ValueError(
                    "provider_options['xai']['poll_interval'] must be positive"
                )
            poll_interval = float(raw_opts["poll_interval"])

        poll_timeout = _DEFAULT_POLL_TIMEOUT
        if raw_opts.get("poll_timeout") is not None:
            if not _is_positive_number(raw_opts["poll_timeout"]):
                raise ValueError(
                    "provider_options['xai']['poll_timeout'] must be positive"
                )
            poll_timeout = float(raw_opts["poll_timeout"])

        extra = {
            k: v
            for k, v in raw_opts.items()
            if k not in _KNOWN_OPTION_KEYS and v is not None
        }
        return _VideoOptions(
            mode=mode,  # type: ignore[arg-type]
            video_url=video_url,
            reference_image_urls=ref_image_urls,
            reference_voice_ids=ref_voice_ids,
            keyframes=keyframes,
            resolution=resolution,  # type: ignore[arg-type]
            upload_url=upload_url,
            storage_options=storage_options,
            user=user,
            poll_interval=poll_interval,
            poll_timeout=poll_timeout,
            extra=extra,
        )
    except ValueError:
        if not has_output:
            raise
        validation_failed = True

    if validation_failed:
        # Never leak a signed upload URL via diagnostics or __context__.
        raise ValueError(
            "Invalid xAI video provider options for upload delivery."
        )
    raise AssertionError("unreachable")


def _detect_any_media_type(data: bytes | str) -> str | None:
    return (
        types.media.detect_image_media_type(data)
        or types.media.detect_audio_media_type(data)
        or types.media.detect_video_media_type(data)
    )


def _media_kind_and_url(
    value: types.messages.FilePart | bytes | str,
) -> tuple[str | None, str]:
    """Return ``(top_level_media_type, url_or_data_uri)`` for a media input."""
    if isinstance(value, types.messages.FilePart):
        media_type = value.media_type or None
        if isinstance(value.data, str) and types.media.is_url(value.data):
            url = value.data
        else:
            resolved_mt = (
                media_type or _detect_any_media_type(value.data) or "image/png"
            )
            media_type = media_type or resolved_mt
            url = types.media.data_to_data_url(value.data, resolved_mt)
    elif isinstance(value, str):
        if types.media.is_downloadable_url(value):
            media_type, _ = mimetypes.guess_type(
                urllib.parse.urlsplit(value).path
            )
            url = value
        elif value.startswith("data:"):
            media_type, _ = types.media.split_data_url(value)
            url = value
        else:
            media_type = _detect_any_media_type(value) or "image/png"
            url = types.media.data_to_data_url(value, media_type)
    else:
        media_type = _detect_any_media_type(value) or "image/png"
        url = types.media.data_to_data_url(value, media_type)

    top_level = media_type.split("/", 1)[0].lower() if media_type else None
    return top_level, url


def _with_request_id(message: str, request_id: str) -> str:
    if request_id in message:
        return message
    return f"{message} (request_id={request_id})"


def _rebuild_api_error(
    exc: ai_errors.ProviderAPIError,
    *,
    provider: str,
    message: str | None = None,
    request_id: str | None = None,
    is_retryable: bool | None = None,
    sanitize: bool = False,
) -> ai_errors.ProviderAPIError:
    """Rebuild an API error with request_id, retryability, or redaction."""
    msg = message if message is not None else exc.message
    if request_id is not None:
        msg = _with_request_id(msg, request_id)
    kwargs: dict[str, Any] = {
        "provider": provider,
        "request_id": request_id if request_id is not None else exc.request_id,
        "is_retryable": (
            exc.is_retryable if is_retryable is None else is_retryable
        ),
        "retry_after": exc.retry_after,
    }
    if not sanitize:
        kwargs.update(
            http_context=exc.http_context,
            body=exc.body,
            code=exc.code,
            param=exc.param,
            error_type=exc.type,
        )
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
    """Generate, edit, or extend videos via the xAI video endpoints."""
    raw_opts = (
        params.provider_options.get(provider)
        if provider in params.provider_options
        else params.provider_options.get("xai")
    )
    opts = _parse_options(raw_opts)
    has_upload_url = opts.upload_url is not None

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

    classified_refs = [_media_kind_and_url(ref) for ref in references]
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

    is_edit = effective_mode == "edit-video"
    is_extension = effective_mode == "extend-video"
    is_r2v = effective_mode == "reference-to-video"

    if params.fps is not None:
        warnings.append(
            items.Warning(
                kind="unsupported",
                feature="fps",
                details="xAI video models do not support custom FPS.",
            )
        )
    if params.seed is not None:
        warnings.append(
            items.Warning(
                kind="unsupported",
                feature="seed",
                details="xAI video models do not support seed.",
            )
        )
    if params.n > 1:
        warnings.append(
            items.Warning(
                kind="unsupported",
                feature="n",
                details=(
                    "xAI video models do not support generating multiple "
                    "videos per call. Only 1 video will be generated."
                ),
            )
        )

    if is_edit:
        if params.duration is not None:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="duration",
                    details=(
                        "xAI video editing does not support custom duration."
                    ),
                )
            )
        if params.aspect_ratio is not None:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="aspect_ratio",
                    details=(
                        "xAI video editing does not support custom "
                        "aspect ratio."
                    ),
                )
            )
        if opts.resolution is not None or params.resolution is not None:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="resolution",
                    details=(
                        "xAI video editing does not support custom resolution."
                    ),
                )
            )
    elif is_extension:
        if params.aspect_ratio is not None:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="aspect_ratio",
                    details=(
                        "xAI video extension does not support custom "
                        "aspect ratio."
                    ),
                )
            )
        if opts.resolution is not None or params.resolution is not None:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="resolution",
                    details=(
                        "xAI video extension does not support custom "
                        "resolution."
                    ),
                )
            )

    body: dict[str, Any] = {"model": model.id}
    if prompt.text is not None:
        body["prompt"] = prompt.text
    if opts.upload_url is not None:
        body["output"] = {"upload_url": opts.upload_url}

    if not is_edit and params.duration is not None:
        body["duration"] = params.duration

    if not is_edit and not is_extension:
        if params.aspect_ratio is not None:
            body["aspect_ratio"] = params.aspect_ratio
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
                            'Use provider_options["xai"]["resolution"] with '
                            '"480p", "720p", or "1080p" instead.'
                        ),
                    )
                )

    if params.generate_audio is not None:
        if not is_edit and not is_extension:
            body["generate_audio"] = params.generate_audio
        else:
            mode_label = "video editing" if is_edit else "video extension"
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="generate_audio",
                    details=(
                        f"xAI {mode_label} does not support generate_audio."
                    ),
                )
            )

    if opts.storage_options is not None:
        body["storage_options"] = opts.storage_options

    if opts.keyframes:
        if model.id != "grok-imagine-video-1.5" or is_edit or is_extension:
            mode_label = "video editing" if is_edit else "video extension"
            details = (
                'xAI only supports keyframes with "grok-imagine-video-1.5".'
                if model.id != "grok-imagine-video-1.5"
                else f"xAI {mode_label} does not support keyframes."
            )
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="keyframes",
                    details=details,
                )
            )
        else:
            body["keyframes"] = [
                {"image": {"url": url}, "timestamp_s": ts}
                for url, ts in opts.keyframes
            ]

    if (is_edit or is_extension) and opts.video_url is not None:
        body["video"] = {"url": opts.video_url}

    if start_image is not None:
        start_kind, start_url = _media_kind_and_url(start_image)
        if start_kind == "video":
            feature = "frame_images" if first_frame is not None else "image"
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature=feature,
                    details=(
                        "xAI does not accept a video as a start/frame image. "
                        "The video was ignored. Use "
                        "provider_options['xai']['mode'] = \"extend-video\" "
                        "to continue from a video instead."
                    ),
                )
            )
        else:
            body["image"] = {"url": start_url}

    if last_frame is not None:
        last_kind, last_url = _media_kind_and_url(last_frame)
        if (
            model.id != "grok-imagine-video-1.5"
            or is_edit
            or is_extension
            or last_kind == "video"
        ):
            details = (
                'xAI only supports last_frame with "grok-imagine-video-1.5". '
                "The last frame was ignored."
                if model.id != "grok-imagine-video-1.5"
                else "xAI only accepts an image last_frame for video "
                "generation. The last frame was ignored."
            )
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="frame_images",
                    details=details,
                )
            )
        else:
            body["last_frame"] = {"url": last_url}

    if is_r2v:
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
                                'Use provider_options["xai"]["mode"] = '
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

        if body.get("resolution") == "1080p":
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="resolution",
                    details=(
                        "xAI reference-to-video is limited to 720p. "
                        "The request was downgraded from 1080p to 720p."
                    ),
                )
            )
            body["resolution"] = "720p"

    if body.get("resolution") == "1080p" and model.id == "grok-imagine-video":
        warnings.append(
            items.Warning(
                kind="unsupported",
                feature="resolution",
                details=(
                    'xAI model "grok-imagine-video" does not support 1080p. '
                    'Use "grok-imagine-video-1.5" for 1080p, or a lower '
                    "resolution. The request was sent with 1080p."
                ),
            )
        )

    if classified_refs and not is_r2v:
        warnings.append(
            items.Warning(
                kind="unsupported",
                feature="references",
                details=(
                    "xAI only supports references for reference-to-video "
                    "generation. The references were ignored."
                    if has_image_ref or has_audio_ref
                    else "xAI reference-to-video requires at least one image "
                    "or audio reference. The references were ignored."
                ),
            )
        )

    if opts.reference_voice_ids and not is_r2v:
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

    if not is_extension and opts.user is not None:
        body["user"] = opts.user

    body.update(opts.extra)

    if is_edit:
        endpoint = "/videos/edits"
    elif is_extension:
        endpoint = "/videos/extensions"
    else:
        endpoint = "/videos/generations"

    def _timeout_error(req_id: str | None) -> ai_errors.ProviderTimeoutError:
        return ai_errors.ProviderTimeoutError(
            f"xAI video generation timed out after {opts.poll_timeout:g}s "
            f"(request_id={req_id})",
            provider=provider,
            request_id=req_id,
            is_retryable=False,
        )

    async def _request_json(
        method: str,
        path: str,
        *,
        json_body: Any = None,
        model_id: str | None = None,
        timeout: float | None = None,
        accept_202: bool = False,
        req_id: str | None = None,
    ) -> tuple[Any, ai_errors.ProviderAPIError | None]:
        """Run a video request and parse JSON without leaking context."""
        err: ai_errors.ProviderAPIError | None = None
        retryable_err: ai_errors.ProviderAPIError | None = None
        try:
            coro = client.request(
                method,
                path,
                json=json_body,
                model_id=model_id,
            )
            if timeout is not None:
                async with asyncio.timeout(timeout):
                    resp = await coro
            else:
                resp = await coro
        except TimeoutError:
            err = _timeout_error(req_id)
        except ai_errors.ProviderAPIError as exc:
            if req_id is None:
                if not has_upload_url:
                    raise
                err = _rebuild_api_error(
                    exc,
                    provider=provider,
                    message="xAI video upload request failed.",
                    sanitize=True,
                )
            else:
                rebuilt = _rebuild_api_error(
                    exc,
                    provider=provider,
                    message=(
                        "xAI video upload status request failed."
                        if has_upload_url
                        else None
                    ),
                    request_id=req_id,
                    is_retryable=False,
                    sanitize=has_upload_url,
                )
                if exc.is_retryable:
                    retryable_err = rebuilt
                else:
                    err = rebuilt
        if err is not None:
            raise err
        if retryable_err is not None:
            return None, retryable_err

        # xAI answers HTTP 202 while running, sometimes with an empty body.
        if accept_202 and resp.status_code == 202:
            if not resp.content or not resp.text.strip():
                return {"status": "pending"}, None
            try:
                parsed = resp.json()
            except ValueError:
                return {"status": "pending"}, None
            return (
                parsed if isinstance(parsed, Mapping) else {"status": "pending"}
            ), None

        parse_err: ai_errors.ProviderResponseError | None = None
        try:
            return resp.json(), None
        except ValueError as exc:
            label = "create" if req_id is None else "status"
            msg = f"Invalid JSON in xAI video {label} response"
            if req_id is not None:
                msg = _with_request_id(msg, req_id)
            if has_upload_url:
                parse_err = ai_errors.ProviderResponseError(
                    msg,
                    provider=provider,
                    request_id=req_id,
                    is_retryable=False,
                )
            else:
                raise ai_errors.ProviderResponseError(
                    msg,
                    provider=provider,
                    request_id=req_id,
                    body=resp.text,
                    is_retryable=False,
                ) from exc
        raise parse_err

    create_data, _ = await _request_json(
        "POST", endpoint, json_body=body, model_id=model.id
    )

    request_id = (
        create_data.get("request_id")
        if isinstance(create_data, Mapping)
        else None
    )
    if not isinstance(request_id, str) or not request_id:
        raise ai_errors.ProviderResponseError(
            "No request_id returned from xAI video API.",
            provider=provider,
            body=None if has_upload_url else create_data,
            is_retryable=False,
        )

    def _poll_response_error(
        msg: str, body: Any, *, code: str | None = None
    ) -> ai_errors.ProviderResponseError:
        return ai_errors.ProviderResponseError(
            _with_request_id(msg, request_id),
            provider=provider,
            request_id=request_id,
            body=None if has_upload_url else body,
            code=code,
            is_retryable=False,
        )

    poll_path = f"/videos/{urllib.parse.quote(request_id, safe='')}"
    loop = asyncio.get_running_loop()
    deadline = loop.time() + opts.poll_timeout
    last_poll_err: ai_errors.ProviderAPIError | None = None

    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise last_poll_err or _timeout_error(request_id)

        status_data, poll_err = await _request_json(
            "GET",
            poll_path,
            timeout=remaining,
            accept_202=True,
            req_id=request_id,
        )
        if poll_err is not None:
            last_poll_err = poll_err
            sleep_delay = max(opts.poll_interval, poll_err.retry_after or 0.0)
        else:
            last_poll_err = None
            if not isinstance(status_data, Mapping):
                raise _poll_response_error(
                    "Unexpected xAI video status response shape", status_data
                )

            status = status_data.get("status")
            if status == "expired":
                raise _poll_response_error(
                    "Video generation request expired.",
                    dict(status_data),
                    code="expired",
                )
            if status == "failed":
                if not has_upload_url and isinstance(
                    status_data.get("error"), Mapping
                ):
                    err = errors.map_stream_error(
                        status_data, provider=provider
                    )
                    raise _rebuild_api_error(
                        err,
                        provider=provider,
                        request_id=request_id,
                        is_retryable=False,
                    )
                raise _poll_response_error(
                    "Video generation failed.", dict(status_data)
                )

            raw_video = status_data.get("video")
            video: Mapping[str, Any] = (
                raw_video if isinstance(raw_video, Mapping) else {}
            )
            if status == "done" or (status is None and bool(video.get("url"))):
                if video.get("respect_moderation") is False:
                    raise _poll_response_error(
                        "Video generation was blocked due to a "
                        "content policy violation.",
                        dict(status_data),
                        code="content_policy_violation",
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
                    video_url = None

                if not has_upload_url and video_url is None:
                    raise _poll_response_error(
                        "Video generation completed but no video URL was "
                        "returned.",
                        dict(status_data),
                    )

                if has_upload_url:
                    file_parts: list[types.messages.FilePart] = []
                else:
                    assert video_url is not None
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

                xai_meta: dict[str, Any] = {"request_id": request_id}
                if has_upload_url:
                    xai_meta["uploaded"] = True
                elif video_url is not None:
                    xai_meta["video_url"] = video_url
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
                        for key in images._FILE_OUTPUT_KEYS
                        if file_output.get(key) is not None
                    }
                if (
                    not has_upload_url
                    and video.get("storage_error") is not None
                ):
                    xai_meta["storage_error"] = video["storage_error"]

                return items.Item(
                    value=file_parts,
                    warnings=warnings,
                    provider_metadata={"xai": xai_meta},
                )
            sleep_delay = opts.poll_interval

        remaining = deadline - loop.time()
        if remaining <= 0:
            raise last_poll_err or _timeout_error(request_id)
        await asyncio.sleep(min(sleep_delay, remaining))


__all__ = ["generate_video"]
