"""xAI image generation and editing."""

from __future__ import annotations

import mimetypes
import urllib.parse
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ... import errors as ai_errors
from ... import types, util
from ...models.core.helpers import files as files_helper
from ...ops import items

if TYPE_CHECKING:
    from ...models.core import model as model_
    from ...ops import images as images_
    from . import client as client_

_HANDLED_OPTIONS = frozenset(
    {"response_format", "aspect_ratio", "storage_options"}
)
FILE_OUTPUT_KEYS = (
    "file_id",
    "filename",
    "expires_at",
    "public_url",
    "public_url_error",
    "public_url_expires_at",
)


def media_kind_and_url(
    value: types.messages.FilePart | bytes | str,
) -> tuple[str | None, str]:
    media_type: str | None = None
    data: bytes | str
    if isinstance(value, types.messages.FilePart):
        media_type = value.media_type or None
        data = value.data
    else:
        data = value

    if isinstance(data, str) and types.media.is_downloadable_url(data):
        if media_type is None:
            media_type, _ = mimetypes.guess_type(
                urllib.parse.urlsplit(data).path
            )
        url = data
    elif isinstance(data, str) and data.startswith("data:"):
        if media_type is None:
            media_type, _ = types.media.split_data_url(data)
        url = data
    else:
        media_type = (
            media_type
            or types.media.detect_image_media_type(data)
            or types.media.detect_audio_media_type(data)
            or types.media.detect_video_media_type(data)
            or "image/png"
        )
        url = types.media.data_to_data_url(data, media_type)

    top_level = media_type.split("/", 1)[0].lower() if media_type else None
    return top_level, url


def parse_storage_options(raw: Any, *, opt_key: str = "xai") -> dict[str, Any]:
    prefix = f"provider_options[{opt_key!r}]['storage_options']"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix} must be a mapping")
    filename = raw.get("filename")
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"{prefix}['filename'] must be a non-empty string")
    result: dict[str, Any] = {"filename": filename}
    expires_after = raw.get("expires_after")
    if expires_after is not None:
        if (
            isinstance(expires_after, bool)
            or not isinstance(expires_after, int)
            or not 1 <= expires_after <= 2_592_000
        ):
            raise ValueError(
                f"{prefix}['expires_after'] must be an integer between 1 and "
                "2592000"
            )
        result["expires_after"] = expires_after
    public_url = raw.get("public_url")
    if isinstance(public_url, bool):
        result["public_url"] = public_url
    elif isinstance(public_url, Mapping):
        pub: dict[str, Any] = {}
        pub_expires = public_url.get("expires_after")
        if pub_expires is not None:
            if (
                isinstance(pub_expires, bool)
                or not isinstance(pub_expires, int)
                or not 3_600 <= pub_expires <= 2_592_000
            ):
                raise ValueError(
                    f"{prefix}['public_url']['expires_after'] must be an "
                    "integer between 3600 and 2592000"
                )
            pub["expires_after"] = pub_expires
        result["public_url"] = pub
    elif public_url is not None:
        raise ValueError(f"{prefix}['public_url'] must be a bool or mapping")
    return result


async def _item_to_file_part(
    entry: Mapping[str, Any],
    *,
    provider: str,
) -> types.messages.FilePart:
    mime_type = entry.get("mime_type")
    if not isinstance(mime_type, str) or not mime_type:
        mime_type = None

    b64_json = entry.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        media_type = (
            mime_type
            or types.media.detect_image_media_type(b64_json)
            or "image/png"
        )
        return types.messages.FilePart(data=b64_json, media_type=media_type)

    url = entry.get("url")
    if isinstance(url, str) and url:
        downloaded, content_type = await files_helper.download(url)
        header_type = (
            content_type
            if content_type and content_type.startswith("image/")
            else None
        )
        media_type = (
            mime_type
            or types.media.detect_image_media_type(downloaded)
            or header_type
            or "image/png"
        )
        return types.messages.FilePart(data=downloaded, media_type=media_type)

    raise ai_errors.ProviderResponseError(
        "xAI image response item is missing both b64_json and url",
        provider=provider,
        body=dict(entry),
        is_retryable=False,
    )


async def generate_image(
    client: client_.XAIClient,
    model: model_.Model,
    prompt: images_.ImagePrompt,
    *,
    params: images_.ImageParams,
    provider: str,
) -> items.Item[list[types.messages.FilePart]]:
    warnings: list[items.Warning] = []
    if params.size is not None:
        warnings.append(
            items.Warning(
                kind="unsupported",
                feature="size",
                details=(
                    "This model does not support the `size` option. "
                    "Use `aspect_ratio` instead."
                ),
            )
        )
    if params.seed is not None:
        warnings.append(items.Warning(kind="unsupported", feature="seed"))
    if prompt.mask is not None:
        warnings.append(items.Warning(kind="unsupported", feature="mask"))

    opt_key = provider if provider in params.provider_options else "xai"
    raw_opts = params.provider_options.get(opt_key)
    if raw_opts is None:
        xai_opts: Mapping[str, Any] = {}
    elif isinstance(raw_opts, Mapping):
        xai_opts = raw_opts
    else:
        raise TypeError(f"provider_options[{opt_key!r}] must be a mapping")

    response_format = xai_opts.get("response_format")
    body: dict[str, Any] = {
        "model": model.id,
        "n": params.n,
        "response_format": (
            response_format if response_format is not None else "b64_json"
        ),
    }
    if prompt.text is not None:
        body["prompt"] = prompt.text

    aspect_ratio = (
        params.aspect_ratio
        if params.aspect_ratio is not None
        else xai_opts.get("aspect_ratio")
    )
    if aspect_ratio is not None:
        body["aspect_ratio"] = aspect_ratio

    for key, value in xai_opts.items():
        if key not in _HANDLED_OPTIONS and value is not None:
            body[key] = value

    if xai_opts.get("storage_options") is not None:
        body["storage_options"] = parse_storage_options(
            xai_opts["storage_options"], opt_key=opt_key
        )

    image_urls = [media_kind_and_url(image)[1] for image in prompt.images]
    if len(image_urls) == 1:
        endpoint = "/images/edits"
        body["image"] = {"url": image_urls[0], "type": "image_url"}
    elif len(image_urls) > 1:
        endpoint = "/images/edits"
        body["images"] = [
            {"url": url, "type": "image_url"} for url in image_urls
        ]
    else:
        endpoint = "/images/generations"

    response = await client.request(
        "POST",
        endpoint,
        json=body,
        model_id=model.id,
    )
    try:
        payload = response.json()
    except ValueError as exc:
        raise ai_errors.ProviderResponseError(
            "Invalid JSON in xAI image response",
            provider=provider,
            body=response.text,
            is_retryable=False,
        ) from exc

    if not isinstance(payload, Mapping) or not isinstance(
        payload.get("data"), list
    ):
        raise ai_errors.ProviderResponseError(
            "Unexpected xAI image response shape",
            provider=provider,
            body=payload,
            is_retryable=False,
        )

    entries: list[Mapping[str, Any]] = []
    for raw_entry in payload["data"]:
        if not isinstance(raw_entry, Mapping):
            raise ai_errors.ProviderResponseError(
                "Unexpected xAI image response entry",
                provider=provider,
                body=payload,
                is_retryable=False,
            )
        entries.append(raw_entry)

    if any(entry.get("respect_moderation") is False for entry in entries):
        raise ai_errors.ProviderResponseError(
            "Image generation was blocked due to a content policy violation.",
            provider=provider,
            body=dict(payload),
            code="content_policy_violation",
            is_retryable=False,
        )

    try:
        async with util.TaskGroup() as tg:
            tasks = [
                tg.create_task(_item_to_file_part(entry, provider=provider))
                for entry in entries
            ]
    except ExceptionGroup as eg:
        if len(eg.exceptions) == 1:
            raise eg.exceptions[0] from None
        raise
    file_parts = [task.result() for task in tasks]

    image_meta: list[dict[str, Any]] = []
    for entry in entries:
        meta: dict[str, Any] = {}
        revised = entry.get("revised_prompt")
        if isinstance(revised, str) and revised:
            meta["revised_prompt"] = revised
        if entry.get("url") is not None:
            meta["url"] = entry["url"]
        raw_file_output = entry.get("file_output")
        if isinstance(raw_file_output, Mapping):
            meta["file_output"] = {
                key: raw_file_output[key]
                for key in FILE_OUTPUT_KEYS
                if raw_file_output.get(key) is not None
            }
        if entry.get("storage_error") is not None:
            meta["storage_error"] = entry["storage_error"]
        image_meta.append(meta)

    raw_usage = payload.get("usage")
    usage = (
        types.usage.Usage(raw=dict(raw_usage))
        if isinstance(raw_usage, Mapping) and raw_usage
        else None
    )

    return items.Item(
        value=file_parts,
        usage=usage,
        warnings=warnings,
        provider_metadata={"xai": {"images": image_meta}},
    )


__all__ = [
    "FILE_OUTPUT_KEYS",
    "generate_image",
    "media_kind_and_url",
    "parse_storage_options",
]
