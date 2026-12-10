"""xAI text-to-speech and speech-to-text operations."""

from __future__ import annotations

import base64
import binascii
import mimetypes
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ... import errors
from ...models.core.helpers import files
from ...ops import items, transcriptions
from ...types import media, messages

if TYPE_CHECKING:
    from ...models.core import model as model_
    from ...ops import audio as audio_
    from . import client as client_

_DEFAULT_VOICE = "eve"
_DEFAULT_LANGUAGE = "auto"
_DEFAULT_CODEC = "mp3"

_CODEC_MEDIA_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "mulaw": "audio/mulaw",
    "alaw": "audio/alaw",
}
_RAW_CODECS: frozenset[str] = frozenset({"pcm", "mulaw", "alaw"})

_TTS_BODY_OPTIONS: tuple[str, ...] = (
    "optimize_streaming_latency",
    "text_normalization",
    "with_timestamps",
    "replace",
)

_STT_OPTION_FIELDS: tuple[str, ...] = (
    "sample_rate",
    "language",
    "multichannel",
    "channels",
    "diarize",
    "filler_words",
    "vad_threshold",
    "keyterm",
    "audio_format",
    "format",
)

_AUDIO_EXTENSIONS: dict[str, str] = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "aac",
    "audio/webm": "webm",
    "audio/pcm": "pcm",
    "audio/mulaw": "mulaw",
    "audio/pcmu": "mulaw",
    "audio/alaw": "alaw",
    "audio/pcma": "alaw",
}


def _provider_options(
    all_options: Mapping[str, Any], provider: str
) -> Mapping[str, Any]:
    key = provider if provider in all_options else "xai"
    raw = all_options.get(key)
    if raw is not None and not isinstance(raw, Mapping):
        raise TypeError(f"provider_options[{key!r}] must be a mapping")
    return raw or {}


def _multipart_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _decode_base64(value: str, *, label: str) -> bytes:
    try:
        return base64.b64decode(value)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 data in {label}") from exc


async def _file_part_to_bytes(
    part: messages.FilePart,
    *,
    media_type: str | None = None,
    label: str = "FilePart",
) -> tuple[bytes, str | None]:
    """Decode or download a ``FilePart`` to bytes; user media_type wins."""
    resolved_mt: str | None = (
        media_type if media_type is not None else part.media_type
    ) or None
    if isinstance(part.data, bytes):
        return part.data, resolved_mt
    if media.is_downloadable_url(part.data):
        raw, downloaded_ct = await files.download(part.data)
        if (
            not resolved_mt
            and downloaded_ct
            and downloaded_ct != "application/octet-stream"
        ):
            resolved_mt = downloaded_ct
        return raw, resolved_mt
    if part.data.startswith("data:"):
        data_mt, b64_content = media.split_data_url(part.data)
        if b64_content is None:
            raise ValueError(f"Invalid data URL in {label}")
        raw = _decode_base64(b64_content, label=f"{label} data URL")
        if not resolved_mt and data_mt:
            resolved_mt = data_mt
        return raw, resolved_mt
    return _decode_base64(part.data, label=label), resolved_mt


async def generate_audio(
    client: client_.XAIClient,
    model: model_.Model,
    prompt: audio_.AudioPrompt,
    *,
    params: audio_.AudioParams,
    provider: str,
) -> items.Item[list[messages.FilePart]]:
    """Synthesize speech via the xAI ``/tts`` endpoint."""
    del model  # xAI /tts has no model field in the request body.
    options = _provider_options(params.provider_options, provider)
    warnings: list[items.Warning] = []

    codec = _DEFAULT_CODEC
    if params.output_format is not None:
        if params.output_format in _CODEC_MEDIA_TYPES:
            codec = params.output_format
        else:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="output_format",
                    details=(
                        f"Unsupported output format: {params.output_format}. "
                        "Using mp3 instead."
                    ),
                )
            )

    if prompt.instructions is not None:
        warnings.append(
            items.Warning(
                kind="unsupported",
                feature="instructions",
                details=(
                    "xAI speech models do not support instructions. "
                    "Use xAI speech tags in text to control delivery."
                ),
            )
        )

    output_format: dict[str, Any] = {"codec": codec}
    if options.get("sample_rate") is not None:
        output_format["sample_rate"] = options["sample_rate"]
    if options.get("bit_rate") is not None:
        if codec == "mp3":
            output_format["bit_rate"] = options["bit_rate"]
        else:
            warnings.append(
                items.Warning(
                    kind="unsupported",
                    feature="bit_rate",
                    details=(
                        "xAI bit_rate is supported only for mp3 output. "
                        "It was ignored."
                    ),
                )
            )

    # xAI requires `language` on /tts (omitting it returns plain-text HTTP 422).
    body: dict[str, Any] = {
        "text": prompt.text,
        "voice_id": params.voice
        if params.voice is not None
        else _DEFAULT_VOICE,
        "language": (
            params.language
            if params.language is not None
            else _DEFAULT_LANGUAGE
        ),
        "output_format": output_format,
    }
    if params.speed is not None:
        body["speed"] = params.speed
    for field in _TTS_BODY_OPTIONS:
        if options.get(field) is not None:
            body[field] = options[field]

    response = await client.request("POST", "/tts", json=body)

    xai_metadata: dict[str, Any] = {}
    trace_id = response.headers.get("x-trace-id")
    if trace_id:
        xai_metadata["trace_id"] = trace_id
    if codec in _RAW_CODECS and "sample_rate" in output_format:
        xai_metadata["sample_rate"] = output_format["sample_rate"]

    if options.get("with_timestamps") is True:
        try:
            payload = response.json()
        except ValueError as exc:
            raise errors.ProviderResponseError(
                "Invalid JSON in xAI speech response",
                provider=provider,
                body=response.text,
            ) from exc
        if not isinstance(payload, Mapping):
            raise errors.ProviderResponseError(
                "Unexpected xAI speech response shape",
                provider=provider,
                body=payload,
            )
        raw_audio = payload.get("audio")
        if isinstance(raw_audio, str) and raw_audio:
            try:
                audio_bytes = _decode_base64(
                    raw_audio, label="xAI speech response"
                )
            except ValueError as exc:
                raise errors.ProviderResponseError(
                    str(exc),
                    provider=provider,
                    body=payload,
                ) from exc
        elif raw_audio is None or raw_audio == "":
            audio_bytes = b""
        else:
            raise errors.ProviderResponseError(
                "Unexpected audio field in xAI speech response",
                provider=provider,
                body=payload,
            )
        content_type = payload.get("content_type")
        if isinstance(content_type, str) and content_type.strip():
            media_type = content_type.split(";")[0].strip()
            xai_metadata["content_type"] = media_type
        else:
            media_type = _CODEC_MEDIA_TYPES[codec]
        if payload.get("duration") is not None:
            xai_metadata["duration"] = payload["duration"]
        if payload.get("audio_timestamps") is not None:
            xai_metadata["audio_timestamps"] = payload["audio_timestamps"]
    else:
        audio_bytes = response.content
        media_type = _CODEC_MEDIA_TYPES[codec]

    audio_parts = (
        [messages.FilePart(data=audio_bytes, media_type=media_type)]
        if audio_bytes
        else []
    )
    return items.Item(
        value=audio_parts,
        warnings=warnings,
        provider_metadata={provider: xai_metadata} if xai_metadata else None,
    )


async def transcribe(
    client: client_.XAIClient,
    model: model_.Model,
    audio: messages.FilePart | bytes,
    *,
    params: transcriptions.TranscribeParams,
    provider: str,
) -> items.Item[transcriptions.Transcription]:
    """Transcribe audio via the xAI ``/stt`` endpoint."""
    options = _provider_options(params.provider_options, provider)

    filename: str | None = None
    media_type: str | None = None
    if isinstance(audio, messages.FilePart):
        filename = audio.filename
        audio_bytes, media_type = await _file_part_to_bytes(
            audio, label="audio FilePart"
        )
    else:
        audio_bytes = audio

    if not media_type:
        media_type = media.detect_audio_media_type(audio_bytes) or "audio/wav"

    if not filename:
        base_media_type = media_type.split(";")[0].strip().lower()
        ext = _AUDIO_EXTENSIONS.get(base_media_type)
        if not ext:
            guessed = mimetypes.guess_extension(base_media_type)
            ext = guessed.lstrip(".") if guessed else "bin"
        filename = f"audio.{ext}"

    form_parts: list[tuple[str, Any]] = []
    if model.id and model.id != "stt":
        form_parts.append(("model", (None, model.id)))

    for field in _STT_OPTION_FIELDS:
        value = options.get(field)
        if value is None:
            continue
        if (
            field == "keyterm"
            and isinstance(value, Sequence)
            and not isinstance(value, str | bytes)
        ):
            for term in value:
                if term is not None:
                    form_parts.append(
                        ("keyterm", (None, _multipart_value(term)))
                    )
        else:
            form_parts.append((field, (None, _multipart_value(value))))

    # xAI expects `file` as the final multipart field.
    form_parts.append(("file", (filename, audio_bytes, media_type)))

    response = await client.request("POST", "/stt", files=form_parts)
    try:
        payload = response.json()
    except ValueError as exc:
        raise errors.ProviderResponseError(
            "Invalid JSON in xAI transcription response",
            provider=provider,
            body=response.text,
        ) from exc
    if not isinstance(payload, Mapping):
        raise errors.ProviderResponseError(
            "Unexpected xAI transcription response shape",
            provider=provider,
            body=payload,
        )

    segments: list[transcriptions.TranscriptionSegment] = []
    words_list: list[dict[str, Any]] = []
    raw_words = payload.get("words")
    if isinstance(raw_words, list):
        for entry in raw_words:
            if not isinstance(entry, Mapping):
                continue
            word = dict(entry)
            words_list.append(word)
            segments.append(
                transcriptions.TranscriptionSegment(
                    text=str(word.get("text") or ""),
                    start_second=float(word.get("start") or 0.0),
                    end_second=float(word.get("end") or 0.0),
                )
            )

    raw_language = payload.get("language")
    language = (
        raw_language if isinstance(raw_language, str) and raw_language else None
    )
    raw_duration = payload.get("duration")
    duration_seconds = (
        float(raw_duration)
        if isinstance(raw_duration, int | float)
        and not isinstance(raw_duration, bool)
        else None
    )

    transcription = transcriptions.Transcription(
        text=str(payload.get("text") or ""),
        segments=segments,
        language=language,
        duration_seconds=duration_seconds,
    )

    xai_metadata: dict[str, Any] = {}
    trace_id = response.headers.get("x-trace-id")
    if trace_id:
        xai_metadata["trace_id"] = trace_id
    if any(word.get("speaker") is not None for word in words_list):
        xai_metadata["words"] = words_list

    return items.Item(
        value=transcription,
        provider_metadata={provider: xai_metadata} if xai_metadata else None,
    )


__all__ = ["generate_audio", "transcribe"]
