from __future__ import annotations

import base64
import email.parser
import email.policy
import json
import pathlib
from typing import Any

import httpx2 as httpx
import pytest

import ai
from ai.models.core import helpers
from ai.types import messages

_FIXTURES = pathlib.Path(__file__).parent / "fixtures"
_MP3_BYTES = b"\xff\xf3\xc4\xc4\x00\x37\x9c\x3a\x1c\xb6\x7a\x4d"


def _make_model(handler: Any, *, model_id: str = "stt") -> ai.Model:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return ai.Model(id=model_id, provider=provider)


def _parse_multipart(
    request: httpx.Request,
) -> list[tuple[str, str | None, str | None, bytes]]:
    """Return ordered list of (field_name, filename, content_type, payload)."""
    raw = (
        f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
        + request.content
    )
    parsed = email.parser.BytesParser(policy=email.policy.default).parsebytes(
        raw
    )
    result: list[tuple[str, str | None, str | None, bytes]] = []
    for part in parsed.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_param("filename", header="content-disposition")
        ctype = part.get_content_type()
        payload = part.get_payload(decode=True)
        assert isinstance(name, str)
        assert isinstance(payload, bytes)
        result.append(
            (
                name,
                filename if isinstance(filename, str) else None,
                ctype,
                payload,
            )
        )
    return result


async def test_transcribe_multipart_order_options_and_diarized_result() -> None:
    fixture = json.loads(
        (_FIXTURES / "stt_diarized.json").read_text(encoding="utf-8")
    )
    captured_url: str = ""
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_url
        captured_url = str(request.url)
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(
            fixture["status_code"],
            json=fixture["body"],
            headers=fixture["headers"],
        )

    model = _make_model(_handler, model_id="stt")
    result = await ai.ops.transcribe(
        model,
        _MP3_BYTES,
        params=ai.ops.TranscribeParams(
            provider_options={
                "xai": {
                    "sample_rate": 24000,
                    "language": "en",
                    "multichannel": False,
                    "channels": 2,
                    "diarize": True,
                    "filler_words": True,
                    "vad_threshold": 0.4,
                    "keyterm": ["xAI", "Grok"],
                    "audio_format": "pcm",
                    "format": True,
                }
            }
        ),
    )

    assert captured_url == "https://xai.test/v1/stt"
    names = [part[0] for part in captured_parts]
    assert "model" not in names
    assert names[-1] == "file"
    assert names == [
        "sample_rate",
        "language",
        "multichannel",
        "channels",
        "diarize",
        "filler_words",
        "vad_threshold",
        "keyterm",
        "keyterm",
        "audio_format",
        "format",
        "file",
    ]
    text_fields = [(p[0], p[3].decode("utf-8")) for p in captured_parts[:-1]]
    assert text_fields == [
        ("sample_rate", "24000"),
        ("language", "en"),
        ("multichannel", "false"),
        ("channels", "2"),
        ("diarize", "true"),
        ("filler_words", "true"),
        ("vad_threshold", "0.4"),
        ("keyterm", "xAI"),
        ("keyterm", "Grok"),
        ("audio_format", "pcm"),
        ("format", "true"),
    ]
    file_part = captured_parts[-1]
    assert file_part[1] == "audio.mp3"
    assert file_part[2] == "audio/mpeg"
    assert file_part[3] == _MP3_BYTES

    assert (
        result.value.text
        == "Hello from xAI live probe, the secret number is 42."
    )
    assert result.value.language == "en"
    assert result.value.duration_seconds == 4.2
    assert len(result.value.segments) == 10
    assert result.value.segments[0] == ai.ops.TranscriptionSegment(
        text="Hello", start_second=0.121, end_second=0.322
    )
    assert result.provider_metadata == {
        "xai": {
            "trace_id": "a728a03e-a8da-4853-9d15-9a399701b719",
            "words": fixture["body"]["words"],
        }
    }


async def test_transcribe_model_field_rule_and_no_speaker_metadata() -> None:
    fixture = json.loads(
        (_FIXTURES / "stt_explicit_model.json").read_text(encoding="utf-8")
    )
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(
            fixture["status_code"],
            json=fixture["body"],
            headers=fixture["headers"],
        )

    model = _make_model(_handler, model_id="grok-voice-transcribe-2.0")
    result = await ai.ops.transcribe(
        model,
        _MP3_BYTES,
        params=ai.ops.TranscribeParams(
            provider_options={"xai": {"keyterm": "Grok"}}
        ),
    )

    names = [part[0] for part in captured_parts]
    assert names == ["model", "keyterm", "file"]
    assert captured_parts[0][3] == b"grok-voice-transcribe-2.0"
    assert captured_parts[1][3] == b"Grok"
    assert result.provider_metadata == {
        "xai": {"trace_id": "337441d0-ae0f-43f9-8d1d-c6d4c13366ba"}
    }


async def test_transcribe_file_part_with_bytes() -> None:
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(200, json={"text": "from bytes"})

    model = _make_model(_handler)
    part = messages.FilePart(
        data=_MP3_BYTES,
        media_type="audio/mpeg",
        filename="clip.mp3",
    )
    result = await ai.ops.transcribe(model, part)

    assert result.value.text == "from bytes"
    assert captured_parts == [("file", "clip.mp3", "audio/mpeg", _MP3_BYTES)]


async def test_transcribe_file_part_with_base64_and_data_url() -> None:
    b64_text = base64.b64encode(_MP3_BYTES).decode("ascii")

    for data_value in (b64_text, f"data:audio/mpeg;base64,{b64_text}"):
        captured_parts: list[tuple[str, str | None, str | None, bytes]] = []

        def _handler(
            request: httpx.Request,
            parts: list[
                tuple[str, str | None, str | None, bytes]
            ] = captured_parts,
        ) -> httpx.Response:
            parts.extend(_parse_multipart(request))
            return httpx.Response(200, json={"text": "from b64"})

        model = _make_model(_handler)
        part = messages.FilePart(data=data_value, media_type="audio/mpeg")
        result = await ai.ops.transcribe(model, part)

        assert result.value.text == "from b64"
        assert captured_parts == [
            ("file", "audio.mp3", "audio/mpeg", _MP3_BYTES)
        ]


async def test_transcribe_file_part_with_url_keeps_user_media_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []
    downloaded_urls: list[str] = []

    async def _fake_download(url: str, **_: Any) -> tuple[bytes, str | None]:
        downloaded_urls.append(url)
        return _MP3_BYTES, "audio/mpeg"

    monkeypatch.setattr(helpers.files, "download", _fake_download)

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(200, json={"text": "from url"})

    model = _make_model(_handler)
    part = messages.FilePart(
        data="https://example.com/speech.mp3",
        media_type="audio/wav",
    )
    result = await ai.ops.transcribe(model, part)

    assert downloaded_urls == ["https://example.com/speech.mp3"]
    assert result.value.text == "from url"
    assert captured_parts == [("file", "audio.wav", "audio/wav", _MP3_BYTES)]


async def test_transcribe_file_part_with_url_falls_back_to_download_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []

    async def _fake_download(url: str, **_: Any) -> tuple[bytes, str | None]:
        return _MP3_BYTES, "audio/ogg"

    monkeypatch.setattr(helpers.files, "download", _fake_download)

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(200, json={"text": "from url"})

    model = _make_model(_handler)
    part = messages.FilePart(data="https://example.com/clip", media_type="")
    await ai.ops.transcribe(model, part)

    assert captured_parts == [("file", "audio.ogg", "audio/ogg", _MP3_BYTES)]


async def test_transcribe_data_url_keeps_user_media_type() -> None:
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []
    b64_text = base64.b64encode(_MP3_BYTES).decode("ascii")

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(200, json={"text": "from data url"})

    model = _make_model(_handler)
    part = messages.FilePart(
        data=f"data:audio/ogg;base64,{b64_text}",
        media_type="audio/wav",
    )
    await ai.ops.transcribe(model, part)

    assert captured_parts == [("file", "audio.wav", "audio/wav", _MP3_BYTES)]


async def test_transcribe_malformed_json_raises_response_error() -> None:
    model = _make_model(lambda _: httpx.Response(200, text="bad json"))
    with pytest.raises(ai.ProviderResponseError):
        await ai.ops.transcribe(model, _MP3_BYTES)


async def test_transcribe_invalid_provider_options_raises_type_error() -> None:
    model = _make_model(lambda _: httpx.Response(200, json={"text": "ok"}))
    with pytest.raises(TypeError, match="provider_options"):
        await ai.ops.transcribe(
            model,
            _MP3_BYTES,
            params=ai.ops.TranscribeParams(provider_options={"xai": "bad"}),
        )


async def test_transcribe_unknown_provider_options_passed_through() -> None:
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(200, json={"text": "ok"})

    model = _make_model(_handler)
    await ai.ops.transcribe(
        model,
        _MP3_BYTES,
        params=ai.ops.TranscribeParams(
            provider_options={
                "xai": {
                    "custom_flag": True,
                    "custom_tags": ["a", "b"],
                    "ignored_none": None,
                }
            }
        ),
    )

    assert [(p[0], p[3].decode("utf-8")) for p in captured_parts[:-1]] == [
        ("custom_flag", "true"),
        ("custom_tags", "a"),
        ("custom_tags", "b"),
    ]
    assert captured_parts[-1][0] == "file"


async def test_transcribe_provider_metadata_uses_literal_xai_key() -> None:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json={"text": "hi"},
                    headers={"x-trace-id": "trace-stt-1"},
                )
            )
        ),
    ).model_copy(update={"name": "custom-xai"})
    model = ai.Model(id="stt", provider=provider)
    result = await ai.ops.transcribe(model, _MP3_BYTES)

    assert result.provider_metadata == {"xai": {"trace_id": "trace-stt-1"}}
