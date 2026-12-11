from __future__ import annotations

import base64
import json
import pathlib
from typing import Any

import httpx2 as httpx
import pytest

import ai

_FIXTURES = pathlib.Path(__file__).parent / "fixtures"
_MP3_BYTES = b"\xff\xf3\xc4\xc4\x00\x37\x9c\x3a\x1c\xb6\x7a\x4d"


def _make_model(handler: Any, *, model_id: str = "tts") -> ai.Model:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return ai.Model(id=model_id, provider=provider)


async def test_speech_defaults_and_trace_id() -> None:
    captured_url: str = ""
    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_url
        captured_url = str(request.url)
        captured_body.update(json.loads(request.content))
        return httpx.Response(
            200,
            content=_MP3_BYTES,
            headers={
                "content-type": "audio/mpeg",
                "x-trace-id": "e230c112-ee56-4cd9-9212-6b1ea3480e8c",
            },
        )

    model = _make_model(_handler)
    result = await ai.ops.generate_audio(model, "Hello from xAI")

    assert captured_url == "https://xai.test/v1/tts"
    assert captured_body == {
        "text": "Hello from xAI",
        "language": "auto",
    }
    assert "model" not in captured_body
    assert "voice_id" not in captured_body
    assert "output_format" not in captured_body
    assert len(result.value) == 1
    assert result.value[0].data == _MP3_BYTES
    assert result.value[0].media_type == "audio/mpeg"
    assert result.warnings == []
    assert result.provider_metadata == {
        "xai": {"trace_id": "e230c112-ee56-4cd9-9212-6b1ea3480e8c"}
    }


async def test_speech_all_standard_params_and_provider_options() -> None:
    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, content=_MP3_BYTES)

    model = _make_model(_handler)
    await ai.ops.generate_audio(
        model,
        "Read nginx fast",
        params=ai.ops.AudioParams(
            voice="ara",
            output_format="mp3",
            speed=1.25,
            language="en",
            provider_options={
                "xai": {
                    "sample_rate": 24000,
                    "bit_rate": 128000,
                    "optimize_streaming_latency": 1,
                    "text_normalization": True,
                    "with_timestamps": False,
                    "replace": {"nginx": "engine x"},
                }
            },
        ),
    )

    assert captured_body == {
        "text": "Read nginx fast",
        "voice_id": "ara",
        "language": "en",
        "output_format": {
            "codec": "mp3",
            "sample_rate": 24000,
            "bit_rate": 128000,
        },
        "speed": 1.25,
        "optimize_streaming_latency": 1,
        "text_normalization": True,
        "with_timestamps": False,
        "replace": {"nginx": "engine x"},
    }


@pytest.mark.parametrize(
    ("codec", "expected_media_type"),
    [
        ("mp3", "audio/mpeg"),
        ("wav", "audio/wav"),
        ("pcm", "audio/pcm"),
        ("mulaw", "audio/mulaw"),
        ("alaw", "audio/alaw"),
    ],
)
async def test_speech_codec_to_media_type_mapping(
    codec: str,
    expected_media_type: str,
) -> None:
    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, content=b"\x01\x02\x03\x04")

    model = _make_model(_handler)
    result = await ai.ops.generate_audio(
        model,
        "hi",
        params=ai.ops.AudioParams(output_format=codec),
    )

    assert captured_body["output_format"] == {"codec": codec}
    assert result.warnings == []
    assert len(result.value) == 1
    assert result.value[0].media_type == expected_media_type
    assert result.value[0].data == b"\x01\x02\x03\x04"


async def test_speech_unsupported_format_falls_back_to_mp3_with_warning() -> (
    None
):
    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, content=_MP3_BYTES)

    model = _make_model(_handler)
    result = await ai.ops.generate_audio(
        model,
        "hello",
        params=ai.ops.AudioParams(output_format="opus"),
    )

    assert captured_body["output_format"] == {"codec": "mp3"}
    assert result.value[0].media_type == "audio/mpeg"
    assert len(result.warnings) == 1
    assert result.warnings[0].kind == "unsupported"
    assert result.warnings[0].feature == "output_format"
    assert result.warnings[0].details is not None
    assert "opus" in result.warnings[0].details


async def test_speech_instructions_and_non_mp3_bit_rate_warn() -> None:
    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, content=b"RIFF....WAVE")

    model = _make_model(_handler)
    result = await ai.ops.generate_audio(
        model,
        ai.ops.AudioPrompt(text="hello", instructions="whisper softly"),
        params=ai.ops.AudioParams(
            output_format="wav",
            provider_options={
                "xai": {"bit_rate": 128000, "sample_rate": 24000}
            },
        ),
    )

    assert captured_body["output_format"] == {
        "codec": "wav",
        "sample_rate": 24000,
    }
    assert "instructions" not in captured_body
    features = {w.feature for w in result.warnings}
    assert features == {"instructions", "bit_rate"}
    assert all(w.kind == "unsupported" for w in result.warnings)


async def test_speech_with_timestamps_decodes_json_envelope() -> None:
    fixture = json.loads(
        (_FIXTURES / "audio_tts_timestamps.json").read_text(encoding="utf-8")
    )
    expected_bytes = base64.b64decode(fixture["body"]["audio"])

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["with_timestamps"] is True
        return httpx.Response(
            fixture["status_code"],
            json=fixture["body"],
            headers=fixture["headers"],
        )

    model = _make_model(_handler)
    result = await ai.ops.generate_audio(
        model,
        "Testing.",
        params=ai.ops.AudioParams(
            voice="rex",
            language="en",
            output_format="wav",
            provider_options={
                "xai": {"sample_rate": 24000, "with_timestamps": True}
            },
        ),
    )

    assert len(result.value) == 1
    assert result.value[0].data == expected_bytes
    assert result.value[0].media_type == "audio/wav"
    assert result.provider_metadata == {
        "xai": {
            "trace_id": "cb3e4744-6abf-4750-af97-9044e6be0aa7",
            "content_type": "audio/wav",
            "duration": 2.23,
            "audio_timestamps": fixture["body"]["audio_timestamps"],
        }
    }


async def test_speech_plain_text_422_maps_to_unprocessable_entity() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            text=(
                "Failed to deserialize the JSON body into the target type: "
                "missing field `language` at line 1 column 80"
            ),
            headers={
                "content-type": "text/plain; charset=utf-8",
                "x-trace-id": "294d2a25-6a81-4a59-bd6d-457dad51fe80",
            },
        )

    model = _make_model(_handler)
    with pytest.raises(ai.ProviderUnprocessableEntityError) as exc_info:
        await ai.ops.generate_audio(model, "hello")

    exc = exc_info.value
    assert exc.provider == "xai"
    assert "missing field `language`" in exc.message
    assert exc.request_id == "294d2a25-6a81-4a59-bd6d-457dad51fe80"
    assert exc.http_context is not None
    assert exc.http_context.status_code == 422


async def test_speech_invalid_provider_options_type_raises() -> None:
    model = _make_model(lambda _: httpx.Response(200, content=_MP3_BYTES))
    with pytest.raises(TypeError, match="provider_options"):
        await ai.ops.generate_audio(
            model,
            "hello",
            params=ai.ops.AudioParams(provider_options={"xai": "bad"}),
        )


async def test_speech_with_timestamps_invalid_json_raises_response_error() -> (
    None
):
    model = _make_model(
        lambda _: httpx.Response(200, text="not json", headers={})
    )
    with pytest.raises(ai.ProviderResponseError):
        await ai.ops.generate_audio(
            model,
            "hello",
            params=ai.ops.AudioParams(
                provider_options={"xai": {"with_timestamps": True}}
            ),
        )


@pytest.mark.parametrize("codec", ["pcm", "mulaw", "alaw"])
async def test_speech_raw_codec_records_sent_sample_rate_in_metadata(
    codec: str,
) -> None:
    model = _make_model(
        lambda _: httpx.Response(200, content=b"\x01\x02\x03\x04")
    )
    result = await ai.ops.generate_audio(
        model,
        "hi",
        params=ai.ops.AudioParams(
            output_format=codec,
            provider_options={"xai": {"sample_rate": 16000}},
        ),
    )

    assert result.provider_metadata == {"xai": {"sample_rate": 16000}}


async def test_speech_non_raw_codec_and_omitted_sample_rate_omit_metadata() -> (
    None
):
    model = _make_model(lambda _: httpx.Response(200, content=_MP3_BYTES))

    wav_res = await ai.ops.generate_audio(
        model,
        "hi",
        params=ai.ops.AudioParams(
            output_format="wav",
            provider_options={"xai": {"sample_rate": 24000}},
        ),
    )
    assert wav_res.provider_metadata is None

    pcm_no_rate = await ai.ops.generate_audio(
        model,
        "hi",
        params=ai.ops.AudioParams(output_format="pcm"),
    )
    assert pcm_no_rate.provider_metadata is None


async def test_speech_header_media_type_and_sample_rate_only() -> None:
    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(
            200,
            content=b"raw-bytes",
            headers={"content-type": "audio/ogg; charset=binary"},
        )

    model = _make_model(_handler)
    result = await ai.ops.generate_audio(
        model,
        "hello",
        params=ai.ops.AudioParams(
            provider_options={"xai": {"sample_rate": 24000}}
        ),
    )

    assert captured_body == {
        "text": "hello",
        "language": "auto",
        "output_format": {"sample_rate": 24000},
    }
    assert result.value[0].media_type == "audio/ogg"


async def test_speech_unknown_provider_options_passed_through() -> None:
    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(
            200, content=_MP3_BYTES, headers={"content-type": "audio/mpeg"}
        )

    model = _make_model(_handler)
    await ai.ops.generate_audio(
        model,
        "hello",
        params=ai.ops.AudioParams(
            provider_options={
                "xai": {
                    "sample_rate": 24000,
                    "custom_flag": "yes",
                    "ignored_none": None,
                }
            }
        ),
    )

    assert captured_body["custom_flag"] == "yes"
    assert "ignored_none" not in captured_body
    assert "sample_rate" not in captured_body
    assert captured_body["output_format"] == {"sample_rate": 24000}


async def test_speech_provider_metadata_uses_literal_xai_key() -> None:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    content=_MP3_BYTES,
                    headers={
                        "content-type": "audio/mpeg",
                        "x-trace-id": "trace-custom-1",
                    },
                )
            )
        ),
    ).model_copy(update={"name": "custom-xai"})
    model = ai.Model(id="tts", provider=provider)
    result = await ai.ops.generate_audio(model, "hello")

    assert result.provider_metadata == {"xai": {"trace_id": "trace-custom-1"}}
