from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import httpx2 as httpx
import pytest

import ai
from ai.models.core.helpers import files as files_helper
from ai.types import messages as messages_
from ai.types import usage

_FIXTURES = Path(__file__).parent / "fixtures"
_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
)
_PNG_B64 = base64.b64encode(_PNG_BYTES).decode("ascii")
_JPEG_BYTES = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
)
_JPEG_B64 = base64.b64encode(_JPEG_BYTES).decode("ascii")


def _load_fixture() -> dict[str, Any]:
    return cast(
        "dict[str, Any]",
        json.loads((_FIXTURES / "images_live.json").read_text()),
    )


def _make_model(
    handler: Any,
    model_id: str = "grok-imagine-image",
) -> ai.Model:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return ai.Model(id=model_id, provider=provider)


async def test_image_generation_b64_n2_from_live_capture() -> None:
    fixture = _load_fixture()["gen_b64_n2"]
    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append((str(req.url), json.loads(req.content)))
        return httpx.Response(
            fixture["response"]["status_code"],
            json=fixture["response"]["body"],
        )

    model = _make_model(handler)
    result = await ai.ops.generate_image(
        model,
        "A small blue square on a white background",
        params=ai.ops.ImageParams(n=2, aspect_ratio="1:1"),
    )

    assert len(captured) == 1
    url, body = captured[0]
    assert url == "https://xai.test/v1/images/generations"
    assert body == {
        "model": "grok-imagine-image",
        "prompt": "A small blue square on a white background",
        "n": 2,
        "aspect_ratio": "1:1",
        "response_format": "b64_json",
    }
    assert len(result.value) == 2
    assert all(part.media_type == "image/jpeg" for part in result.value)
    expected_b64 = fixture["response"]["body"]["data"][0]["b64_json"]
    assert result.value[0].data == expected_b64
    assert result.usage == usage.Usage(raw={"cost_in_usd_ticks": 400000000})
    assert result.provider_metadata == {
        "xai": {
            "images": [{}, {}],
        }
    }
    assert result.warnings == []


async def test_image_generation_url_downloads_and_uses_mime_type() -> None:
    fixture = _load_fixture()["gen_url"]
    captured_body: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(req.content))
        return httpx.Response(200, json=fixture["response"]["body"])

    model = _make_model(handler)
    expected_url = fixture["response"]["body"]["data"][0]["url"]

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_JPEG_BYTES, "application/octet-stream"),
    ) as mock_dl:
        result = await ai.ops.generate_image(
            model,
            "A minimalist red circle on a white background",
            params=ai.ops.ImageParams(
                aspect_ratio="16:9",
                provider_options={
                    "xai": {
                        "resolution": "1k",
                        "response_format": "url",
                    }
                },
            ),
        )

    mock_dl.assert_called_once_with(expected_url)
    assert captured_body["response_format"] == "url"
    assert captured_body["resolution"] == "1k"
    assert len(result.value) == 1
    assert result.value[0].data == _JPEG_BYTES
    assert result.value[0].media_type == "image/jpeg"
    assert result.usage == usage.Usage(raw={"cost_in_usd_ticks": 200000000})
    assert result.provider_metadata == {
        "xai": {
            "images": [{"url": expected_url}],
        }
    }


async def test_image_media_type_fallback_to_magic_bytes_and_png() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"b64_json": _JPEG_B64},
                    {"b64_json": base64.b64encode(b"unknown-bytes").decode()},
                ]
            },
        )

    result = await ai.ops.generate_image(_make_model(handler), "test")

    assert result.usage is None
    assert [part.media_type for part in result.value] == [
        "image/jpeg",
        "image/png",
    ]


async def test_image_all_provider_options_and_metadata_fields() -> None:
    captured_body: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "b64_json": _PNG_B64,
                        "revised_prompt": "A detailed red fox",
                        "file_output": {
                            "file_id": "file_123",
                            "filename": "fox.png",
                            "expires_at": 1700000000,
                            "public_url": "https://files.x.ai/fox.png",
                            "public_url_expires_at": 1700003600,
                        },
                    }
                ],
                "usage": {"cost_in_usd_ticks": 600000000},
            },
        )

    result = await ai.ops.generate_image(
        _make_model(handler, model_id="grok-imagine-image-2.0"),
        "a red fox",
        params=ai.ops.ImageParams(
            provider_options={
                "xai": {
                    "aspect_ratio": "4:3",
                    "resolution": "2k",
                    "quality": "auto",
                    "output_format": "png",
                    "sync_mode": True,
                    "user": "user-42",
                    "storage_options": {
                        "filename": "fox.png",
                        "expires_after": 7200,
                        "public_url": {"expires_after": 3600},
                    },
                }
            }
        ),
    )

    assert captured_body == {
        "model": "grok-imagine-image-2.0",
        "prompt": "a red fox",
        "n": 1,
        "response_format": "b64_json",
        "aspect_ratio": "4:3",
        "resolution": "2k",
        "quality": "auto",
        "output_format": "png",
        "sync_mode": True,
        "user": "user-42",
        "storage_options": {
            "filename": "fox.png",
            "expires_after": 7200,
            "public_url": {"expires_after": 3600},
        },
    }
    assert result.usage == usage.Usage(raw={"cost_in_usd_ticks": 600000000})
    assert result.provider_metadata == {
        "xai": {
            "images": [
                {
                    "revised_prompt": "A detailed red fox",
                    "file_output": {
                        "file_id": "file_123",
                        "filename": "fox.png",
                        "expires_at": 1700000000,
                        "public_url": "https://files.x.ai/fox.png",
                        "public_url_expires_at": 1700003600,
                    },
                }
            ],
        }
    }


async def test_image_standard_aspect_ratio_overrides_provider_option() -> None:
    captured_body: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(req.content))
        return httpx.Response(200, json={"data": [{"b64_json": _PNG_B64}]})

    await ai.ops.generate_image(
        _make_model(handler),
        "fox",
        params=ai.ops.ImageParams(
            aspect_ratio="16:9",
            provider_options={"xai": {"aspect_ratio": "1:1"}},
        ),
    )

    assert captured_body["aspect_ratio"] == "16:9"


async def test_image_warnings_for_size_seed_and_mask() -> None:
    captured_body: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(req.content))
        return httpx.Response(200, json={"data": [{"b64_json": _PNG_B64}]})

    result = await ai.ops.generate_image(
        _make_model(handler),
        ai.ops.ImagePrompt(text="a fox", mask=_PNG_BYTES),
        params=ai.ops.ImageParams(size="1024x1024", seed=123),
    )

    assert "size" not in captured_body
    assert "seed" not in captured_body
    assert "mask" not in captured_body
    assert [(w.kind, w.feature) for w in result.warnings] == [
        ("unsupported", "size"),
        ("unsupported", "seed"),
        ("unsupported", "mask"),
    ]


async def test_image_edit_single_input_uses_image_field() -> None:
    fixture = _load_fixture()["edit_1img"]
    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append((str(req.url), json.loads(req.content)))
        return httpx.Response(200, json=fixture["response"]["body"])

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_JPEG_BYTES, "image/jpeg"),
    ):
        result = await ai.ops.generate_image(
            _make_model(handler),
            ai.ops.ImagePrompt(
                text="Add a small white star in the center",
                images=[_PNG_BYTES],
            ),
            params=ai.ops.ImageParams(
                provider_options={"xai": {"response_format": "url"}}
            ),
        )

    url, body = captured[0]
    assert url == "https://xai.test/v1/images/edits"
    assert body["image"] == {
        "url": f"data:image/png;base64,{_PNG_B64}",
        "type": "image_url",
    }
    assert "images" not in body
    assert result.usage == usage.Usage(raw={"cost_in_usd_ticks": 220000000})
    assert result.provider_metadata is not None
    assert "cost_in_usd_ticks" not in result.provider_metadata["xai"]


async def test_image_edit_multiple_input_types() -> None:
    fixture = _load_fixture()["edit_2imgs"]
    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append((str(req.url), json.loads(req.content)))
        return httpx.Response(200, json=fixture["response"]["body"])

    inputs: list[messages_.FilePart | bytes | str] = [
        messages_.FilePart(data=_PNG_BYTES, media_type="image/png"),
        messages_.FilePart(
            data="https://example.com/a.jpg", media_type="image/jpeg"
        ),
        _JPEG_BYTES,
        "https://example.com/b.png",
        _PNG_B64,
    ]

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_JPEG_BYTES, "image/jpeg"),
    ):
        await ai.ops.generate_image(
            _make_model(handler),
            ai.ops.ImagePrompt(text="Blend them", images=inputs),
        )

    url, body = captured[0]
    assert url == "https://xai.test/v1/images/edits"
    assert "image" not in body
    assert body["images"] == [
        {"url": f"data:image/png;base64,{_PNG_B64}", "type": "image_url"},
        {"url": "https://example.com/a.jpg", "type": "image_url"},
        {"url": f"data:image/jpeg;base64,{_JPEG_B64}", "type": "image_url"},
        {"url": "https://example.com/b.png", "type": "image_url"},
        {"url": f"data:image/png;base64,{_PNG_B64}", "type": "image_url"},
    ]


async def test_image_moderation_block_raises_non_retryable_provider_error() -> (
    None
):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "url": "https://imgen.x.ai/blocked.jpeg",
                        "respect_moderation": False,
                    }
                ]
            },
        )

    with pytest.raises(ai.ProviderResponseError) as exc_info:
        await ai.ops.generate_image(_make_model(handler), "blocked prompt")

    assert exc_info.value.provider == "xai"
    assert exc_info.value.is_retryable is False
    assert "content policy" in str(exc_info.value).lower()


async def test_image_api_error_maps_to_provider_status_error() -> None:
    fixture = _load_fixture()["validation_error_quality"]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            fixture["response"]["status_code"],
            json=fixture["response"]["body"],
            headers={"x-request-id": "req-err-1"},
        )

    with pytest.raises(ai.ProviderBadRequestError) as exc_info:
        await ai.ops.generate_image(
            _make_model(handler, model_id="grok-imagine-image-2.0"),
            "test",
            params=ai.ops.ImageParams(
                provider_options={"xai": {"quality": "high"}}
            ),
        )

    assert exc_info.value.provider == "xai"
    assert exc_info.value.request_id == "req-err-1"
    assert "low, medium, auto" in str(exc_info.value)


async def test_image_incorrect_api_key_400_maps_to_authentication_error() -> (
    None
):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "code": "Client specified an invalid argument",
                "error": "Incorrect API key provided: bad-key",
            },
        )

    with pytest.raises(ai.ProviderAuthenticationError):
        await ai.ops.generate_image(_make_model(handler), "test")


async def test_image_url_item_prefers_response_mime_type_over_magic_bytes() -> (
    None
):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "url": "https://imgen.x.ai/out.webp",
                        "mime_type": "image/webp",
                    }
                ]
            },
        )

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_JPEG_BYTES, "image/jpeg"),
    ):
        result = await ai.ops.generate_image(_make_model(handler), "a fox")

    assert result.value[0].media_type == "image/webp"


async def test_image_download_failure_cancels_sibling_downloads() -> None:
    started = asyncio.Event()
    cancelled = False

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"url": "https://imgen.x.ai/slow.png"},
                    {"url": "https://imgen.x.ai/fail.png"},
                ]
            },
        )

    async def fake_download(url: str, **_: Any) -> tuple[bytes, str | None]:
        nonlocal cancelled
        if url.endswith("slow.png"):
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled = True
                raise
        await started.wait()
        raise files_helper.DownloadError(url, status_code=500)

    with (
        patch(
            "ai.models.core.helpers.files.download",
            side_effect=fake_download,
        ),
        pytest.raises(files_helper.DownloadError),
    ):
        await ai.ops.generate_image(_make_model(handler), "two foxes")

    assert cancelled is True


@pytest.mark.parametrize(
    "bad_storage",
    [
        {"expires_after": 3600},
        {"filename": "fox.png", "expires_after": 0},
        {"filename": "fox.png", "public_url": {"expires_after": 100}},
    ],
)
async def test_image_storage_options_validation(
    bad_storage: dict[str, Any],
) -> None:
    called = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"data": []})

    with pytest.raises(ValueError, match="storage_options"):
        await ai.ops.generate_image(
            _make_model(handler),
            "fox",
            params=ai.ops.ImageParams(
                provider_options={"xai": {"storage_options": bad_storage}}
            ),
        )

    assert not called


async def test_image_invalid_provider_options_raises_type_error() -> None:
    model = _make_model(
        lambda _: httpx.Response(200, json={"data": [{"b64_json": _PNG_B64}]})
    )
    with pytest.raises(TypeError, match="provider_options"):
        await ai.ops.generate_image(
            model,
            "fox",
            params=ai.ops.ImageParams(provider_options={"xai": "bad"}),
        )


async def test_image_unknown_provider_options_passed_through() -> None:
    captured_body: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(req.content))
        return httpx.Response(200, json={"data": [{"b64_json": _PNG_B64}]})

    await ai.ops.generate_image(
        _make_model(handler),
        "fox",
        params=ai.ops.ImageParams(
            provider_options={
                "xai": {"custom_flag": "yes", "ignored_none": None}
            }
        ),
    )

    assert captured_body["custom_flag"] == "yes"
    assert "ignored_none" not in captured_body


async def test_image_provider_metadata_uses_literal_xai_key() -> None:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, json={"data": [{"b64_json": _PNG_B64}]}
                )
            )
        ),
    ).model_copy(update={"name": "custom-xai"})
    model = ai.Model(id="grok-imagine-image", provider=provider)
    result = await ai.ops.generate_image(model, "fox")

    assert result.provider_metadata == {"xai": {"images": [{}]}}
