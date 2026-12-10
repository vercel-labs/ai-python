from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import async_solipsism  # type: ignore[import-untyped]
import httpx2 as httpx
import pytest

import ai
from ai.types import messages as messages_

_FIXTURES = Path(__file__).parent / "fixtures"
_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
)
_PNG_B64 = base64.b64encode(_PNG_BYTES).decode("ascii")
_MP4_BYTES = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41"
_WAV_BYTES = b"RIFF\x24\x00\x00\x00WAVEfmt "
_WAV_B64 = base64.b64encode(_WAV_BYTES).decode("ascii")


def _load_video_fixture() -> dict[str, Any]:
    return cast(
        "dict[str, Any]",
        json.loads((_FIXTURES / "videos_live.json").read_text()),
    )


def _load_failed_poll_fixture() -> dict[str, Any]:
    return cast(
        "dict[str, Any]",
        json.loads((_FIXTURES / "videos_failed_poll_live.json").read_text()),
    )


@pytest.fixture
def event_loop_policy() -> async_solipsism.EventLoopPolicy:
    return async_solipsism.EventLoopPolicy()


def _make_model(
    handler: Any,
    model_id: str = "grok-imagine-video-1.5-lite",
) -> ai.Model:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return ai.Model(id=model_id, provider=provider)


def _immediate_done_handler(
    captured: list[tuple[str, str, dict[str, Any] | None]],
    *,
    request_id: str = "req-1",
    video_url: str = "https://vidgen.x.ai/out.mp4",
    duration: int = 5,
    cost_ticks: int = 200000000,
) -> Any:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        captured.append((req.method, str(req.url), body))
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": request_id})
        return httpx.Response(
            200,
            json={
                "status": "done",
                "video": {
                    "url": video_url,
                    "duration": duration,
                    "respect_moderation": True,
                },
                "usage": {"cost_in_usd_ticks": cost_ticks},
                "progress": 100,
            },
        )

    return handler


# ---------------------------------------------------------------------------
# Modes and request bodies
# ---------------------------------------------------------------------------


async def test_video_text_to_video_from_live_capture_and_polling() -> None:
    fixture = _load_video_fixture()
    create_resp = fixture["create_try1"]["response"]["body"]
    poll_pending = fixture["polls"][0]["response"]
    poll_done = fixture["polls"][1]["response"]
    request_id = create_resp["request_id"]
    video_url = poll_done["body"]["video"]["url"]

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    poll_times: list[float] = []
    requests: list[tuple[str, str, dict[str, Any] | None]] = []
    poll_count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        body = json.loads(req.content) if req.content else None
        requests.append((req.method, str(req.url), body))
        if req.method == "POST":
            return httpx.Response(200, json=create_resp)
        poll_times.append(loop.time() - t0)
        poll_count += 1
        if poll_count == 1:
            return httpx.Response(
                poll_pending["status_code"], json=poll_pending["body"]
            )
        if poll_count == 2:
            # HTTP 202 with empty body (documented xAI polling behavior).
            return httpx.Response(202, content=b"")
        if poll_count == 3:
            return httpx.Response(
                200, json={"status": "pending", "progress": 50}
            )
        return httpx.Response(poll_done["status_code"], json=poll_done["body"])

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ) as mock_dl:
        result = await ai.ops.generate_video(
            _make_model(handler, model_id="grok-imagine-video-1.5-lite"),
            "A gently flickering candle flame in a dark room",
            params=ai.ops.VideoParams(
                duration=1,
                aspect_ratio="16:9",
                resolution="854x480",
                generate_audio=True,
                provider_options={"xai": {"poll_interval": 3, "user": "u-1"}},
            ),
        )

    assert requests[0] == (
        "POST",
        "https://xai.test/v1/videos/generations",
        {
            "model": "grok-imagine-video-1.5-lite",
            "prompt": "A gently flickering candle flame in a dark room",
            "duration": 1,
            "aspect_ratio": "16:9",
            "resolution": "480p",
            "generate_audio": True,
            "user": "u-1",
        },
    )
    assert all(
        url == f"https://xai.test/v1/videos/{request_id}"
        for _, url, _ in requests[1:]
    )
    assert poll_times == pytest.approx([0.0, 3.0, 6.0, 9.0])
    mock_dl.assert_called_once_with(video_url)
    assert len(result.value) == 1
    assert result.value[0].data == _MP4_BYTES
    assert result.value[0].media_type == "video/mp4"
    assert result.provider_metadata == {
        "xai": {
            "request_id": request_id,
            "video_url": video_url,
            "duration": 1,
            "cost_in_usd_ticks": 200000000,
            "progress": 100,
        }
    }
    assert result.warnings == []


async def test_video_image_to_video_image_and_frame_images() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(
                _immediate_done_handler(captured),
                model_id="grok-imagine-video-1.5",
            ),
            ai.ops.VideoPrompt(
                text="morph smoothly",
                image="https://example.com/ignored-start.png",
                frame_images=[
                    ai.ops.FrameImage(
                        image=_PNG_BYTES, frame_type="first_frame"
                    ),
                    ai.ops.FrameImage(
                        image="https://example.com/end.png",
                        frame_type="last_frame",
                    ),
                ],
            ),
            params=ai.ops.VideoParams(
                resolution="1920x1080",
                provider_options={
                    "xai": {
                        "keyframes": [
                            {
                                "image_url": "https://example.com/mid.png",
                                "timestamp_seconds": 2.5,
                            }
                        ],
                        "storage_options": {
                            "filename": "clip.mp4",
                            "expires_after": 3600,
                            "public_url": True,
                        },
                    }
                },
            ),
        )

    assert captured[0][1] == "https://xai.test/v1/videos/generations"
    assert captured[0][2] == {
        "model": "grok-imagine-video-1.5",
        "prompt": "morph smoothly",
        "resolution": "1080p",
        "image": {"url": f"data:image/png;base64,{_PNG_B64}"},
        "last_frame": {"url": "https://example.com/end.png"},
        "keyframes": [
            {
                "image": {"url": "https://example.com/mid.png"},
                "timestamp_s": 2.5,
            }
        ],
        "storage_options": {
            "filename": "clip.mp4",
            "expires_after": 3600,
            "public_url": True,
        },
    }
    assert any(
        w.message and "first_frame" in w.message for w in result.warnings
    )


async def test_video_last_frame_and_keyframes_warn_on_non_1_5_model() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(
                _immediate_done_handler(captured),
                model_id="grok-imagine-video",
            ),
            ai.ops.VideoPrompt(
                text="animate",
                frame_images=[
                    ai.ops.FrameImage(
                        image="https://example.com/start.png",
                        frame_type="first_frame",
                    ),
                    ai.ops.FrameImage(
                        image="https://example.com/end.png",
                        frame_type="last_frame",
                    ),
                ],
            ),
            params=ai.ops.VideoParams(
                resolution="1920x1080",
                provider_options={
                    "xai": {
                        "keyframes": [
                            {
                                "image_url": "https://example.com/kf.png",
                                "timestamp_seconds": 1.0,
                            }
                        ]
                    }
                },
            ),
        )

    body = captured[0][2]
    assert body is not None
    assert body["image"] == {"url": "https://example.com/start.png"}
    assert "last_frame" not in body
    assert "keyframes" not in body
    assert body["resolution"] == "1080p"
    features = [w.feature for w in result.warnings]
    assert "keyframes" in features
    assert "frame_images" in features
    assert "resolution" in features


async def test_video_reference_to_video_mode_and_720p_downgrade() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(
                _immediate_done_handler(captured),
                model_id="grok-imagine-video-1.5",
            ),
            ai.ops.VideoPrompt(
                text="combine subject and voice",
                references=[
                    "https://example.com/subject-no-ext",
                    messages_.FilePart(data=_WAV_BYTES, media_type="audio/wav"),
                    messages_.FilePart(data=_MP4_BYTES, media_type="video/mp4"),
                ],
            ),
            params=ai.ops.VideoParams(
                resolution="1920x1080",
                provider_options={
                    "xai": {
                        "reference_image_urls": [
                            "https://example.com/legacy-ignored.png"
                        ],
                        "reference_voice_ids": ["v1", "v2", "v3"],
                    }
                },
            ),
        )

    assert captured[0][1] == "https://xai.test/v1/videos/generations"
    assert captured[0][2] == {
        "model": "grok-imagine-video-1.5",
        "prompt": "combine subject and voice",
        "resolution": "720p",
        "reference_images": [{"url": "https://example.com/subject-no-ext"}],
        "reference_audios": [
            {"url": f"data:audio/wav;base64,{_WAV_B64}"},
            {"voice_id": "v1"},
            {"voice_id": "v2"},
        ],
    }
    warning_features = [w.feature for w in result.warnings]
    # Both video reference ignore and >3 audio cap warn on "references".
    assert warning_features.count("references") == 2
    assert "resolution" in warning_features


async def test_video_edit_mode_endpoint_body_and_warnings() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(
                _immediate_done_handler(captured),
                model_id="grok-imagine-video",
            ),
            "make the sky golden",
            params=ai.ops.VideoParams(
                duration=4,
                aspect_ratio="16:9",
                resolution="1280x720",
                generate_audio=False,
                fps=24,
                seed=7,
                n=2,
                provider_options={
                    "xai": {
                        "video_url": "https://example.com/source.mp4",
                        "user": "editor-1",
                    }
                },
            ),
        )

    assert captured[0][1] == "https://xai.test/v1/videos/edits"
    assert captured[0][2] == {
        "model": "grok-imagine-video",
        "prompt": "make the sky golden",
        "video": {"url": "https://example.com/source.mp4"},
        "user": "editor-1",
    }
    assert {w.feature for w in result.warnings} == {
        "fps",
        "seed",
        "n",
        "duration",
        "aspect_ratio",
        "resolution",
        "generate_audio",
    }


async def test_video_extend_mode_endpoint_body_and_warnings() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(
                _immediate_done_handler(captured),
                model_id="grok-imagine-video",
            ),
            "continue walking into the forest",
            params=ai.ops.VideoParams(
                duration=6,
                aspect_ratio="16:9",
                resolution="1280x720",
                generate_audio=True,
                provider_options={
                    "xai": {
                        "mode": "extend-video",
                        "video_url": "https://example.com/source.mp4",
                        "user": "omitted-in-extend",
                    }
                },
            ),
        )

    assert captured[0][1] == "https://xai.test/v1/videos/extensions"
    assert captured[0][2] == {
        "model": "grok-imagine-video",
        "prompt": "continue walking into the forest",
        "duration": 6,
        "video": {"url": "https://example.com/source.mp4"},
    }
    assert {w.feature for w in result.warnings} == {
        "aspect_ratio",
        "resolution",
        "generate_audio",
    }


async def test_video_frame_images_suppresses_refs_and_rejects_video() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(_immediate_done_handler(captured)),
            ai.ops.VideoPrompt(
                text="test",
                frame_images=[
                    ai.ops.FrameImage(
                        image=messages_.FilePart(
                            data=_MP4_BYTES, media_type="video/mp4"
                        ),
                        frame_type="first_frame",
                    )
                ],
                references=["https://example.com/ref.png"],
            ),
            params=ai.ops.VideoParams(resolution="999x999"),
        )

    body = captured[0][2]
    assert body is not None
    assert "image" not in body
    assert "reference_images" not in body
    assert "resolution" not in body
    assert any(
        w.message and "frame_images" in w.message for w in result.warnings
    )
    assert any(w.feature == "frame_images" for w in result.warnings)
    assert any(w.feature == "resolution" for w in result.warnings)


# ---------------------------------------------------------------------------
# Polling terminal states and errors
# ---------------------------------------------------------------------------


async def test_video_poll_failed_from_live_capture() -> None:
    failed = _load_failed_poll_fixture()
    req_id = failed["request_id"]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": req_id})
        return httpx.Response(
            failed["response"]["status_code"],
            json=failed["response"]["body"],
        )

    with pytest.raises(ai.ProviderBadRequestError) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "make it brighter",
            params=ai.ops.VideoParams(
                provider_options={"xai": {"video_url": "not-a-valid-url"}}
            ),
        )

    assert exc_info.value.provider == "xai"
    assert exc_info.value.request_id == req_id
    assert exc_info.value.is_retryable is False
    assert "base64-encoded video" in str(exc_info.value)


async def test_video_poll_expired_raises_provider_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-exp"})
        return httpx.Response(200, json={"status": "expired"})

    with pytest.raises(ai.ProviderResponseError) as exc_info:
        await ai.ops.generate_video(_make_model(handler), "a fox")

    assert exc_info.value.request_id == "req-exp"
    assert exc_info.value.is_retryable is False
    assert "expired" in str(exc_info.value).lower()


async def test_video_poll_moderation_block_raises_non_retryable_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-mod"})
        return httpx.Response(
            200,
            json={
                "status": "done",
                "video": {
                    "url": "https://vidgen.x.ai/x.mp4",
                    "respect_moderation": False,
                },
            },
        )

    with pytest.raises(ai.ProviderResponseError) as exc_info:
        await ai.ops.generate_video(_make_model(handler), "blocked")

    assert exc_info.value.is_retryable is False
    assert "content policy" in str(exc_info.value).lower()


async def test_video_poll_missing_url_raises_provider_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-nourl"})
        return httpx.Response(200, json={"status": "done", "video": {}})

    with pytest.raises(ai.ProviderResponseError) as exc_info:
        await ai.ops.generate_video(_make_model(handler), "a fox")

    assert exc_info.value.is_retryable is False
    assert "no video url" in str(exc_info.value).lower()


async def test_video_poll_timeout_is_non_retryable_and_has_request_id() -> None:
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    poll_times: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-timeout-99"})
        poll_times.append(loop.time() - t0)
        return httpx.Response(202, json={"status": "pending", "progress": 10})

    with pytest.raises(ai.ProviderTimeoutError) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "slow video",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {"poll_interval": 4, "poll_timeout": 10}
                }
            ),
        )

    assert exc_info.value.is_retryable is False
    assert exc_info.value.request_id == "req-timeout-99"
    assert "req-timeout-99" in str(exc_info.value)
    assert poll_times == pytest.approx([0.0, 4.0, 8.0])
    assert loop.time() - t0 == pytest.approx(10.0)


async def test_video_create_plain_text_422_and_json_400_from_live_capture() -> (
    None
):
    probes = _load_video_fixture()["validation_probes"]

    def handler_422(req: httpx.Request) -> httpx.Response:
        resp = probes["edit_missing_video"]["response"]
        return httpx.Response(
            resp["status_code"],
            content=resp["body"].encode("utf-8"),
            headers={"content-type": "text/plain; charset=utf-8"},
        )

    with pytest.raises(ai.ProviderStatusError) as exc_422:
        await ai.ops.generate_video(_make_model(handler_422), "test")
    assert "missing field `video`" in str(exc_422.value)

    def handler_400(req: httpx.Request) -> httpx.Response:
        resp = probes["extend_bad_url"]["response"]
        return httpx.Response(resp["status_code"], json=resp["body"])

    with pytest.raises(ai.ProviderBadRequestError) as exc_400:
        await ai.ops.generate_video(_make_model(handler_400), "test")
    assert "Duration must be between 1 and 15 seconds" in str(exc_400.value)


# ---------------------------------------------------------------------------
# output.upload_url validation & redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://bucket.example/upload?sig=SECRET_TOKEN",
        "https://user:pass@bucket.example/upload?sig=SECRET_TOKEN",
        "https://@bucket.example/upload?sig=SECRET_TOKEN",
        "https://bucket.example/upload?sig=SECRET_TOKEN#frag",
        "https://bucket.example/upload?sig=SECRET_TOKEN#",
        "not-a-url-SECRET_TOKEN",
        "",
    ],
)
async def test_video_upload_url_validation_rejects_and_never_leaks(
    bad_url: str,
) -> None:
    called = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    with pytest.raises(ValueError) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={"xai": {"output": {"upload_url": bad_url}}}
            ),
        )

    assert not called
    assert "SECRET_TOKEN" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


async def test_video_upload_url_success_skips_download_and_redacts() -> None:
    signed_url = (
        "https://storage.example.com/presigned?X-Amz-Signature=TOPSECRET123"
    )
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
    ) as mock_dl:
        result = await ai.ops.generate_video(
            _make_model(
                _immediate_done_handler(captured, request_id="req-up-1")
            ),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={"xai": {"output": {"upload_url": signed_url}}}
            ),
        )

    assert captured[0][2] == {
        "model": "grok-imagine-video-1.5-lite",
        "prompt": "a fox",
        "output": {"upload_url": signed_url},
    }
    mock_dl.assert_not_called()
    assert result.value == []
    assert result.provider_metadata == {
        "xai": {
            "request_id": "req-up-1",
            "uploaded": True,
            "duration": 5,
            "cost_in_usd_ticks": 200000000,
            "progress": 100,
        }
    }
    assert result.provider_metadata is not None
    assert "TOPSECRET123" not in json.dumps(result.provider_metadata)
    assert "video_url" not in result.provider_metadata["xai"]


@pytest.mark.parametrize(
    "fail_stage", ["create_http", "poll_http", "poll_failed"]
)
async def test_video_upload_url_never_leaks_in_api_errors(
    fail_stage: str,
) -> None:
    signed_url = "https://storage.example.com/presigned?sig=TOPSECRET999"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            if fail_stage == "create_http":
                return httpx.Response(
                    400,
                    json={"error": f"Rejected upload_url {signed_url}"},
                )
            return httpx.Response(200, json={"request_id": "req-up-err"})
        if fail_stage == "poll_http":
            return httpx.Response(
                503,
                json={"error": f"Failed uploading to {signed_url}"},
            )
        return httpx.Response(
            200,
            json={
                "status": "failed",
                "error": {
                    "code": "upload_failed",
                    "message": f"PUT {signed_url} returned 403",
                },
            },
        )

    with pytest.raises(ai.ProviderAPIError) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {
                        "output": {"upload_url": signed_url},
                        "poll_interval": 1,
                        "poll_timeout": 3,
                    }
                }
            ),
        )

    err = exc_info.value
    assert "TOPSECRET999" not in str(err)
    assert "TOPSECRET999" not in repr(err.body)
    assert err.http_context is None
    assert err.__cause__ is None
    assert err.__context__ is None
    if fail_stage == "poll_http":
        assert isinstance(err, ai.ProviderServiceUnavailableError)
        assert err.is_retryable is False
        assert err.request_id == "req-up-err"
        assert "req-up-err" in str(err)
    elif fail_stage == "poll_failed":
        assert err.is_retryable is False
        assert err.request_id == "req-up-err"
        assert "req-up-err" in str(err)
    elif fail_stage == "create_http":
        assert isinstance(err, ai.ProviderBadRequestError)
        assert err.is_retryable is False


async def test_video_plain_image_to_video_and_unused_voice_ids_warning() -> (
    None
):
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(_immediate_done_handler(captured)),
            ai.ops.VideoPrompt(
                text="camera zooms in",
                image="https://example.com/start.png",
            ),
            params=ai.ops.VideoParams(
                provider_options={"xai": {"reference_voice_ids": ["eve"]}}
            ),
        )

    assert captured[0][2] == {
        "model": "grok-imagine-video-1.5-lite",
        "prompt": "camera zooms in",
        "image": {"url": "https://example.com/start.png"},
    }
    assert any(w.feature == "reference_voice_ids" for w in result.warnings)


async def test_video_legacy_reference_image_urls_and_statusless_done() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        captured.append((req.method, str(req.url), body))
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-r2v"})
        # Terminal payload without an explicit status field, only video.url.
        return httpx.Response(
            200,
            json={
                "video": {"url": "https://vidgen.x.ai/r2v.mp4", "duration": 2}
            },
        )

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ) as mock_dl:
        result = await ai.ops.generate_video(
            _make_model(handler),
            "combine refs",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {
                        "reference_image_urls": [
                            "https://example.com/r1.png",
                            "https://example.com/r2.png",
                        ]
                    }
                }
            ),
        )

    assert captured[0][2] == {
        "model": "grok-imagine-video-1.5-lite",
        "prompt": "combine refs",
        "reference_images": [
            {"url": "https://example.com/r1.png"},
            {"url": "https://example.com/r2.png"},
        ],
    }
    mock_dl.assert_called_once_with("https://vidgen.x.ai/r2v.mp4")
    assert len(result.value) == 1


async def test_video_upload_url_redacted_when_sibling_option_invalid() -> None:
    signed_url = "https://storage.example.com/put?sig=SIBLING_SECRET"

    with pytest.raises(ValueError) as exc_info:
        await ai.ops.generate_video(
            _make_model(lambda _: httpx.Response(500)),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {
                        "output": {"upload_url": signed_url},
                        "poll_interval": -5,
                    }
                }
            ),
        )

    assert "SIBLING_SECRET" not in str(exc_info.value)
    assert exc_info.value.__context__ is None


@pytest.mark.parametrize("kind", ["503", "connect", "timeout"])
async def test_video_poll_retries_transient_errors(kind: str) -> None:
    polls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal polls
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-flaky"})
        polls += 1
        if polls == 1:
            if kind == "503":
                return httpx.Response(503, text="upstream error")
            if kind == "connect":
                raise httpx.ConnectError("reset", request=req)
            raise httpx.ReadTimeout("single poll timeout", request=req)
        return httpx.Response(
            200,
            json={
                "status": "done",
                "video": {"url": "https://vidgen.x.ai/a.mp4"},
            },
        )

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {"poll_interval": 2, "poll_timeout": 10}
                }
            ),
        )

    assert polls == 2
    assert len(result.value) == 1


async def test_video_poll_persistent_retryable_error_stops_at_deadline() -> (
    None
):
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-down"})
        raise httpx.ConnectError("reset", request=req)

    with pytest.raises(ai.ProviderConnectionError) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {"poll_interval": 3, "poll_timeout": 7}
                }
            ),
        )

    err = exc_info.value
    assert err.request_id == "req-down"
    assert "req-down" in str(err)
    assert err.is_retryable is False
    assert loop.time() - t0 == pytest.approx(7.0)


async def test_video_poll_404_raises_not_found_not_model_not_found() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-404"})
        return httpx.Response(
            404, json={"code": "not-found", "error": "Request not found"}
        )

    with pytest.raises(ai.ProviderNotFoundError) as exc_info:
        await ai.ops.generate_video(_make_model(handler), "a fox")

    err = exc_info.value
    assert not isinstance(err, ai.ProviderModelNotFoundError)
    assert err.request_id == "req-404"
    assert "req-404" in str(err)
    assert err.is_retryable is False


async def test_video_poll_timeout_bounds_hanging_poll_request() -> None:
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    async def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-hang"})
        await asyncio.sleep(10)
        return httpx.Response(202, content=b"")

    with pytest.raises(ai.ProviderTimeoutError) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={"xai": {"poll_timeout": 2.5}}
            ),
        )

    err = exc_info.value
    assert err.request_id == "req-hang"
    assert str(err) == (
        "xAI video generation timed out after 2.5s (request_id=req-hang)"
    )
    assert err.is_retryable is False
    assert loop.time() - t0 == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [
        (404, ai.ProviderNotFoundError),
        (401, ai.ProviderAuthenticationError),
    ],
)
async def test_video_poll_non_retryable_status_stops_after_one_poll(
    status_code: int,
    expected_error: type[ai.ProviderAPIError],
) -> None:
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    poll_times: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-stop"})
        poll_times.append(loop.time() - t0)
        return httpx.Response(
            status_code,
            json={"code": "err", "error": "terminal poll failure"},
        )

    with pytest.raises(expected_error) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {"poll_interval": 2.0, "poll_timeout": 10.0}
                }
            ),
        )

    err = exc_info.value
    assert err.request_id == "req-stop"
    assert "req-stop" in str(err)
    assert err.is_retryable is False
    assert len(poll_times) == 1
    assert poll_times == [pytest.approx(0.0)]
    assert loop.time() - t0 == pytest.approx(0.0)


async def test_video_poll_429_honors_retry_after() -> None:
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    poll_times: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-429"})
        poll_times.append(loop.time() - t0)
        if len(poll_times) == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "4"},
                json={"error": "rate limit"},
            )
        return httpx.Response(
            200,
            json={
                "status": "done",
                "video": {"url": "https://vidgen.x.ai/429.mp4"},
            },
        )

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        result = await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {"poll_interval": 1.0, "poll_timeout": 10.0}
                }
            ),
        )

    assert len(result.value) == 1
    assert len(poll_times) == 2
    assert poll_times == [pytest.approx(0.0), pytest.approx(4.0)]


async def test_video_poll_503_until_deadline_raises_last_error() -> None:
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    poll_times: list[float] = []

    async def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-paid"})
        poll_times.append(loop.time() - t0)
        if len(poll_times) == 3:
            # Deliver the final 503 right as the deadline arrives so the
            # post-poll remaining <= 0 check runs with last_poll_err set.
            try:
                await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                return httpx.Response(503, text="upstream down")
        return httpx.Response(503, text="upstream down")

    with pytest.raises(ai.ProviderServiceUnavailableError) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {"poll_interval": 2.0, "poll_timeout": 5.0}
                }
            ),
        )

    err = exc_info.value
    assert err.request_id == "req-paid"
    assert "req-paid" in str(err)
    assert err.is_retryable is False
    assert len(poll_times) == 3
    assert poll_times == [
        pytest.approx(0.0),
        pytest.approx(2.0),
        pytest.approx(4.0),
    ]
    assert loop.time() - t0 == pytest.approx(5.0)


async def test_video_poll_503_then_pending_until_deadline_raises_timeout() -> (
    None
):
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    poll_times: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-reset"})
        poll_times.append(loop.time() - t0)
        if len(poll_times) == 1:
            return httpx.Response(503, text="upstream down")
        return httpx.Response(200, json={"status": "pending"})

    with pytest.raises(ai.ProviderTimeoutError) as exc_info:
        await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={
                    "xai": {"poll_interval": 2.0, "poll_timeout": 5.0}
                }
            ),
        )

    err = exc_info.value
    assert err.request_id == "req-reset"
    assert "req-reset" in str(err)
    assert err.is_retryable is False
    assert len(poll_times) == 3
    assert poll_times == [
        pytest.approx(0.0),
        pytest.approx(2.0),
        pytest.approx(4.0),
    ]
    assert loop.time() - t0 == pytest.approx(5.0)


@pytest.mark.parametrize(
    "poll_response",
    [
        httpx.Response(200, text="not-json"),
        httpx.Response(200, json=["unexpected-list"]),
        httpx.Response(200, json={"status": "expired"}),
        httpx.Response(
            200,
            json={
                "status": "failed",
                "error": {"code": "overloaded_error", "message": "busy"},
            },
        ),
        httpx.Response(
            200,
            json={"status": "done", "video": {"respect_moderation": False}},
        ),
        httpx.Response(200, json={"status": "done", "video": {}}),
    ],
)
async def test_video_post_create_errors_keep_request_id_and_non_retryable(
    poll_response: httpx.Response,
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-post-err"})
        return poll_response

    with pytest.raises(ai.ProviderAPIError) as exc_info:
        await ai.ops.generate_video(_make_model(handler), "a fox")

    err = exc_info.value
    assert err.request_id == "req-post-err"
    assert "req-post-err" in str(err)
    assert err.is_retryable is False


async def test_video_upload_url_omits_storage_error_and_no_req_id() -> None:
    secret = "https://storage.example.com/out.mp4?sig=STORAGE_SECRET"

    def done_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-st"})
        return httpx.Response(
            200,
            json={
                "status": "done",
                "video": {
                    "url": "",
                    "storage_error": f"PUT {secret} returned 403",
                },
            },
        )

    res = await ai.ops.generate_video(
        _make_model(done_handler),
        "a fox",
        params=ai.ops.VideoParams(
            provider_options={"xai": {"output": {"upload_url": secret}}}
        ),
    )
    assert res.provider_metadata is not None
    assert "storage_error" not in res.provider_metadata["xai"]
    assert "STORAGE_SECRET" not in json.dumps(res.provider_metadata)

    # Without output.upload_url, storage_error is kept.
    def plain_done_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"request_id": "req-st2"})
        return httpx.Response(
            200,
            json={
                "status": "done",
                "video": {
                    "url": "https://vidgen.x.ai/v.mp4",
                    "storage_error": "quota exceeded",
                },
            },
        )

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        plain = await ai.ops.generate_video(
            _make_model(plain_done_handler), "a fox"
        )
    assert plain.provider_metadata is not None
    assert plain.provider_metadata["xai"]["storage_error"] == "quota exceeded"

    # V14: missing request_id must not leak create response body.
    def no_id_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"echo": secret})

    with pytest.raises(ai.ProviderResponseError) as exc_info:
        await ai.ops.generate_video(
            _make_model(no_id_handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={"xai": {"output": {"upload_url": secret}}}
            ),
        )
    assert exc_info.value.body is None
    assert "STORAGE_SECRET" not in str(exc_info.value)


async def test_video_extra_options_and_public_url_fallback() -> None:
    captured: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            captured.append(json.loads(req.content))
            return httpx.Response(200, json={"request_id": "req-pub"})
        return httpx.Response(
            200,
            json={
                "status": "done",
                "video": {
                    "file_output": {
                        "file_id": "file-v1",
                        "public_url": "https://files.x.ai/pub.mp4",
                    }
                },
            },
        )

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ) as mock_dl:
        result = await ai.ops.generate_video(
            _make_model(handler),
            "a fox",
            params=ai.ops.VideoParams(
                provider_options={"xai": {"custom_flag": "yes"}}
            ),
        )

    assert captured[0]["custom_flag"] == "yes"
    mock_dl.assert_called_once_with("https://files.x.ai/pub.mp4")
    assert result.provider_metadata is not None
    assert (
        result.provider_metadata["xai"]["video_url"]
        == "https://files.x.ai/pub.mp4"
    )
    assert result.provider_metadata["xai"]["file_output"] == {
        "file_id": "file-v1",
        "public_url": "https://files.x.ai/pub.mp4",
    }


async def test_video_untyped_reference_only_triggers_r2v() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    with patch(
        "ai.models.core.helpers.files.download",
        new_callable=AsyncMock,
        return_value=(_MP4_BYTES, "video/mp4"),
    ):
        await ai.ops.generate_video(
            _make_model(_immediate_done_handler(captured)),
            ai.ops.VideoPrompt(
                text="subject walks",
                references=["https://example.com/subject-no-ext"],
            ),
        )

    assert captured[0][2] == {
        "model": "grok-imagine-video-1.5-lite",
        "prompt": "subject walks",
        "reference_images": [{"url": "https://example.com/subject-no-ext"}],
    }


@pytest.mark.parametrize(
    "bad_opts",
    [
        {"storage_options": {"filename": "a.mp4", "expires_after": 0}},
        {"storage_options": {"filename": "a.mp4", "expires_after": 2_592_001}},
        {
            "storage_options": {
                "filename": "a.mp4",
                "public_url": {"expires_after": 3_599},
            }
        },
        {
            "keyframes": [
                {
                    "image": {"url": "https://example.com/a.png"},
                    "timestamp_s": 1,
                }
            ]
        },
    ],
)
async def test_video_storage_options_and_keyframe_spelling_validation(
    bad_opts: dict[str, Any],
) -> None:
    called = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    with pytest.raises(ValueError):
        await ai.ops.generate_video(
            _make_model(handler, model_id="grok-imagine-video-1.5"),
            "a fox",
            params=ai.ops.VideoParams(provider_options={"xai": bad_opts}),
        )

    assert not called
