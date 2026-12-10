from __future__ import annotations

import base64
import email.parser
import email.policy
import json
import pathlib
from typing import Any

import httpx2 as httpx
import pydantic
import pytest

import ai
from ai.models.core import helpers
from ai.providers.xai import XAIProvider
from ai.providers.xai import files as xai_files
from ai.types import messages

_FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def _make_provider(handler: Any) -> XAIProvider:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    assert isinstance(provider, XAIProvider)
    return provider


def _parse_multipart(
    request: httpx.Request,
) -> list[tuple[str, str | None, str | None, bytes]]:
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


async def test_files_upload_orders_expires_after_before_file() -> None:
    fixture = json.loads(
        (_FIXTURES / "files_responses.json").read_text(encoding="utf-8")
    )
    payload_bytes = fixture["content"]["body_text"].encode("utf-8")
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []
    captured_url: str = ""

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_url
        captured_url = str(request.url)
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(200, json=fixture["upload_txt"]["body"])

    provider = _make_provider(_handler)
    part = await provider.files.upload(
        payload_bytes,
        filename="probe_sample.txt",
        expires_after=3600,
    )

    assert captured_url == "https://xai.test/v1/files"
    assert [p[0] for p in captured_parts] == ["expires_after", "file"]
    assert captured_parts[0][3] == b"3600"
    assert captured_parts[1] == (
        "file",
        "probe_sample.txt",
        "text/plain",
        payload_bytes,
    )

    assert isinstance(part, messages.FilePart)
    assert part.data == payload_bytes
    assert part.media_type == "text/plain"
    assert part.filename == "probe_sample.txt"
    assert part.provider_metadata is not None
    assert (
        part.provider_metadata["xai"]["file_id"]
        == "file_b4c0baae-05b6-4457-8285-6e622264ddc6"
    )
    assert part.provider_metadata["xai"]["bytes"] == 59
    assert part.provider_metadata["xai"]["expires_at"] == 1796887810


async def test_files_upload_file_part_preserves_data_and_other_metadata() -> (
    None
):
    raw_pdf = b"%PDF-1.4\nhello"
    b64_pdf = base64.b64encode(raw_pdf).decode("ascii")
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(
            200,
            json={
                "id": "file_pdf_123",
                "filename": "doc.pdf",
                "bytes": len(raw_pdf),
                "created_at": 1796884211,
                "expires_at": None,
                "purpose": "",
            },
        )

    provider = _make_provider(_handler)
    source = messages.FilePart(
        data=b64_pdf,
        media_type="application/pdf",
        filename="doc.pdf",
        provider_metadata={"other_provider": {"ref": "abc"}},
    )
    uploaded = await provider.files.upload(source)

    assert captured_parts == [("file", "doc.pdf", "application/pdf", raw_pdf)]
    assert uploaded.data == b64_pdf
    assert uploaded.media_type == "application/pdf"
    assert uploaded.filename == "doc.pdf"
    assert uploaded.provider_metadata is not None
    assert uploaded.provider_metadata["other_provider"] == {"ref": "abc"}
    assert uploaded.provider_metadata["xai"]["file_id"] == "file_pdf_123"


async def test_files_get_download_and_delete_by_id_and_file_part() -> None:
    fixture = json.loads(
        (_FIXTURES / "files_responses.json").read_text(encoding="utf-8")
    )
    file_id = fixture["get"]["body"]["id"]
    content_bytes = fixture["content"]["body_text"].encode("utf-8")
    calls: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "GET" and request.url.path.endswith("/content"):
            return httpx.Response(
                200,
                content=content_bytes,
                headers={"content-type": "application/octet-stream"},
            )
        if request.method == "GET":
            return httpx.Response(200, json=fixture["get"]["body"])
        if request.method == "DELETE":
            return httpx.Response(200, json=fixture["delete"]["body"])
        return httpx.Response(404)

    provider = _make_provider(_handler)
    part = messages.FilePart(
        data=content_bytes,
        media_type="text/plain",
        filename="probe_sample.txt",
        provider_metadata={"xai": {"file_id": file_id}},
    )

    meta = await provider.files.get(file_id)
    assert isinstance(meta, xai_files.XAIFile)
    assert meta.id == file_id
    assert meta.filename == "probe_sample.txt"
    assert meta.bytes == 59
    assert meta.created_at == 1796884210
    assert meta.expires_at == 1796887810
    field_name = "filename"
    with pytest.raises(pydantic.ValidationError, match="frozen_instance"):
        setattr(meta, field_name, "other.txt")

    meta_from_part = await provider.files.get(part)
    assert meta_from_part == meta

    downloaded = await provider.files.download(part)
    assert downloaded == content_bytes

    deleted = await provider.files.delete(part)
    assert deleted is True

    assert calls == [
        ("GET", f"https://xai.test/v1/files/{file_id}"),
        ("GET", f"https://xai.test/v1/files/{file_id}"),
        ("GET", f"https://xai.test/v1/files/{file_id}/content"),
        ("DELETE", f"https://xai.test/v1/files/{file_id}"),
    ]


async def test_files_encodes_file_id_segment_and_omits_list() -> None:
    seen_paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.raw_path.decode("ascii"))
        return httpx.Response(200, json={"id": "a/b", "deleted": True})

    provider = _make_provider(_handler)
    assert not hasattr(provider.files, "list")

    deleted = await provider.files.delete("a/b")
    assert deleted is True
    assert seen_paths == ["/v1/files/a%2Fb"]


async def test_files_credential_guard_blocks_before_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler)
    ) as http_client:
        provider = ai.get_provider("xai", client=http_client)
        assert isinstance(provider, XAIProvider)

        with pytest.raises(ai.ProviderNotConfiguredError):
            await provider.files.upload(b"hi", filename="a.txt")
        with pytest.raises(ai.ProviderNotConfiguredError):
            await provider.files.get("file_1")
        with pytest.raises(ai.ProviderNotConfiguredError):
            await provider.files.download("file_1")
        with pytest.raises(ai.ProviderNotConfiguredError):
            await provider.files.delete("file_1")

    assert requests == []


async def test_files_validation_errors() -> None:
    provider = _make_provider(lambda _: httpx.Response(500))

    with pytest.raises(ValueError, match="non-empty"):
        await provider.files.get("   ")

    part_without_id = messages.FilePart(data=b"abc", media_type="text/plain")
    with pytest.raises(ValueError, match="file_id"):
        await provider.files.delete(part_without_id)

    with pytest.raises(TypeError, match="expires_after"):
        await provider.files.upload(
            b"abc", filename="a.txt", expires_after=True
        )


async def test_files_reupload_replaces_stale_xai_metadata() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"id": "file-2", "bytes": 3, "filename": "server.txt"},
        )

    provider = _make_provider(_handler)
    first = messages.FilePart(
        data=b"abc",
        media_type="text/plain",
        filename="local.txt",
        provider_metadata={
            "other": {"k": "v"},
            "xai": {
                "file_id": "file-1",
                "bytes": 3,
                "expires_at": 1000,
                "status": "processed",
            },
        },
    )

    second = await provider.files.upload(first)

    assert second.filename == "server.txt"
    assert second.provider_metadata == {
        "other": {"k": "v"},
        "xai": {"file_id": "file-2", "bytes": 3},
    }


async def test_files_upload_url_keeps_user_media_type_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_parts: list[tuple[str, str | None, str | None, bytes]] = []

    async def _fake_download(url: str, **_: Any) -> tuple[bytes, str | None]:
        return b"a,b\n1,2\n", "application/pdf"

    monkeypatch.setattr(helpers.files, "download", _fake_download)

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_parts.extend(_parse_multipart(request))
        return httpx.Response(200, json={"id": "file-url"})

    provider = _make_provider(_handler)
    part = messages.FilePart(
        data="https://example.com/data",
        media_type="text/csv",
    )
    uploaded = await provider.files.upload(part)
    assert uploaded.media_type == "text/csv"
    assert captured_parts[-1][2] == "text/csv"

    untyped = messages.FilePart(data="https://example.com/doc", media_type="")
    uploaded_untyped = await provider.files.upload(untyped)
    assert uploaded_untyped.media_type == "application/pdf"


async def test_files_delete_missing_or_non_bool_flag_raises() -> None:
    provider = _make_provider(
        lambda _: httpx.Response(200, json={"id": "file-1", "deleted": "yes"})
    )
    with pytest.raises(ai.ProviderResponseError, match="deleted"):
        await provider.files.delete("file-1")
