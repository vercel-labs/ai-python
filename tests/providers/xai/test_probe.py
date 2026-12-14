from __future__ import annotations

from typing import Any

import httpx2 as httpx
import pytest

import ai


def _model_with_mock(
    model_id: str = "grok-4.7",
    *,
    status_code: int = 200,
    body: Any = None,
    api_key: str | None = "xai-test-key",
    captured_urls: list[str] | None = None,
) -> ai.Model:
    def _handler(request: httpx.Request) -> httpx.Response:
        if captured_urls is not None:
            captured_urls.append(str(request.url))
        if isinstance(body, str):
            return httpx.Response(status_code, text=body)
        return httpx.Response(status_code, json=body or {})

    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key=api_key,
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    return ai.Model(id=model_id, provider=provider)


async def test_probe_200_succeeds() -> None:
    urls: list[str] = []
    model = _model_with_mock(
        "grok-4.7",
        status_code=200,
        body={"id": "grok-4.7", "object": "model"},
        captured_urls=urls,
    )

    await model.provider.probe(model)

    assert urls == ["https://xai.test/v1/models/grok-4.7"]


async def test_probe_quotes_model_id_in_path() -> None:
    urls: list[str] = []
    model = _model_with_mock("org/model", status_code=200, captured_urls=urls)

    await model.provider.probe(model)

    assert urls == ["https://xai.test/v1/models/org%2Fmodel"]


async def test_probe_404_raises_model_not_found() -> None:
    model = _model_with_mock(
        "grok-missing",
        status_code=404,
        body={"code": "not-found", "error": "The model does not exist"},
    )

    with pytest.raises(ai.ProviderModelNotFoundError) as exc_info:
        await model.provider.probe(model)

    assert exc_info.value.model_id == "grok-missing"
    assert exc_info.value.provider == "xai"
    assert "does not exist" in exc_info.value.message


async def test_probe_wrong_key_400_raises_authentication_error() -> None:
    model = _model_with_mock(
        "grok-4.7",
        status_code=400,
        body={
            "code": "invalid-argument",
            "error": (
                "Incorrect API key provided. You can obtain an API key "
                "from https://console.x.ai."
            ),
        },
    )

    with pytest.raises(ai.ProviderAuthenticationError) as exc_info:
        await model.provider.probe(model)

    assert exc_info.value.http_context is not None
    assert exc_info.value.http_context.status_code == 400
    assert exc_info.value.is_retryable is False


@pytest.mark.parametrize(
    ("status", "error_cls"),
    [
        (401, ai.ProviderAuthenticationError),
        (403, ai.ProviderPermissionDeniedError),
        (500, ai.ProviderInternalServerError),
    ],
)
async def test_probe_maps_error_statuses(
    status: int,
    error_cls: type[ai.ProviderAPIError],
) -> None:
    model = _model_with_mock(status_code=status, body={"error": "failed"})

    with pytest.raises(error_cls):
        await model.provider.probe(model)


@pytest.mark.parametrize("model_id", ["tts", "stt"])
async def test_probe_tts_and_stt_check_credentials_only(model_id: str) -> None:
    urls: list[str] = []
    model = _model_with_mock(
        model_id,
        status_code=200,
        body={"object": "list", "data": []},
        captured_urls=urls,
    )

    await model.provider.probe(model)

    assert urls == ["https://xai.test/v1/models"]


async def test_probe_no_api_key_raises_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    urls: list[str] = []
    model = _model_with_mock(api_key=None, captured_urls=urls)

    with pytest.raises(ai.ProviderNotConfiguredError):
        await model.provider.probe(model)

    assert urls == []


@pytest.mark.parametrize("auth_source", ["headers", "client_headers"])
async def test_probe_accepts_authorization_header_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    auth_source: str,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json={"id": "grok-4.7", "object": "model"})

    client_headers = (
        {"Authorization": "Bearer from-client"}
        if auth_source == "client_headers"
        else None
    )
    async with httpx.AsyncClient(
        headers=client_headers,
        transport=httpx.MockTransport(_handler),
    ) as http_client:
        provider = ai.get_provider(
            "xai",
            base_url="https://xai.test/v1",
            headers={"Authorization": "Bearer from-provider"}
            if auth_source == "headers"
            else None,
            client=http_client,
        )
        assert provider.is_configured() is True
        model = ai.Model(id="grok-4.7", provider=provider)
        await model.provider.probe(model)

    assert urls == ["https://xai.test/v1/models/grok-4.7"]
