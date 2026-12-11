from __future__ import annotations

import pickle
from typing import cast

import httpx2 as httpx
import pydantic
import pytest

import ai
from ai.providers import xai
from ai.providers.xai import (
    XAIParams,
    XAIProvider,
    XAIResponsesProtocol,
    tools,
)


def test_get_provider_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    provider = ai.get_provider("xai")

    assert isinstance(provider, XAIProvider)
    assert repr(provider) == "xai"
    assert provider.name == "xai"
    assert provider.base_url == "https://api.x.ai/v1"
    assert provider.api_key_env == "XAI_API_KEY"
    assert provider.base_url_env == "XAI_BASE_URL"
    assert isinstance(provider.protocol, XAIResponsesProtocol)
    assert provider.tools is tools
    assert provider.is_configured() is False


def test_base_url_reads_env_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_BASE_URL", "https://proxy.xai.test/v1")

    from_env = ai.get_provider("xai")
    assert from_env.base_url == "https://proxy.xai.test/v1"

    from_provider_env = ai.get_provider(
        "xai",
        env={"XAI_BASE_URL": "https://per-provider.xai.test/v1"},
    )
    assert from_provider_env.base_url == "https://per-provider.xai.test/v1"

    explicit = ai.get_provider("xai", base_url="https://explicit.xai.test/v1")
    assert explicit.base_url == "https://explicit.xai.test/v1"
    assert explicit.base_url_env is None


def test_api_key_resolution_and_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    assert ai.get_provider("xai").is_configured() is False

    monkeypatch.setenv("XAI_API_KEY", "xai-from-env")
    env_provider = ai.get_provider("xai")
    assert env_provider.api_key == "xai-from-env"
    assert env_provider.is_configured() is True

    explicit = ai.get_provider("xai", api_key="xai-explicit")
    assert explicit.api_key == "xai-explicit"
    assert explicit.is_configured() is True


async def test_is_configured_matches_authorization_headers_and_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    assert (
        ai.get_provider("xai", headers={"X-Other": "1"}).is_configured()
        is False
    )
    assert (
        ai.get_provider(
            "xai", headers={"authorization": "Bearer hdr-token"}
        ).is_configured()
        is True
    )

    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer client-token"},
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
    ) as auth_client:
        assert (
            ai.get_provider("xai", client=auth_client).is_configured() is True
        )

    async with httpx.AsyncClient(
        headers={"X-Other": "1"},
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
    ) as plain_client:
        assert (
            ai.get_provider("xai", client=plain_client).is_configured() is False
        )


async def test_aclose_closes_owned_client_only() -> None:
    owned_provider = XAIProvider(api_key_value="xai-test")
    first_client = owned_provider.client
    assert not first_client._http.is_closed

    await owned_provider.aclose()

    assert first_client._http.is_closed
    second_client = owned_provider.client
    assert second_client is not first_client
    await owned_provider.aclose()

    user_http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={}))
    )
    borrowed_provider = ai.get_provider(
        "xai", api_key="xai-test", client=user_http
    )
    _ = borrowed_provider.client
    await borrowed_provider.aclose()
    assert not user_http.is_closed
    await user_http.aclose()


async def test_list_models_gets_models_with_headers_and_sorts_ids() -> None:
    captured_urls: list[str] = []
    captured_headers: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "grok-4.7"},
                    {"id": "grok-4.3"},
                ],
            },
        )

    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        headers={"X-Custom": "1"},
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )

    try:
        ids = await provider.list_models()
    finally:
        await provider.aclose()

    assert captured_urls == ["https://xai.test/v1/models"]
    assert captured_headers["authorization"] == "Bearer xai-test"
    assert captured_headers["x-custom"] == "1"
    assert "ai-python" not in captured_headers.get("user-agent", "")
    assert ids == ["grok-4.3", "grok-4.7"]


async def test_list_models_404_stays_generic_not_found() -> None:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    404, json={"code": "not-found", "error": "missing"}
                )
            )
        ),
    )

    try:
        with pytest.raises(ai.ProviderNotFoundError) as exc_info:
            await provider.list_models()
    finally:
        await provider.aclose()

    assert not isinstance(exc_info.value, ai.ProviderModelNotFoundError)


async def test_list_models_rejects_malformed_body() -> None:
    provider = ai.get_provider(
        "xai",
        base_url="https://xai.test/v1",
        api_key="xai-test",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, content=b"not json")
            )
        ),
    )

    try:
        with pytest.raises(ai.ProviderResponseError):
            await provider.list_models()
    finally:
        await provider.aclose()


async def test_credential_guard_blocks_all_operations_before_http(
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
        model = ai.Model(id="grok-4.7", provider=provider)

        with pytest.raises(ai.ProviderNotConfiguredError) as exc_info:
            provider.stream(model, [ai.user_message("hi")])
        assert exc_info.value.provider == "xai"

        with pytest.raises(ai.ProviderNotConfiguredError):
            provider.stream(
                model,
                [ai.user_message("hi")],
                params=ai.InferenceRequestParams(
                    extra_headers={"X-Other": "1", "Authorization": ai.UNSET}
                ),
            )

        with pytest.raises(ai.ProviderNotConfiguredError):
            await ai.ops.generate_image(model, "a fox")

        with pytest.raises(ai.ProviderNotConfiguredError):
            await ai.ops.generate_video(model, "a fox runs")

        with pytest.raises(ai.ProviderNotConfiguredError):
            await ai.ops.generate_audio(model, "hello")

        with pytest.raises(ai.ProviderNotConfiguredError):
            await ai.ops.transcribe(model, b"audio-bytes")

    assert requests == []


@pytest.mark.parametrize("auth_source", ["api_key", "headers", "extra_headers"])
async def test_credential_guard_allows_configured_auth(
    monkeypatch: pytest.MonkeyPatch,
    auth_source: str,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    ) as http_client:
        provider = ai.get_provider(
            "xai",
            api_key="xai-key" if auth_source == "api_key" else None,
            headers={"authorization": "Bearer hdr-key"}
            if auth_source == "headers"
            else None,
            client=http_client,
        )
        model = ai.Model(id="grok-4.7", provider=provider)
        params = (
            ai.InferenceRequestParams(
                extra_headers={"Authorization": "Bearer extra-key"}
            )
            if auth_source == "extra_headers"
            else None
        )

        with pytest.raises(ai.ProviderInternalServerError):
            async for _ in provider.stream(
                model, [ai.user_message("hi")], params=params
            ):
                pass

        if auth_source in {"api_key", "headers"}:
            with pytest.raises(ai.ProviderInternalServerError):
                await ai.ops.generate_image(model, "a fox")
            with pytest.raises(ai.ProviderInternalServerError):
                await ai.ops.generate_video(model, "a fox")
            with pytest.raises(ai.ProviderInternalServerError):
                await ai.ops.generate_audio(model, "hello")
            with pytest.raises(ai.ProviderInternalServerError):
                await ai.ops.transcribe(model, b"audio")


def test_provider_is_frozen_hashable_serializable_and_pickleable() -> None:
    provider_a = ai.get_provider(
        "xai",
        base_url="https://custom.xai.test/v1",
        api_key="xai-key",
        headers={"A": "1", "B": "2"},
        env={"XAI_CUSTOM": "yes"},
    )
    provider_b = ai.get_provider(
        "xai",
        base_url="https://custom.xai.test/v1",
        api_key="xai-key",
        headers={"B": "2", "A": "1"},
        env={"XAI_CUSTOM": "yes"},
    )

    assert provider_a == provider_b
    assert hash(provider_a) == hash(provider_b)

    field_name = "name"
    with pytest.raises(pydantic.ValidationError, match="frozen_instance"):
        setattr(provider_a, field_name, "other")

    with pytest.raises(TypeError):
        cast("dict[str, str]", provider_a.headers)["A"] = "3"

    model = ai.Model(id="grok-4.7", provider=provider_a)

    from_json = ai.Model.model_validate_json(model.model_dump_json())
    assert isinstance(from_json.provider, XAIProvider)
    assert isinstance(from_json.provider.protocol, XAIResponsesProtocol)
    assert from_json == model
    assert hash(from_json) == hash(model)

    from_pickle = pickle.loads(pickle.dumps(model))
    assert isinstance(from_pickle.provider, XAIProvider)
    assert from_pickle == model
    assert hash(from_pickle) == hash(model)


def test_xai_params_dataclass_and_registration() -> None:
    default = XAIParams()
    assert default.store is None
    assert default.max_turns is None
    assert not hasattr(default, "previous_response_id")
    assert not hasattr(default, "user")

    custom = xai.XAIParams(
        store=False,
        max_turns=3,
    )
    req = ai.InferenceRequestParams().with_provider_params(custom)
    assert req.provider_params is not None
    assert req.provider_params[XAIParams] == custom
