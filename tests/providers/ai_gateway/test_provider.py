from __future__ import annotations

import sys
from collections.abc import Callable
from types import ModuleType
from typing import cast

import httpx2 as httpx
import pytest

import ai
from ai.providers.ai_gateway.client import GatewayClient, errors

from .conftest import SSE_HEADERS


def test_url_rewrites_version_segment() -> None:
    client = GatewayClient(base_url="https://gw.test/v4/ai")
    assert (
        client.url("language-model") == "https://gw.test/v4/ai/language-model"
    )
    assert (
        client.url("language-model", spec_version="3")
        == "https://gw.test/v3/ai/language-model"
    )


def test_url_leaves_unversioned_base_untouched() -> None:
    client = GatewayClient(base_url="https://gw.test/custom")
    assert (
        client.url("language-model", spec_version="4")
        == "https://gw.test/custom/language-model"
    )


def _set_oidc_token(
    monkeypatch: pytest.MonkeyPatch,
    get_token: Callable[[], str],
) -> None:
    oidc = ModuleType("vercel.oidc")
    setattr(oidc, "get_vercel_oidc_token", get_token)  # noqa: B010
    monkeypatch.setitem(sys.modules, "vercel.oidc", oidc)


def _fail_oidc_token_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail() -> str:
        pytest.fail("OIDC token should not be fetched when an API key is set")

    _set_oidc_token(monkeypatch, _fail)


async def test_list_models_gets_config_with_gateway_headers_and_sorts_ids() -> (
    None
):
    captured_urls: list[str] = []
    captured_headers: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "models": [
                    {"id": "openai/gpt-z"},
                    {"id": "anthropic/claude-a"},
                ]
            },
        )

    provider = ai.get_provider(
        "vercel",
        base_url="https://gateway.test/v3/ai",
        api_key="sk-test",
        headers={"X-Custom-Header": "example"},
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )

    try:
        ids = await provider.list_models()
    finally:
        await provider.aclose()

    assert captured_urls == ["https://gateway.test/v3/ai/config"]
    assert captured_headers["authorization"] == "Bearer sk-test"
    assert captured_headers["ai-gateway-protocol-version"] == "0.0.1"
    assert captured_headers["x-custom-header"] == "example"
    assert ids == ["anthropic/claude-a", "openai/gpt-z"]


async def test_list_models_remaps_gateway_errors() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {"message": "bad key", "type": "authentication_error"}
            },
        )

    provider = ai.get_provider(
        "vercel",
        base_url="https://gateway.test/v3/ai",
        api_key="sk-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )

    try:
        with pytest.raises(ai.ProviderAuthenticationError) as exc_info:
            await provider.list_models()
    finally:
        await provider.aclose()

    assert isinstance(
        exc_info.value.__cause__, errors.GatewayAuthenticationError
    )


async def test_list_models_uses_oidc_on_vercel_when_no_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("VERCEL", "1")
    _set_oidc_token(monkeypatch, lambda: "oidc-test-token")
    captured_headers: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={"models": [{"id": "anthropic/claude-a"}]},
        )

    provider = ai.get_provider(
        "vercel",
        base_url="https://gateway.test/v3/ai",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )

    try:
        ids = await provider.list_models()
    finally:
        await provider.aclose()

    assert ids == ["anthropic/claude-a"]
    assert captured_headers["authorization"] == "Bearer oidc-test-token"
    assert captured_headers["ai-gateway-auth-method"] == "oidc"


async def test_list_models_uses_oidc_token_env_without_vercel_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("VERCEL_OIDC_TOKEN", "pulled-oidc-token")
    _set_oidc_token(monkeypatch, lambda: "pulled-oidc-token")
    captured_headers: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(200, json={"models": []})

    provider = ai.get_provider(
        "vercel",
        base_url="https://gateway.test/v3/ai",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )

    try:
        await provider.list_models()
    finally:
        await provider.aclose()

    assert captured_headers["authorization"] == "Bearer pulled-oidc-token"
    assert captured_headers["ai-gateway-auth-method"] == "oidc"


async def test_oidc_expected_without_vercel_extra_raises_installation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("VERCEL", "1")
    # a None entry in sys.modules makes the import raise ModuleNotFoundError
    monkeypatch.setitem(sys.modules, "vercel.oidc", cast("ModuleType", None))

    def _handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("Gateway should not be called without the OIDC helper")

    provider = ai.get_provider(
        "vercel",
        base_url="https://gateway.test/v3/ai",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )

    try:
        with pytest.raises(ai.InstallationError) as exc_info:
            await provider.list_models()
    finally:
        await provider.aclose()

    assert "AI Gateway OIDC authentication requires" in str(exc_info.value)
    assert "ai[vercel]" in str(exc_info.value)
    assert "AI_GATEWAY_API_KEY" in str(exc_info.value)


async def test_api_key_env_takes_precedence_over_oidc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "env-test-key")
    monkeypatch.setenv("VERCEL", "1")
    _fail_oidc_token_fetch(monkeypatch)
    captured_headers: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(200, json={"models": []})

    provider = ai.get_provider(
        "vercel",
        base_url="https://gateway.test/v3/ai",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )

    try:
        await provider.list_models()
    finally:
        await provider.aclose()

    assert captured_headers["authorization"] == "Bearer env-test-key"
    assert captured_headers["ai-gateway-auth-method"] == "api-key"


async def test_explicit_api_key_takes_precedence_over_oidc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "env-test-key")
    monkeypatch.setenv("VERCEL", "1")
    _fail_oidc_token_fetch(monkeypatch)
    captured_headers: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(200, json={"models": []})

    provider = ai.get_provider(
        "vercel",
        base_url="https://gateway.test/v3/ai",
        api_key="explicit-test-key",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )

    try:
        await provider.list_models()
    finally:
        await provider.aclose()

    assert captured_headers["authorization"] == "Bearer explicit-test-key"
    assert captured_headers["ai-gateway-auth-method"] == "api-key"


async def test_is_configured_on_vercel_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("VERCEL", "1")

    provider = ai.get_provider("vercel")
    try:
        assert provider.is_configured() is True
    finally:
        await provider.aclose()


@pytest.mark.parametrize("operation", ["stream", "generate"])
@pytest.mark.parametrize(
    "auth", ["client", "base_url", "headers", "oidc", "vercel"]
)
async def test_stream_preserves_custom_auth_sources(
    monkeypatch: pytest.MonkeyPatch, operation: str, auth: str
) -> None:
    for name in ("AI_GATEWAY_API_KEY", "VERCEL", "VERCEL_OIDC_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    requests: list[httpx.Request] = []

    async def send(
        self: httpx.AsyncClient, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers=SSE_HEADERS,
            request=request,
            text='data: {"type":"finish","finishReason":"stop"}\n\n',
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    if auth == "oidc":
        monkeypatch.setenv("VERCEL_OIDC_TOKEN", "token")
    if auth == "vercel":
        monkeypatch.setenv("VERCEL", "1")
    _set_oidc_token(monkeypatch, lambda: "oidc-token")
    async with httpx.AsyncClient() as client:
        provider = ai.get_provider(
            "vercel",
            client=client if auth == "client" else None,
            base_url="https://custom.test" if auth == "base_url" else None,
            headers={"Authorization": "Bearer header-token"}
            if auth == "headers"
            else None,
        )
        model = ai.Model(id="test-model", provider=provider)
        try:
            if operation == "generate":
                await ai.generate(model, [ai.user_message("Hi")])
            else:
                async with ai.stream(model, [ai.user_message("Hi")]) as stream:
                    async for _ in stream:
                        pass
        finally:
            await provider.aclose()
    assert len(requests) == 1
    if auth in {"oidc", "vercel"}:
        assert requests[0].headers["Authorization"] == "Bearer oidc-token"
    if auth == "headers":
        assert requests[0].headers["Authorization"] == "Bearer header-token"
