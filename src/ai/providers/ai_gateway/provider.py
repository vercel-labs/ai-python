"""AI Gateway provider.

Defines the callable :data:`ai_gateway` provider.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, cast

import pydantic

from ... import errors as ai_errors
from .. import _optional, base
from . import client as gateway_client
from . import errors
from . import protocol as protocol_module
from .client import errors as client_errors

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence
    from types import ModuleType

    import httpx2 as httpx
    import modelsdotdev

    from ...models.core import model as model_
    from ...models.core import params as params_
    from ...types import events
    from ...types import messages as messages_
    from ...types import tools as tools_

_BASE_URL = "https://ai-gateway.vercel.sh/v4/ai"
_API_KEY_ENV = "AI_GATEWAY_API_KEY"
_VERCEL_ENV = "VERCEL"
_OIDC_TOKEN_ENV = "VERCEL_OIDC_TOKEN"


class _VercelOidc(Protocol):
    def get_vercel_oidc_token(self) -> str: ...


def _get_vercel_oidc_token() -> str:
    try:
        oidc = cast(
            "_VercelOidc",
            _optional.import_optional_sdk(
                "vercel.oidc",
                provider="AI Gateway OIDC",
                extra="vercel",
            ),
        )
    except ai_errors.InstallationError as exc:
        raise ai_errors.InstallationError(
            "AI Gateway OIDC authentication requires the optional "
            "`vercel-oidc` package. Install it with `pip install "
            '"ai[vercel]"` or '
            '`uv add "ai[vercel]"`, or set `AI_GATEWAY_API_KEY` to use '
            "API key authentication."
        ) from exc
    return oidc.get_vercel_oidc_token()


class GatewayProvider(base.Provider[gateway_client.GatewayClient]):
    """Provider configuration for the Vercel AI Gateway."""

    handles: ClassVar[tuple[str, ...]] = ("vercel", "@ai-sdk/gateway")

    provider_class_id: Literal["gateway"] = "gateway"
    name: Literal["ai-gateway"] = "ai-gateway"
    default_base_url: str = _BASE_URL
    api_key_env: str | None = _API_KEY_ENV

    _http_client: httpx.AsyncClient | None = pydantic.PrivateAttr(default=None)

    def _set_http_client(self, client: httpx.AsyncClient | None) -> None:
        self._http_client = client

    @property
    def client(self) -> gateway_client.GatewayClient:
        if self._client is None:
            self._set_client(
                gateway_client.GatewayClient(
                    base_url=self.base_url,
                    headers=self.headers,
                    client=self._http_client,
                )
            )
        client = super().client
        # only auth is refreshed per access: OIDC tokens rotate
        client.auth_token, client.auth_method = self._gateway_auth()
        return client

    def default_protocol(
        self,
    ) -> base.ProviderProtocol[gateway_client.GatewayClient]:
        """Return the default Gateway protocol."""
        return protocol_module.GatewayV4Protocol()

    def _gateway_auth(
        self,
    ) -> tuple[str | None, gateway_client.AuthMethod | None]:
        api_key = self.api_key
        if api_key:
            return api_key, "api-key"
        if self._config_value(_VERCEL_ENV) == "1" or self._config_value(
            _OIDC_TOKEN_ENV
        ):
            return _get_vercel_oidc_token(), "oidc"
        return None, None

    def is_configured(self) -> bool:
        """Return ``True`` when Gateway auth can be attempted."""
        # must accept exactly the cases _gateway_auth() produces a token for
        return (
            bool(self.api_key)
            or self._config_value(_VERCEL_ENV) == "1"
            or bool(self._config_value(_OIDC_TOKEN_ENV))
        )

    async def aclose(self) -> None:
        """Close the provider-owned Gateway client, if any."""
        if self._client is not None:
            await self._client.aclose()

    def stream(
        self,
        model: model_.Model,
        messages: list[messages_.Message],
        *,
        tools: Sequence[tools_.Tool] | None = None,
        output_type: type[pydantic.BaseModel] | None = None,
        params: params_.InferenceRequestParams | None = None,
    ) -> AsyncGenerator[events.Event]:
        """Stream via the AI Gateway protocol."""
        # Custom transports, endpoints, or headers can supply their own auth.
        if (
            not self.is_configured()
            and self._http_client is None
            and self.base_url == _BASE_URL
            and not self.headers
            and not getattr(params, "extra_headers", None)
        ):
            raise ai_errors.ProviderNotConfiguredError(
                f"provider {self.name!r} is not configured",
                provider=self.name,
            )
        return super().stream(
            model,
            messages,
            tools=tools,
            output_type=output_type,
            params=params,
        )

    @classmethod
    def from_modelsdev_provider(
        cls,
        provider: modelsdotdev.Provider,
        *,
        model_provider_config: modelsdotdev.ModelProviderConfig | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        env: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        protocol: base.ProviderProtocol[Any] | None = None,
    ) -> base.Provider[gateway_client.GatewayClient]:
        provider_instance = cls(
            default_base_url=base_url or _BASE_URL,
            protocol_override=protocol,
            api_key_value=api_key,
            headers=dict(headers or {}),
            env=dict(env or {}),
        )
        provider_instance._set_http_client(client)
        return provider_instance

    @property
    def tools(self) -> ModuleType:
        """Gateway-native built-in tool factories.

        Convenience accessor: ``ai_gateway.tools.perplexity_search(...)``.
        These tools are executed server-side by the gateway and work
        with any gateway-routed model.
        """
        from . import tools as tools_module  # noqa: PLC0415

        return tools_module

    async def list_models(self) -> list[str]:
        """List available model IDs from the AI Gateway."""
        try:
            return await self.client.list_model_ids()
        except client_errors.GatewayError as exc:
            raise errors.map_error(exc) from exc

    async def probe(self, model: model_.Model) -> None:
        """Raise unless gateway credentials are valid and the model exists."""
        if not self.is_configured():
            raise ai_errors.ProviderNotConfiguredError(
                f"provider {self.name!r} is not configured",
                provider=self.name,
            )

        try:
            await self.client.probe_model(model.id)
        except client_errors.GatewayError as exc:
            raise errors.map_error(exc) from exc


__all__ = ["GatewayProvider"]
