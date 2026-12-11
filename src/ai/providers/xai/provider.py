"""xAI provider."""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import pydantic

from ... import errors as ai_errors
from .. import base
from . import client as client_module
from . import protocol as protocol_module
from . import tools as tools_module

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from types import ModuleType

    import httpx2 as httpx
    import modelsdotdev

    from ...models.core import model as model_
    from ...models.core import params as params_
    from ...ops import audio as audio_
    from ...ops import images as images_
    from ...ops import items, transcriptions
    from ...ops import videos as videos_
    from ...types import events
    from ...types import messages as messages_
    from ...types import tools as tools_

_BASE_URL = "https://api.x.ai/v1"
_BASE_URL_ENV = "XAI_BASE_URL"
_API_KEY_ENV = "XAI_API_KEY"
_NON_LISTED_PROBE_MODELS = frozenset({"tts", "stt"})


def _has_authorization_header(
    *header_sets: Mapping[str, Any] | None,
) -> bool:
    return any(
        key.lower() == "authorization" and isinstance(value, str)
        for headers in header_sets
        if headers is not None
        for key, value in headers.items()
    )


class XAIProvider(base.Provider[client_module.XAIClient]):
    """Provider configuration for the xAI API.

    ``client`` may be an ``httpx2.AsyncClient`` to send requests through.
    Provider-created HTTP clients are closed by :meth:`aclose`; user-supplied
    clients remain owned by the caller.
    """

    handles: ClassVar[tuple[str, ...]] = ("xai", "@ai-sdk/xai")

    provider_class_id: Literal["xai"] = "xai"
    name: str = "xai"
    default_base_url: str = _BASE_URL
    api_key_env: str | None = _API_KEY_ENV
    base_url_env: str | None = _BASE_URL_ENV

    _http_client: httpx.AsyncClient | None = pydantic.PrivateAttr(default=None)

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        **data: Any,
    ) -> None:
        super().__init__(**data)
        self._http_client = client

    @property
    def client(self) -> client_module.XAIClient:
        """Lazily-created HTTP client for xAI API requests."""
        if self._client is None:
            self._set_client(
                client_module.XAIClient(
                    base_url=self.base_url,
                    api_key=self.api_key,
                    headers=self.headers,
                    client=self._http_client,
                    provider=self.name,
                )
            )
        return super().client

    def default_protocol(
        self,
    ) -> base.ProviderProtocol[client_module.XAIClient]:
        """Return the default xAI Responses protocol."""
        return protocol_module.XAIResponsesProtocol()

    async def aclose(self) -> None:
        """Close the provider-owned HTTP client, if any."""
        if self._client is not None:
            client, self._client = self._client, None
            await client.aclose()

    def is_configured(self) -> bool:
        """Return ``True`` when a key or ``Authorization`` header is set."""
        has_auth = bool(self.api_key) or _has_authorization_header(
            self.headers,
            self._http_client.headers
            if self._http_client is not None
            else None,
        )
        return has_auth and all(
            self._config_value(env) for env in self.config_envs
        )

    def _require_credentials(
        self,
        *,
        extra_headers: Mapping[str, Any] | None = None,
    ) -> None:
        if self.is_configured() or _has_authorization_header(extra_headers):
            return
        raise ai_errors.ProviderNotConfiguredError(
            f"provider {self.name!r} is not configured",
            provider=self.name,
        )

    def stream(
        self,
        model: model_.Model,
        messages: list[messages_.Message],
        *,
        tools: Sequence[tools_.Tool] | None = None,
        output_type: type[pydantic.BaseModel] | None = None,
        params: params_.InferenceRequestParams | None = None,
    ) -> AsyncGenerator[events.Event]:
        """Stream a language-model response via the xAI protocol."""
        self._require_credentials(
            extra_headers=getattr(params, "extra_headers", None)
        )
        return super().stream(
            model,
            messages,
            tools=tools,
            output_type=output_type,
            params=params,
        )

    async def generate_image(
        self,
        model: model_.Model,
        prompt: images_.ImagePrompt,
        *,
        params: images_.ImageParams,
    ) -> items.Item[list[messages_.FilePart]]:
        """Generate or edit images via the xAI protocol."""
        self._require_credentials()
        return await super().generate_image(model, prompt, params=params)

    async def generate_video(
        self,
        model: model_.Model,
        prompt: videos_.VideoPrompt,
        *,
        params: videos_.VideoParams,
    ) -> items.Item[list[messages_.FilePart]]:
        """Generate, edit, or extend videos via the xAI protocol."""
        self._require_credentials()
        return await super().generate_video(model, prompt, params=params)

    async def generate_audio(
        self,
        model: model_.Model,
        prompt: audio_.AudioPrompt,
        *,
        params: audio_.AudioParams,
    ) -> items.Item[list[messages_.FilePart]]:
        """Synthesize speech via the xAI protocol."""
        self._require_credentials()
        return await super().generate_audio(model, prompt, params=params)

    async def transcribe(
        self,
        model: model_.Model,
        audio: messages_.FilePart | bytes,
        *,
        params: transcriptions.TranscribeParams,
    ) -> items.Item[transcriptions.Transcription]:
        """Transcribe audio via the xAI protocol."""
        self._require_credentials()
        return await super().transcribe(model, audio, params=params)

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
    ) -> base.Provider[client_module.XAIClient]:
        api_key_env, config_envs = base.provider_config(
            provider, model_provider_config
        )
        resolved_base_url = base_url or base.provider_base_url(
            provider, model_provider_config
        )
        return cls(
            name=provider.id,
            default_base_url=resolved_base_url or _BASE_URL,
            base_url_env=_BASE_URL_ENV if base_url is None else None,
            api_key_value=api_key,
            api_key_env=api_key_env or _API_KEY_ENV,
            config_envs=config_envs,
            headers=dict(headers or {}),
            env=dict(env or {}),
            protocol_override=protocol,
            client=client,
        )

    @property
    def tools(self) -> ModuleType:
        """Built-in provider-executed tool factories for xAI.

        Convenience accessor: ``xai.tools.web_search(...)``.
        """
        return tools_module

    async def list_models(self) -> list[str]:
        """List available model IDs from the xAI ``/models`` endpoint."""
        response = await self.client.request("GET", "/models")
        try:
            payload = response.json()
        except ValueError as exc:
            raise ai_errors.ProviderResponseError(
                "Invalid JSON in xAI models response",
                provider=self.name,
                body=response.text,
            ) from exc
        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("data"), list
        ):
            raise ai_errors.ProviderResponseError(
                "Unexpected xAI models response shape",
                provider=self.name,
                body=payload,
            )
        return sorted(
            str(entry["id"])
            for entry in payload["data"]
            if isinstance(entry, Mapping) and "id" in entry
        )

    async def probe(self, model: model_.Model) -> None:
        """Raise unless credentials are valid and the model exists.

        Hits ``GET /models/{id}`` for normal models (free metadata endpoint).
        Speech and transcription IDs (``tts``, ``stt``) are not listed in
        ``/models``, so probing those checks credentials with ``GET /models``
        only.
        """
        if not self.is_configured():
            raise ai_errors.ProviderNotConfiguredError(
                f"provider {self.name!r} is not configured",
                provider=self.name,
            )
        if model.id in _NON_LISTED_PROBE_MODELS:
            await self.client.request("GET", "/models")
            return
        quoted_id = urllib.parse.quote(model.id, safe="")
        await self.client.request(
            "GET",
            f"/models/{quoted_id}",
            model_id=model.id,
        )


__all__ = ["XAIProvider"]
