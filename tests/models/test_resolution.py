import pickle
from typing import Any, Literal, cast

import pydantic
import pytest

import ai
from ai import ConfigurationError, _modelsdev, models
from ai.providers.ai_gateway import GatewayV4Protocol
from ai.providers.anthropic import AnthropicMessagesProtocol
from ai.providers.openai import (
    OpenAIChatCompletionsProtocol,
    OpenAIResponsesProtocol,
)
from ai.providers.xai import XAIProvider, XAIResponsesProtocol


def test_modelsdev_lookups_are_cached_after_alias_canonicalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    provider = _modelsdev.get_provider_by_id("vercel")
    assert provider is not None
    _modelsdev._get_provider_by_id.cache_clear()

    def get_provider_by_id(provider_id: str) -> Any:
        calls.append(provider_id)
        return provider

    monkeypatch.setattr("modelsdotdev.get_provider_by_id", get_provider_by_id)

    assert _modelsdev.get_provider_by_id("gateway") is provider
    assert _modelsdev.get_provider_by_id("ai-gateway") is provider
    assert _modelsdev.get_provider_by_id("vercel") is provider
    assert calls == ["vercel"]


def test_get_resolves_provider_qualified_model_id() -> None:
    model = ai.get_model("openai:gpt-5")

    assert model.id == "gpt-5"
    assert model.provider.name == "openai"
    assert isinstance(model.provider.protocol, OpenAIResponsesProtocol)


def test_get_resolves_provider_qualified_anthropic_model_id() -> None:
    model = models.get_model("anthropic:claude-sonnet-4-5")

    assert model.id == "claude-sonnet-4-5"
    assert model.provider.name == "anthropic"
    assert isinstance(model.provider.protocol, AnthropicMessagesProtocol)


def test_get_resolves_provider_qualified_xai_model_id() -> None:
    model = ai.get_model("xai:grok-4.7")

    assert model.id == "grok-4.7"
    assert model.provider.name == "xai"
    assert isinstance(model.provider, XAIProvider)
    assert isinstance(model.provider.protocol, XAIResponsesProtocol)
    assert model.provider.default_base_url == "https://api.x.ai/v1"
    assert model.provider.api_key_env == "XAI_API_KEY"
    assert model.provider.base_url_env == "XAI_BASE_URL"


def test_model_json_and_pickle_roundtrip_restores_xai_provider() -> None:
    provider = ai.get_provider(
        "xai",
        base_url="https://custom.xai.example/v1",
        api_key="xai-custom",
        headers={"X-Custom": "1"},
    )
    model = ai.Model(id="grok-4.7", provider=provider)

    from_json = ai.Model.model_validate_json(model.model_dump_json())
    assert isinstance(from_json.provider, XAIProvider)
    assert isinstance(from_json.provider.protocol, XAIResponsesProtocol)
    assert from_json.provider.base_url == "https://custom.xai.example/v1"
    assert from_json.provider.api_key == "xai-custom"
    assert from_json.provider.headers == {"X-Custom": "1"}
    assert from_json == model
    assert hash(from_json) == hash(model)

    from_pickle = pickle.loads(pickle.dumps(model))
    assert from_pickle == model
    assert hash(from_pickle) == hash(model)


def test_get_defaults_to_gateway_when_provider_is_omitted() -> None:
    model = models.get_model("anthropic/claude-sonnet-4")

    assert model.id == "anthropic/claude-sonnet-4"
    assert model.provider.name == "ai-gateway"
    assert isinstance(model.provider.protocol, GatewayV4Protocol)


def test_get_uses_default_model_env_when_model_id_is_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_SDK_DEFAULT_MODEL", "anthropic/claude-sonnet-4")

    model = models.get_model()

    assert model.id == "anthropic/claude-sonnet-4"
    assert model.provider.name == "ai-gateway"
    assert isinstance(model.provider.protocol, GatewayV4Protocol)


def test_get_rejects_missing_default_model_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AI_SDK_DEFAULT_MODEL", raising=False)

    with pytest.raises(ai.ConfigurationError, match="AI_SDK_DEFAULT_MODEL"):
        models.get_model()


def test_get_rejects_empty_default_model_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_SDK_DEFAULT_MODEL", "")

    with pytest.raises(ai.ConfigurationError, match="AI_SDK_DEFAULT_MODEL"):
        models.get_model()


def test_provider_from_id_resolves_openai_compatible_provider() -> None:
    provider = ai.get_provider("deepseek")

    assert provider.name == "deepseek"
    assert isinstance(provider.protocol, OpenAIChatCompletionsProtocol)
    assert provider.default_base_url == "https://api.deepseek.com"
    assert provider.api_key_env == "DEEPSEEK_API_KEY"
    assert provider.config_envs == ()


def test_provider_base_class_cannot_be_constructed_directly() -> None:
    with pytest.raises(TypeError, match="must be subclassed"):
        ai.Provider(name="custom", default_base_url="https://example.com")


def test_provider_protocol_base_class_cannot_be_constructed_directly() -> None:
    with pytest.raises(TypeError, match="must be subclassed"):
        ai.ProviderProtocol()


def test_provider_config_is_frozen() -> None:
    provider = ai.get_provider(
        "openai",
        headers={"X-Test": "1"},
        env={"OPENAI_API_KEY": "sk-test"},
    )

    field_name = "name"
    with pytest.raises(pydantic.ValidationError, match="frozen_instance"):
        setattr(provider, field_name, "other")

    with pytest.raises(TypeError):
        cast("dict[str, str]", provider.headers)["X-Test"] = "2"

    with pytest.raises(TypeError):
        cast("dict[str, str]", provider.env)["OPENAI_API_KEY"] = "sk-other"


def test_provider_and_model_pickle_round_trip() -> None:
    provider = ai.get_provider(
        "openai",
        headers={"X-Test": "1"},
        env={"OPENAI_API_KEY": "sk-test"},
    )
    model = ai.Model(id="gpt-5", provider=provider)

    restored = pickle.loads(pickle.dumps(model))

    assert restored == model
    assert hash(restored) == hash(model)
    assert dict(restored.provider.headers) == {"X-Test": "1"}
    with pytest.raises(TypeError):
        cast("dict[str, str]", restored.provider.headers)["X-Test"] = "2"


def test_provider_protocol_and_model_hashes_are_content_based() -> None:
    class HashProtocol(models.ProviderProtocol[Any]):
        protocol_class_id: Literal["test-hash-protocol"] = "test-hash-protocol"
        settings: dict[str, str]

    provider_a = ai.get_provider(
        "openai",
        api_key="sk-test",
        headers={"A": "1", "B": "2"},
    )
    provider_b = ai.get_provider(
        "openai",
        api_key="sk-test",
        headers={"B": "2", "A": "1"},
    )
    protocol_a = HashProtocol(settings={"A": "1", "B": "2"})
    protocol_b = HashProtocol(settings={"B": "2", "A": "1"})

    assert provider_a == provider_b
    assert hash(provider_a) == hash(provider_b)
    assert protocol_a == protocol_b
    assert hash(protocol_a) == hash(protocol_b)
    assert hash(ai.Model(id="gpt-5", provider=provider_a)) == hash(
        ai.Model(id="gpt-5", provider=provider_b)
    )
    assert hash(
        ai.Model(id="gpt-5", provider=provider_a, protocol=protocol_a)
    ) == hash(ai.Model(id="gpt-5", provider=provider_b, protocol=protocol_b))


def test_provider_from_id_uses_template_envs_for_base_url() -> None:
    provider = ai.get_provider("cloudflare-workers-ai")

    assert provider.default_base_url == (
        "https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1"
    )
    assert provider.api_key_env == "CLOUDFLARE_API_KEY"
    assert provider.config_envs == ("CLOUDFLARE_ACCOUNT_ID",)


def test_provider_from_id_detects_token_env_after_url_env() -> None:
    provider = ai.get_provider("databricks")

    assert (
        provider.default_base_url
        == "https://${DATABRICKS_HOST}/ai-gateway/mlflow/v1"
    )
    assert provider.api_key_env == "DATABRICKS_TOKEN"
    assert provider.config_envs == ("DATABRICKS_HOST",)


def test_provider_from_id_resolves_gateway_provider() -> None:
    assert ai.get_provider("vercel").name == "ai-gateway"


def test_provider_from_id_resolves_gateway_alias() -> None:
    assert ai.get_provider("ai-gateway").name == "ai-gateway"
    assert ai.get_provider("gateway").name == "ai-gateway"


def test_get_resolves_gateway_alias() -> None:
    model = models.get_model("ai-gateway:alibaba/qwen-3-14b")

    assert model.id == "alibaba/qwen-3-14b"
    assert model.provider.name == "ai-gateway"
    assert isinstance(model.provider.protocol, GatewayV4Protocol)

    gateway_model = models.get_model("gateway:alibaba/qwen-3-14b")
    assert gateway_model.id == model.id
    assert gateway_model.provider.name == model.provider.name
    assert isinstance(gateway_model.provider.protocol, GatewayV4Protocol)


def test_get_uses_model_provider_config_for_anthropic_compatibility() -> None:
    model = models.get_model("azure:claude-sonnet-4-5")

    assert model.id == "claude-sonnet-4-5"
    assert model.provider.name == "azure"
    assert isinstance(model.provider.protocol, AnthropicMessagesProtocol)
    assert model.provider.default_base_url == (
        "https://${AZURE_RESOURCE_NAME}.services.ai.azure.com/anthropic/v1"
    )
    assert model.provider.api_key_env == "AZURE_API_KEY"
    assert model.provider.config_envs == ("AZURE_RESOURCE_NAME",)


def test_get_uses_model_provider_config_for_openai_compatibility() -> None:
    model = models.get_model("azure:kimi-k2.5")

    assert model.id == "kimi-k2.5"
    assert model.provider.name == "azure"
    assert isinstance(model.provider.protocol, OpenAIChatCompletionsProtocol)
    assert model.provider.default_base_url == (
        "https://${AZURE_RESOURCE_NAME}.services.ai.azure.com/models"
    )
    assert model.provider.api_key_env == "AZURE_API_KEY"
    assert model.provider.config_envs == ("AZURE_RESOURCE_NAME",)


def test_provider_from_id_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="unknown provider id"):
        ai.get_provider("missing-provider")


def test_provider_from_id_rejects_unsupported_provider_package() -> None:
    with pytest.raises(ai.UnsupportedProviderError) as exc_info:
        ai.get_provider("google")

    assert exc_info.value.provider_id == "google"


def test_get_rejects_unsupported_provider_package() -> None:
    with pytest.raises(ai.errors.UnsupportedProviderError):
        models.get_model("google:gemini-2.5-pro")


def test_get_rejects_empty_model_id() -> None:
    with pytest.raises(ConfigurationError, match="malformed model_id: ''"):
        models.get_model("")


def test_get_model_accepts_model_protocol_override() -> None:
    protocol = OpenAIChatCompletionsProtocol()
    model = models.get_model("openai:gpt-5", protocol=protocol)

    assert model.protocol is protocol
    assert isinstance(model.provider.protocol, OpenAIResponsesProtocol)


def test_get_provider_accepts_provider_protocol_override() -> None:
    protocol = OpenAIChatCompletionsProtocol()
    provider = ai.get_provider("openai", protocol=protocol)

    assert provider.protocol is protocol


def test_model_json_roundtrip_restores_gateway_provider() -> None:
    model = models.get_model("gateway:anthropic/claude-sonnet-4.6")

    restored = ai.Model.model_validate_json(model.model_dump_json())

    assert restored.id == "anthropic/claude-sonnet-4.6"
    assert restored.provider.name == "ai-gateway"
    assert isinstance(restored.provider, ai.providers.GatewayProvider)
    assert isinstance(restored.provider.protocol, GatewayV4Protocol)


def test_model_json_roundtrip_preserves_explicit_provider_config() -> None:
    provider = ai.get_provider(
        "openai",
        base_url="https://custom.example.com/v1",
        api_key="sk-custom",
        headers={"X-Custom-Header": "example"},
    )
    model = ai.Model(id="custom-model", provider=provider)

    restored = ai.Model.model_validate_json(model.model_dump_json())

    assert isinstance(restored.provider, ai.providers.OpenAICompatibleProvider)
    assert restored.provider.name == "openai"
    assert restored.provider.default_base_url == "https://custom.example.com/v1"
    assert restored.provider.base_url == "https://custom.example.com/v1"
    assert restored.provider.api_key == "sk-custom"
    assert restored.provider.headers == {"X-Custom-Header": "example"}


def test_model_json_roundtrip_preserves_model_protocol_override() -> None:
    model = models.get_model(
        "openai:gpt-5",
        protocol=OpenAIChatCompletionsProtocol(),
    )

    restored = ai.Model.model_validate_json(model.model_dump_json())

    assert isinstance(restored.protocol, OpenAIChatCompletionsProtocol)
    assert isinstance(restored.provider.protocol, OpenAIResponsesProtocol)


def test_model_json_roundtrip_preserves_provider_protocol_override() -> None:
    provider = ai.get_provider(
        "openai",
        protocol=OpenAIChatCompletionsProtocol(),
    )
    model = ai.Model(id="gpt-5", provider=provider)

    restored = ai.Model.model_validate_json(model.model_dump_json())

    assert isinstance(restored.provider.protocol, OpenAIChatCompletionsProtocol)
    assert restored.protocol is None


def test_model_json_roundtrip_supports_registered_custom_provider() -> None:
    class CustomProtocol(models.ProviderProtocol[Any]):
        protocol_class_id: Literal["test-custom-protocol"] = (
            "test-custom-protocol"
        )
        mode: str

    class CustomProvider(models.Provider[Any]):
        provider_class_id: Literal["test-custom-provider"] = (
            "test-custom-provider"
        )
        region: str

        def default_protocol(self) -> models.ProviderProtocol[Any]:
            return CustomProtocol(mode="default")

    model = ai.Model(
        id="custom-model",
        provider=CustomProvider(
            name="custom",
            default_base_url="https://custom.example.com",
            protocol_override=CustomProtocol(mode="provider"),
            region="test-region",
        ),
        protocol=CustomProtocol(mode="model"),
    )

    restored = ai.Model.model_validate_json(model.model_dump_json())

    assert isinstance(restored.provider, CustomProvider)
    assert restored.provider.region == "test-region"
    assert isinstance(restored.provider.protocol, CustomProtocol)
    assert restored.provider.protocol.mode == "provider"
    assert isinstance(restored.protocol, CustomProtocol)
    assert restored.protocol.mode == "model"


def test_model_json_roundtrip_rejects_provider_without_class_id() -> None:
    with pytest.raises(
        pydantic.ValidationError,
        match="provider data must include provider_class_id",
    ):
        ai.Model.model_validate(
            {
                "id": "custom-model",
                "provider": {
                    "name": "custom",
                    "default_base_url": "https://custom.example.com",
                },
            }
        )


def test_model_json_roundtrip_rejects_unknown_provider_class_id() -> None:
    with pytest.raises(
        pydantic.ValidationError,
        match="unknown provider_class_id",
    ):
        ai.Model.model_validate(
            {
                "id": "custom-model",
                "provider": {
                    "provider_class_id": "missing-provider",
                    "name": "custom",
                    "default_base_url": "https://custom.example.com",
                },
            }
        )


def test_model_json_roundtrip_rejects_unknown_protocol_class_id() -> None:
    data = ai.get_model("openai:gpt-5").model_dump()
    data["protocol"] = {"protocol_class_id": "missing-protocol"}

    with pytest.raises(
        pydantic.ValidationError,
        match="unknown provider protocol_class_id",
    ):
        ai.Model.model_validate(data)


def test_model_json_roundtrip_rejects_protocol_without_class_id() -> None:
    data = ai.get_model("openai:gpt-5").model_dump()
    data["protocol"] = {}

    with pytest.raises(
        pydantic.ValidationError,
        match="provider protocol data must include protocol_class_id",
    ):
        ai.Model.model_validate(data)


def test_model_json_roundtrip_rejects_unknown_provider_protocol_class_id() -> (
    None
):
    provider = ai.get_provider(
        "openai",
        protocol=OpenAIChatCompletionsProtocol(),
    )
    data = ai.Model(id="gpt-5", provider=provider).model_dump()
    assert isinstance(data["provider"], dict)
    data["provider"]["protocol_override"] = {
        "protocol_class_id": "missing-protocol"
    }

    with pytest.raises(
        pydantic.ValidationError,
        match="unknown provider protocol_class_id",
    ):
        ai.Model.model_validate(data)
