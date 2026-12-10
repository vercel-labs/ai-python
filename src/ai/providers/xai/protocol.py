"""xAI Responses wire protocol."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .. import base
from . import audio as audio_module
from . import client as client_module
from . import images, responses, videos

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    import pydantic

    from ...models.core import model as model_
    from ...models.core import params as params_
    from ...ops import audio as audio_
    from ...ops import images as images_
    from ...ops import items, transcriptions
    from ...ops import videos as videos_
    from ...types import events
    from ...types import messages as messages_
    from ...types import tools as tools_


class XAIResponsesProtocol(base.ProviderProtocol[client_module.XAIClient]):
    """xAI Responses API and media endpoints protocol."""

    protocol_class_id: Literal["xai-responses"] = "xai-responses"

    def stream(
        self,
        client: client_module.XAIClient,
        model: model_.Model,
        messages: list[messages_.Message],
        *,
        tools: Sequence[tools_.Tool] | None = None,
        output_type: type[pydantic.BaseModel] | None = None,
        params: params_.InferenceRequestParams | None = None,
        provider: str,
    ) -> AsyncGenerator[events.Event]:
        """Stream a language-model response from the xAI Responses API."""
        return responses.stream(
            client,
            model,
            messages,
            tools=tools,
            output_type=output_type,
            params=params,
            provider=provider,
        )

    async def generate_image(
        self,
        client: client_module.XAIClient,
        model: model_.Model,
        prompt: images_.ImagePrompt,
        *,
        params: images_.ImageParams,
        provider: str,
    ) -> items.Item[list[messages_.FilePart]]:
        """Generate or edit images via the xAI image endpoints."""
        return await images.generate_image(
            client,
            model,
            prompt,
            params=params,
            provider=provider,
        )

    async def generate_video(
        self,
        client: client_module.XAIClient,
        model: model_.Model,
        prompt: videos_.VideoPrompt,
        *,
        params: videos_.VideoParams,
        provider: str,
    ) -> items.Item[list[messages_.FilePart]]:
        """Generate, edit, or extend videos via the xAI video endpoints."""
        return await videos.generate_video(
            client,
            model,
            prompt,
            params=params,
            provider=provider,
        )

    async def generate_audio(
        self,
        client: client_module.XAIClient,
        model: model_.Model,
        prompt: audio_.AudioPrompt,
        *,
        params: audio_.AudioParams,
        provider: str,
    ) -> items.Item[list[messages_.FilePart]]:
        """Synthesize speech via the xAI ``/tts`` endpoint."""
        return await audio_module.generate_audio(
            client,
            model,
            prompt,
            params=params,
            provider=provider,
        )

    async def transcribe(
        self,
        client: client_module.XAIClient,
        model: model_.Model,
        audio: messages_.FilePart | bytes,
        *,
        params: transcriptions.TranscribeParams,
        provider: str,
    ) -> items.Item[transcriptions.Transcription]:
        """Transcribe audio via the xAI ``/stt`` endpoint."""
        return await audio_module.transcribe(
            client,
            model,
            audio,
            params=params,
            provider=provider,
        )


__all__ = ["XAIResponsesProtocol"]
