"""xAI Files API helper (upload, get, download, delete)."""

from __future__ import annotations

import mimetypes
import urllib.parse
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pydantic

from ... import errors
from ...types import media, messages
from . import audio

if TYPE_CHECKING:
    from . import provider as provider_


class XAIFile(pydantic.BaseModel):
    """Metadata for a file stored in the xAI Files API."""

    model_config = pydantic.ConfigDict(frozen=True)

    id: str
    filename: str | None = None
    bytes: int | None = None
    created_at: int | None = None
    expires_at: int | None = None
    purpose: str | None = None
    status: str | None = None


def _resolve_file_id(file: str | messages.FilePart, *, provider: str) -> str:
    if isinstance(file, str):
        file_id = file.strip()
        if not file_id:
            raise ValueError("file_id must be a non-empty string")
        return file_id
    metadata = file.provider_metadata or {}
    entry = metadata.get(provider)
    if not isinstance(entry, Mapping):
        entry = metadata.get("xai")
    raw_id = entry.get("file_id") if isinstance(entry, Mapping) else None
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(
            f"FilePart is missing {provider!r} file_id in provider_metadata"
        )
    return raw_id.strip()


def _parse_json_mapping(
    response: Any, *, provider: str, label: str
) -> Mapping[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise errors.ProviderResponseError(
            f"Invalid JSON in xAI {label} response",
            provider=provider,
            body=response.text,
        ) from exc
    if not isinstance(payload, Mapping):
        raise errors.ProviderResponseError(
            f"Unexpected xAI {label} response shape",
            provider=provider,
            body=payload,
        )
    return payload


class XAIFiles:
    """Minimal helper for the xAI ``/files`` API.

    Exposed as :attr:`XAIProvider.files`. Supports ``upload``, ``get``,
    ``download``, and ``delete``.
    """

    def __init__(self, provider: provider_.XAIProvider) -> None:
        self._provider = provider

    async def upload(
        self,
        file: messages.FilePart | bytes,
        *,
        filename: str | None = None,
        media_type: str | None = None,
        expires_after: int | None = None,
    ) -> messages.FilePart:
        """Upload a file and return a ``FilePart`` carrying the xAI file ID.

        The returned :class:`~ai.types.messages.FilePart` keeps the original
        ``data`` and attaches ``provider_metadata["xai"]["file_id"]`` so the
        part can be sent by ID to xAI and still used with other providers.
        """
        self._provider._require_credentials()
        if expires_after is not None and (
            isinstance(expires_after, bool)
            or not isinstance(expires_after, int)
        ):
            raise TypeError("expires_after must be an int")

        existing_metadata: dict[str, Any] = {}
        if isinstance(file, messages.FilePart):
            original_data: str | bytes = file.data
            resolved_filename = (
                filename if filename is not None else file.filename
            )
            if file.provider_metadata:
                existing_metadata = dict(file.provider_metadata)
            upload_bytes, resolved_media_type = await audio._file_part_to_bytes(
                file, media_type=media_type, label="FilePart"
            )
        else:
            original_data = file
            upload_bytes = file
            resolved_filename = filename
            resolved_media_type = media_type

        if not resolved_media_type:
            if resolved_filename:
                resolved_media_type, _ = mimetypes.guess_type(resolved_filename)
            if not resolved_media_type:
                resolved_media_type = (
                    media.detect_image_media_type(upload_bytes)
                    or media.detect_audio_media_type(upload_bytes)
                    or media.detect_video_media_type(upload_bytes)
                    or "application/octet-stream"
                )

        # xAI returns HTTP 400 if expires_after appears after the file part.
        parts: list[tuple[str, Any]] = []
        if expires_after is not None:
            parts.append(("expires_after", (None, str(expires_after))))
        parts.append(
            (
                "file",
                (
                    resolved_filename or "file",
                    upload_bytes,
                    resolved_media_type,
                ),
            )
        )

        response = await self._provider.client.request(
            "POST", "/files", files=parts
        )
        payload = _parse_json_mapping(
            response, provider=self._provider.name, label="file upload"
        )
        file_id = payload.get("id")
        if not isinstance(file_id, str) or not file_id:
            raise errors.ProviderResponseError(
                "Missing file id in xAI file upload response",
                provider=self._provider.name,
                body=payload,
            )

        provider_name = self._provider.name
        xai_meta: dict[str, Any] = {"file_id": file_id}
        for key in ("bytes", "created_at", "expires_at", "purpose", "status"):
            if payload.get(key) is not None:
                xai_meta[key] = payload[key]

        raw_filename = payload.get("filename")
        final_filename = (
            raw_filename
            if isinstance(raw_filename, str) and raw_filename
            else resolved_filename
        )
        return messages.FilePart(
            data=original_data,
            media_type=resolved_media_type,
            filename=final_filename,
            provider_metadata={**existing_metadata, provider_name: xai_meta},
        )

    async def get(self, file: str | messages.FilePart) -> XAIFile:
        """Fetch metadata for an uploaded file."""
        self._provider._require_credentials()
        file_id = _resolve_file_id(file, provider=self._provider.name)
        quoted = urllib.parse.quote(file_id, safe="")
        response = await self._provider.client.request(
            "GET", f"/files/{quoted}"
        )
        payload = _parse_json_mapping(
            response, provider=self._provider.name, label="file metadata"
        )
        try:
            return XAIFile.model_validate(payload)
        except pydantic.ValidationError as exc:
            raise errors.ProviderResponseError(
                "Unexpected xAI file metadata response shape",
                provider=self._provider.name,
                body=payload,
            ) from exc

    async def download(self, file: str | messages.FilePart) -> bytes:
        """Download the raw bytes of an uploaded file."""
        self._provider._require_credentials()
        file_id = _resolve_file_id(file, provider=self._provider.name)
        quoted = urllib.parse.quote(file_id, safe="")
        response = await self._provider.client.request(
            "GET", f"/files/{quoted}/content"
        )
        return response.content

    async def delete(self, file: str | messages.FilePart) -> bool:
        """Delete an uploaded file and return whether it was deleted."""
        self._provider._require_credentials()
        file_id = _resolve_file_id(file, provider=self._provider.name)
        quoted = urllib.parse.quote(file_id, safe="")
        response = await self._provider.client.request(
            "DELETE", f"/files/{quoted}"
        )
        payload = _parse_json_mapping(
            response, provider=self._provider.name, label="file delete"
        )
        deleted = payload.get("deleted")
        if not isinstance(deleted, bool):
            raise errors.ProviderResponseError(
                "Missing deleted flag in xAI file delete response",
                provider=self._provider.name,
                body=payload,
            )
        return deleted


__all__ = ["XAIFile", "XAIFiles"]
