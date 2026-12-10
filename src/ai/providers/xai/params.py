"""xAI-specific request parameters."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class XAIParams:
    """xAI-specific request parameters for the Responses API."""

    store: bool | None = None
    """Whether xAI stores the response for later retrieval."""

    previous_response_id: str | None = None
    """Previous xAI response ID to continue a server-stored conversation."""

    max_turns: int | None = None
    """Maximum number of agentic server-side tool turns."""

    user: str | None = None
    """End-user identifier for abuse monitoring and rate attribution."""


__all__ = ["XAIParams"]
