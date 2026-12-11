"""xAI-specific request parameters."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class XAIParams:
    """xAI-specific request parameters for the Responses API."""

    store: bool | None = None
    """Whether xAI stores the response for later retrieval."""

    max_turns: int | None = None
    """Maximum number of agentic server-side tool turns."""


__all__ = ["XAIParams"]
