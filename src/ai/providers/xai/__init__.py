"""xAI provider.

Usage::

    import ai
    from ai.providers import xai

    model = ai.get_model("xai:grok-4.7")
    provider = ai.get_provider("xai", base_url="https://api.x.ai/v1")
    model = ai.Model(id="grok-4.7", provider=provider)
    ids = await ai.get_provider("xai").list_models()
"""

from . import tools
from .params import XAIParams
from .protocol import XAIResponsesProtocol
from .provider import XAIProvider

__all__ = [
    "XAIParams",
    "XAIProvider",
    "XAIResponsesProtocol",
    "tools",
]
