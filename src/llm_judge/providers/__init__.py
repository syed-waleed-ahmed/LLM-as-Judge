"""LLM provider implementations.

The judge is written against the :class:`~llm_judge.providers.base.LLMProvider`
protocol, so a new backend only has to implement ``complete_json`` and be
registered with :func:`~llm_judge.providers.registry.register_provider`. One that derives
from :class:`~llm_judge.providers.base.RequestProvider` can also report its tokens.
"""

from __future__ import annotations

from .base import (
    ChatMessage,
    JudgeReply,
    JudgeRequest,
    LLMProvider,
    ProviderHealth,
    RequestProvider,
    UsageTracker,
)
from .fallback import FallbackEvent, FallbackProvider, track_fallbacks
from .groq_provider import GroqProvider
from .mock_provider import MockProvider
from .ollama_provider import OllamaProvider
from .openai_compatible import OpenAICompatibleProvider
from .panel import PanelProvider
from .quota import CallBudget, QuotaExceededError, QuotaProvider
from .registry import (
    ProviderInfo,
    build_provider,
    configuration_status,
    provider_info,
    provider_names,
    register_provider,
)

__all__ = [
    "ChatMessage",
    "JudgeReply",
    "JudgeRequest",
    "LLMProvider",
    "ProviderHealth",
    "RequestProvider",
    "UsageTracker",
    "FallbackEvent",
    "FallbackProvider",
    "track_fallbacks",
    "GroqProvider",
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "PanelProvider",
    "CallBudget",
    "QuotaExceededError",
    "QuotaProvider",
    "ProviderInfo",
    "build_provider",
    "configuration_status",
    "provider_info",
    "provider_names",
    "register_provider",
]
