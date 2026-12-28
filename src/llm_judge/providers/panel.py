"""Several judges behind one provider name.

``JUDGE_PROVIDER=panel`` with ``JUDGE_PANEL=groq:openai/gpt-oss-120b,ollama:qwen3`` makes every
member judge each evaluation. A :class:`PanelProvider` only carries the members: the
:class:`~llm_judge.judge.Judge` asks each of them, with its own repairs and both orders if those
are on, and averages their scores (see :mod:`llm_judge.panel`). As a provider it still gives a
panel one name and one health check, so checkpoints, caches, quotas and recorded runs treat it as
they treat any other judge.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..exceptions import ConfigurationError, ProviderError
from .base import ChatMessage, LLMProvider, ProviderHealth, check_health, endpoint, provider_name


def member_label(provider: LLMProvider) -> str:
    """``provider:model``, as ``JUDGE_PANEL`` names a member."""
    return f"{provider_name(provider)}:{provider.model}"


def panel_members(provider: LLMProvider) -> list[LLMProvider]:
    """The judges behind ``provider`` if it is a panel, also a wrapped one, or an empty list."""
    return list(getattr(provider, "panel_members", ()))


class PanelProvider:
    """Judges that evaluate everything together."""

    name = "panel"

    def __init__(self, members: Sequence[LLMProvider]) -> None:
        labels = [member_label(member) for member in members]
        if len(labels) < 2:
            raise ConfigurationError("A panel needs at least two judges.")
        if twice := sorted({label for label in labels if labels.count(label) > 1}):
            raise ConfigurationError(f"A panel can't have the same judge twice: {twice}")
        self.panel_members = list(members)
        self.model = " + ".join(labels)
        self.base_url = " ".join(endpoint(member) or "" for member in members)

    def complete_json(self, messages: list[ChatMessage]) -> str:
        raise ProviderError(
            "A panel has no single reply. Ask its members one by one, as Judge.evaluate and "
            "Judge.evaluate_pointwise do.",
            retryable=False,
        )

    def health(self) -> ProviderHealth:
        """Healthy when every member is, because a verdict needs all of them."""
        checks = [(member_label(member), check_health(member)) for member in self.panel_members]
        return ProviderHealth(
            ok=all(check is None or check.ok for _, check in checks),
            provider=self.name,
            model=self.model,
            detail="; ".join(
                f"{label}: "
                + (
                    "no health check"
                    if check is None
                    else "ok"
                    if check.ok
                    else f"unavailable ({check.detail})"
                )
                for label, check in checks
            ),
        )
