"""Provider protocol and shared helpers for all LLM backends."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol, TypedDict, runtime_checkable

from ..exceptions import ReplyCutOffError

#: HTTP status codes that indicate a transient, retryable server-side condition.
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class ChatMessage(TypedDict):
    """A single chat message in the OpenAI/Groq chat-completions format."""

    role: str  # "system" | "user" | "assistant"
    content: str


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal interface the judge needs from an LLM backend.

    Implementations are responsible for transport, authentication, timeouts, and
    translating provider-specific errors into
    :class:`~llm_judge.exceptions.ProviderError`. Retries are handled one layer
    up so that retry policy is uniform across providers.

    Optional extras that bundled providers implement:

    * ``name``: a short provider identifier recorded in result metadata.
    * ``health()``: returns a :class:`ProviderHealth` without running inference.
    * ``usage``: a :class:`UsageTracker` with cumulative request/token counts.

    Implementations must be safe to call from several threads at once, because
    batch, ranking and parallel bias runs share one provider instance.
    """

    #: Human-readable identifier for the active model, used in result metadata.
    model: str

    def complete_json(self, messages: list[ChatMessage]) -> str:
        """Return the assistant's response content as a JSON string.

        Implementations should request the provider's JSON output mode where
        available. The returned string is parsed and validated by the caller.
        """
        ...


def provider_name(provider: LLMProvider) -> str:
    """Return a provider's short name (its ``name`` attribute, else its class name)."""
    name = getattr(provider, "name", None)
    return name if isinstance(name, str) and name else type(provider).__name__


def judge_identity(provider: LLMProvider) -> dict[str, str]:
    """The ``judge`` entry in the metadata of every result."""
    return {"provider": provider_name(provider), "model": provider.model}


def endpoint(provider: LLMProvider) -> str | None:
    """The server a provider calls (its ``base_url``), if it says so.

    A model name can mean different models on two servers, so the endpoint is part of what
    identifies a judge.
    """
    url = getattr(provider, "base_url", None)
    return url if isinstance(url, str) else None


def check_finished(content: object, finish_reason: object, *, hint: str = "") -> None:
    """Raise :class:`ReplyCutOffError` when a reply ended at a length limit, unfinished.

    ``finish_reason`` is what the server reports ("length" at a limit). A reply that is whole
    JSON all the same is fine. ``hint`` says what the user can change on this provider.
    """
    if finish_reason != "length":
        return
    text = content if isinstance(content, str) else ""
    try:
        json.loads(text)
    except ValueError:
        raise ReplyCutOffError(
            "The judge's reply reached the model's length limit before its JSON was complete. "
            + (hint or "Shorten the texts or judge fewer criteria at once."),
            raw_response=text or None,
        ) from None


@dataclass(frozen=True)
class ProviderHealth:
    """Result of a provider health check (no inference is performed)."""

    ok: bool
    provider: str
    model: str
    detail: str = ""


class UsageTracker:
    """Thread-safe cumulative request and token counters for one provider.

    Token counts are only as complete as the backend reports them; providers
    that don't report usage leave the token totals at zero.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0

    def record(self, prompt_tokens: object = None, completion_tokens: object = None) -> None:
        with self._lock:
            self._requests += 1
            if isinstance(prompt_tokens, int):
                self._prompt_tokens += prompt_tokens
            if isinstance(completion_tokens, int):
                self._completion_tokens += completion_tokens

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "requests": self._requests,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
            }


_TRY_AGAIN = re.compile(
    r"try again in\s+(?:(?P<hour>\d+(?:\.\d+)?)h)?(?:(?P<min>\d+(?:\.\d+)?)m(?!s))?"
    r"(?:(?P<num>\d+(?:\.\d+)?)(?P<unit>ms|s))?",
    re.IGNORECASE,
)


def retry_after_seconds(
    headers: Mapping[str, str] | None = None, message: str = ""
) -> float | None:
    """The wait a rate-limited provider asked for, in seconds, if it said.

    Reads a ``Retry-After`` header (seconds or an HTTP date), then falls back to
    the "Please try again in 6.48s" / "1h2m2.5s" / "500ms" wording that Groq and
    OpenAI-style APIs put in error messages.
    """
    if headers:
        value = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
        if value:
            try:
                return max(0.0, float(value))
            except ValueError:
                try:
                    when = parsedate_to_datetime(value)
                except (TypeError, ValueError):
                    when = None
                if when is not None:
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=UTC)
                    return max(0.0, (when - datetime.now(UTC)).total_seconds())
    match = _TRY_AGAIN.search(message or "")
    if match and (match.group("hour") or match.group("min") or match.group("num")):
        seconds = float(match.group("hour") or 0) * 3600 + float(match.group("min") or 0) * 60
        if match.group("num"):
            number = float(match.group("num"))
            seconds += number / 1000 if match.group("unit").lower() == "ms" else number
        return seconds
    return None


_ACCOUNT_ID = re.compile(r"\b(org|proj)[-_](?=[A-Za-z]*\d)[A-Za-z0-9]{8,}\b")


def hide_account_ids(text: str) -> str:
    """Drop organization and project ids, which providers put in rate-limit errors.

    Error messages reach API clients and the visitors of a public demo. The logs keep the
    provider's full text.
    """
    return _ACCOUNT_ID.sub(r"\1_(hidden)", text)


def shorten(text: str, limit: int = 300) -> str:
    """Trim provider error bodies before they go into exception messages."""
    text = hide_account_ids(" ".join(text.split()))
    return text if len(text) <= limit else text[: limit - 3] + "..."
