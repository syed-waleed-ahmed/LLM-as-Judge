"""Provider protocol and shared helpers for all LLM backends."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, TypedDict, runtime_checkable
from urllib.parse import unquote, urlsplit, urlunsplit

from ..exceptions import ProviderError, ReplyCutOffError, ResponseParsingError

logger = logging.getLogger(__name__)

#: HTTP status codes that indicate a transient, retryable server-side condition.
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

#: HTTP status codes of a server that can't use something in the request.
_REFUSED_STATUS = frozenset({400, 422})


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

    A backend that can report tokens should derive from :class:`RequestProvider`
    instead, which gives results their token usage.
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


@dataclass(frozen=True)
class JudgeRequest:
    """One call to a judge model.

    ``schema`` is the JSON Schema of the reply. A provider passes it on if its server takes
    one, without ``minItems`` and ``maxItems`` if the server may refuse those. The caller checks
    the reply either way. ``seed`` asks the server for the same sample
    each time, which servers do as well as they can.
    """

    messages: list[ChatMessage]
    schema: dict[str, Any] | None = None
    seed: int | None = None


@dataclass(frozen=True)
class JudgeReply:
    """What a judge model answered, and what its server said about the call.

    ``provider`` and ``model`` name the judge that really answered, which is a fallback when
    the configured one failed. Everything the server doesn't report is None.
    """

    text: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    #: The server's own id for its model build and settings, such as Groq's system_fingerprint.
    fingerprint: str | None = None


class RequestProvider:
    """Base class of providers that take a :class:`JudgeRequest` and return a full reply.

    Subclasses implement :meth:`complete_request`. :meth:`complete_json`, the plain interface
    of :class:`LLMProvider`, comes with it; a subclass that overrides it is called through it.
    """

    model: str

    def complete_request(self, request: JudgeRequest) -> JudgeReply:
        """Call the judge once and return its reply, or raise as :class:`LLMProvider` says."""
        raise NotImplementedError

    def complete_json(self, messages: list[ChatMessage]) -> str:
        return self.complete_request(JudgeRequest(messages)).text


class SchemaProvider(RequestProvider):
    """A provider whose server may hold the reply to a JSON Schema.

    Which servers and models can is not something they announce, so the first refusal settles
    it: the call is made again in the server's plain JSON mode, and if that works, so are all
    later ones. ``strict_json=False`` never sends a schema.
    """

    def __init__(self, *, strict_json: bool) -> None:
        self._strict_json = strict_json

    def _send(self, request: JudgeRequest) -> JudgeReply:
        """Make one call, with the reply held to the schema, or in JSON mode without one."""
        raise NotImplementedError

    def complete_request(self, request: JudgeRequest) -> JudgeReply:
        plain = replace(request, schema=None)
        if request.schema is None or not self._strict_json:
            return self._send(plain)
        try:
            return self._send(request)
        except ProviderError as exc:
            if exc.status not in _REFUSED_STATUS:
                raise
            refusal = exc
        try:
            reply = self._send(plain)
        except ResponseParsingError:  # an answer, although not a good one
            self._strict_json = False
            raise
        except ProviderError as exc:
            if exc.status not in _REFUSED_STATUS:
                raise
            # The schema wasn't what the server minded, so its first answer says more. The second
            # may only say that it has no JSON mode.
            raise ProviderError(
                f"{refusal} (Without a schema: {exc})", status=refusal.status
            ) from exc
        self._strict_json = False
        logger.info("%s takes no reply schema; using JSON mode. (%s)", self.model, refusal)
        return reply


_LIST_LIMITS = frozenset({"minItems", "maxItems"})


def _without_list_limits(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {k: _without_list_limits(v) for k, v in schema.items() if k not in _LIST_LIMITS}
    return schema


def response_format(schema: dict[str, Any] | None) -> dict[str, Any]:
    """The ``response_format`` of an OpenAI-style request.

    Not every strict mode knows limits on lists, and a server that refuses the schema gets none
    at all from then on, so they are left out here.
    """
    if schema is None:
        return {"type": "json_object"}
    schema = _without_list_limits(schema)
    return {
        "type": "json_schema",
        "json_schema": {"name": "judgment", "strict": True, "schema": schema},
    }


def complete(provider: LLMProvider, request: JudgeRequest) -> JudgeReply:
    """Call any provider: with the whole request if it takes one, else with its messages."""
    plain = provider.complete_json
    if (
        isinstance(provider, RequestProvider)
        and getattr(plain, "__func__", None) is RequestProvider.complete_json
    ):
        return provider.complete_request(request)
    return JudgeReply(plain(request.messages), provider_name(provider), provider.model)


def endpoint(provider: LLMProvider) -> str | None:
    """The server a provider calls (its ``base_url``), if it says so.

    A model name can mean different models on two servers, so the endpoint is part of what
    identifies a judge.
    """
    url = getattr(provider, "base_url", None)
    return url if isinstance(url, str) else None


def split_login(url: str) -> tuple[str, tuple[str, str] | None]:
    """A base URL without its login, and the login if it has one.

    ``https://user:password@host`` is how a server behind HTTP Basic authentication is
    reached. The HTTP client gets the login on its own, and the URL without it: error texts,
    health lines and the errors that are stored with a row all name the URL.
    """
    try:
        parts = urlsplit(url)
        user, password = parts.username, parts.password
    except ValueError:  # the HTTP client says what is wrong with it
        return url, None
    if user is None and password is None:
        return url, None
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit(parts._replace(netloc=host)), (unquote(user or ""), unquote(password or ""))


def token_count(value: object) -> int | None:
    """A token count as a server reported it, or None for anything that is no count.

    ``True`` is an int for Python, so it is named here.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def listed(body: object, key: str, name: str) -> list[object]:
    """The ``name`` of each entry that a server lists under ``key``, for a health check.

    Whatever the body is, this is a list: a check must answer, not fail on a listing it
    did not expect.
    """
    entries = body.get(key) if isinstance(body, dict) else None
    if not isinstance(entries, list):
        return []
    return [entry.get(name) for entry in entries if isinstance(entry, dict)]


def read_reply(
    provider: LLMProvider,
    content: object,
    *,
    server: str,
    prompt_tokens: object = None,
    completion_tokens: object = None,
    finish_reason: object = None,
    fingerprint: object = None,
    hint: str = "",
) -> JudgeReply:
    """Turn what a server sent into a :class:`JudgeReply`, and check that it is whole.

    An empty reply is an error worth retrying. A reply that ended at a length limit
    (``finish_reason`` "length") before its JSON was complete raises
    :class:`ReplyCutOffError`; ``hint`` says what the user can change on this provider.
    ``server`` names it in the errors.
    """
    text = content.strip() if isinstance(content, str) else ""
    reply = JudgeReply(
        text=text,
        provider=provider_name(provider),
        model=provider.model,
        prompt_tokens=token_count(prompt_tokens),
        completion_tokens=token_count(completion_tokens),
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        fingerprint=fingerprint if isinstance(fingerprint, str) else None,
    )
    if reply.finish_reason == "length":
        try:
            json.loads(text)
        except (ValueError, RecursionError):  # the latter: brackets repeated up to the limit
            raise ReplyCutOffError(
                "The judge's reply reached the model's length limit before its JSON was "
                "complete. " + (hint or "Shorten the texts or judge fewer criteria at once."),
                raw_response=text or None,
                reply=reply,
            ) from None
    if not text:
        raise ProviderError(f"{server} returned an empty response.", retryable=True)
    return reply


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
            self._prompt_tokens += token_count(prompt_tokens) or 0
            self._completion_tokens += token_count(completion_tokens) or 0

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "requests": self._requests,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
            }


def check_health(provider: LLMProvider) -> ProviderHealth | None:
    """A provider's own health check, which never raises here; None if it has none."""
    check = getattr(provider, "health", None)
    if check is None:
        return None
    try:
        health: ProviderHealth = check()
    except Exception as exc:  # a failing check is an answer
        return ProviderHealth(False, provider_name(provider), provider.model, str(exc))
    return health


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
                seconds = float(value)
            except ValueError:
                try:
                    when = parsedate_to_datetime(value)
                except (TypeError, ValueError):
                    when = None
                if when is not None:
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=UTC)
                    return max(0.0, (when - datetime.now(UTC)).total_seconds())
            else:
                if math.isfinite(seconds):  # "inf" and "nan" are numbers to float()
                    return max(0.0, seconds)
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
