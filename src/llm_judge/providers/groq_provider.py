"""Groq-backed provider using the OpenAI-compatible chat completions API."""

from __future__ import annotations

import logging

from ..exceptions import (
    ConfigurationError,
    ProviderError,
    ReplyCutOffError,
    ResponseParsingError,
)
from .base import (
    RETRYABLE_STATUS,
    JudgeReply,
    JudgeRequest,
    ProviderHealth,
    SchemaProvider,
    UsageTracker,
    hide_account_ids,
    read_reply,
    response_format,
    retry_after_seconds,
)

logger = logging.getLogger(__name__)

#: What Groq reports in place of the rejected text when the tokens ran out within the answer. If
#: they ran out before it, while the model was reasoning, it reports an empty text.
_CUT_OFF = "max completion tokens reached"


def _failed_generation(exc: Exception) -> str | None:
    """The rejected text Groq returns with ``json_validate_failed`` errors, if present."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict) and isinstance(error.get("failed_generation"), str):
            return str(error["failed_generation"])
    return None


class GroqProvider(SchemaProvider):
    """Concrete :class:`~llm_judge.providers.base.LLMProvider` for Groq.

    The heavy ``groq`` import is deferred to ``__init__`` so the package remains
    importable (for docs/tests/CLI help) even if the SDK is not installed.
    The underlying HTTP client is thread-safe, so one instance can serve
    concurrent batch workers and parallel bias-mitigation runs.
    """

    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        temperature: float = 0.0,
        timeout: float = 60.0,
        strict_json: bool = True,
        reasoning_effort: str = "",
    ) -> None:
        super().__init__(strict_json=strict_json)
        if not api_key:
            raise ConfigurationError("A Groq API key is required to create GroqProvider.")
        try:
            from groq import Groq
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ConfigurationError(
                "The 'groq' package is not installed. Run: pip install groq"
            ) from exc

        # max_retries=0: retries are owned by the Judge (and counted by quotas); the
        # SDK's own retries would multiply requests and stretch timeouts.
        self._client = Groq(api_key=api_key, timeout=timeout, max_retries=0)
        self.model = model
        self.usage = UsageTracker()
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort

    def _send(self, request: JudgeRequest) -> JudgeReply:
        """Call Groq and return its JSON reply.

        Raises :class:`ProviderError` with ``retryable`` set appropriately so the
        caller's retry policy can decide whether to try again.
        """
        # Only what is set, and as plain body fields: older versions of the SDK don't know all.
        extra: dict[str, object] = {}
        if request.seed is not None:
            extra["seed"] = request.seed
        if self._reasoning_effort:
            extra["reasoning_effort"] = self._reasoning_effort
        try:
            response = self._client.chat.completions.create(  # type: ignore[call-overload]
                model=self.model,
                messages=request.messages,
                temperature=self._temperature,
                response_format=response_format(request.schema),
                extra_body=extra or None,
            )
        except Exception as exc:  # normalised into ProviderError below
            if "json_validate_failed" in str(exc):
                rejected = _failed_generation(exc)
                if _CUT_OFF in (rejected or str(exc)):
                    read_reply(self, None, server="Groq", finish_reason="length")
                if rejected == "":
                    raise ReplyCutOffError(
                        "The judge's reply ended before any of its JSON was written, most likely "
                        "because the model's reasoning reached its length limit. Shorten the "
                        "texts, judge fewer criteria at once, or set JUDGE_REASONING_EFFORT=low.",
                        reply=JudgeReply("", self.name, self.model, finish_reason="length"),
                    ) from exc
                # JSON mode rejected the model's output: a malformed reply, which the
                # Judge answers with a repair retry rather than failing outright.
                raise ResponseParsingError(
                    "The model's reply was not valid JSON (rejected by Groq JSON mode).",
                    raw_response=rejected,
                    reply=JudgeReply(rejected or "", self.name, self.model),
                ) from exc
            raise self._to_provider_error(exc) from exc

        try:
            choice = response.choices[0]
            content = choice.message.content
        except (AttributeError, IndexError) as exc:
            raise ProviderError(f"Malformed Groq response: {exc}") from exc

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        self.usage.record(prompt_tokens, completion_tokens)
        return read_reply(
            self,
            content,
            server="Groq",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=getattr(choice, "finish_reason", None),
            fingerprint=getattr(response, "system_fingerprint", None),
        )

    def health(self) -> ProviderHealth:
        """Check the API key and model by listing models (no inference, no token cost)."""
        try:
            listing = self._client.models.list()
            ids = [m.id for m in getattr(listing, "data", [])]
        except Exception as exc:  # any SDK failure means "not healthy"
            return ProviderHealth(
                False, self.name, self.model, f"API check failed: {hide_account_ids(str(exc))}"
            )
        if ids and self.model not in ids:
            return ProviderHealth(
                False, self.name, self.model, f"model '{self.model}' is not available on Groq"
            )
        return ProviderHealth(True, self.name, self.model, "API key valid; model available")

    @staticmethod
    def _to_provider_error(exc: Exception) -> ProviderError:
        """Translate a groq SDK exception into a :class:`ProviderError`."""
        status = getattr(exc, "status_code", None)
        name = type(exc).__name__

        retryable_names = {
            "APIConnectionError",
            "APITimeoutError",
            "RateLimitError",
            "InternalServerError",
        }
        retryable = (status in RETRYABLE_STATUS) or name in retryable_names
        message = hide_account_ids(str(exc))
        logger.warning(
            "Groq API error (%s, status=%s, retryable=%s): %s", name, status, retryable, message
        )
        if status == 404 and "model" in message.lower():
            return ProviderError(
                f"Groq API error: {message}. The model may have been retired: set GROQ_MODEL to a "
                "current model (run `llm-judge health`, or see "
                "https://console.groq.com/docs/models).",
                retryable=False,
                status=status,
            )
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        return ProviderError(
            f"Groq API error: {message}",
            retryable=retryable,
            retry_after=retry_after_seconds(headers, str(exc)) if retryable else None,
            status=status,
        )
