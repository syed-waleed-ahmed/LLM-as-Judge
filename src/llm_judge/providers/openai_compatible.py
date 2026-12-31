"""Generic provider for any OpenAI-compatible ``/chat/completions`` endpoint.

Works with self-hosted servers (LM Studio, vLLM, llama.cpp ``server``, Ollama's
``/v1`` API) and with hosted services that expose the same API, including
those offering free models. It's configured explicitly through ``JUDGE_OPENAI_*``
settings, so an unrelated (possibly paid) ``OPENAI_API_KEY`` in the
environment is never used by accident.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..exceptions import ConfigurationError, ProviderError
from .base import (
    RETRYABLE_STATUS,
    JudgeReply,
    JudgeRequest,
    ProviderHealth,
    SchemaProvider,
    UsageTracker,
    listed,
    read_reply,
    response_format,
    retry_after_seconds,
    shorten,
    split_login,
)

logger = logging.getLogger(__name__)

_LONGER_REPLY = (
    "Raise JUDGE_OPENAI_MAX_TOKENS (a reasoning model's thinking counts too), shorten the texts "
    "or judge fewer criteria at once."
)


class OpenAICompatibleProvider(SchemaProvider):
    """:class:`~llm_judge.providers.base.LLMProvider` for OpenAI-compatible APIs."""

    name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
        json_mode: bool = True,
        strict_json: bool = True,
        reasoning_effort: str = "",
        max_tokens: int = 0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(strict_json=strict_json and json_mode)
        if not base_url:
            raise ConfigurationError("An OpenAI-compatible provider needs a base URL.")
        if not model:
            raise ConfigurationError("An OpenAI-compatible provider needs a model name.")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        url, login = split_login(base_url)
        self.base_url = url.rstrip("/")
        self.model = model
        self.usage = UsageTracker()
        self._temperature = temperature
        self._json_mode = json_mode
        self._reasoning_effort = reasoning_effort
        self._max_tokens = max_tokens
        # httpx.Client is thread-safe, so one instance serves concurrent workers.
        self._client = httpx.Client(
            base_url=self.base_url,
            auth=login,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    def _send(self, request: JudgeRequest) -> JudgeReply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": request.messages,
            "temperature": self._temperature,
        }
        if self._json_mode:
            body["response_format"] = response_format(request.schema)
        if request.seed is not None:
            body["seed"] = request.seed
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        if self._max_tokens:  # else the server decides where a reply ends
            body["max_tokens"] = self._max_tokens
        try:
            response = self._client.post("/chat/completions", json=body)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"Request to {self.base_url} timed out.", retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"Could not reach {self.base_url}: {exc}", retryable=True) from exc
        except httpx.HTTPError as exc:  # a body that can't be decoded, a loop of redirects
            again = isinstance(exc, httpx.DecodingError)
            raise ProviderError(
                f"The request to {self.base_url} failed: {exc}", retryable=again
            ) from exc

        if response.status_code >= 400:
            retryable = response.status_code in RETRYABLE_STATUS
            logger.warning(
                "OpenAI-compatible API error (status=%s, retryable=%s)",
                response.status_code,
                retryable,
            )
            raise ProviderError(
                f"{self.base_url} returned HTTP {response.status_code}: {shorten(response.text)}",
                retryable=retryable,
                retry_after=(
                    retry_after_seconds(response.headers, response.text) if retryable else None
                ),
                status=response.status_code,
            )

        try:
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError, RecursionError) as exc:
            raise ProviderError(f"Malformed response from {self.base_url}: {exc}") from exc
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        self.usage.record(prompt_tokens, completion_tokens)
        return read_reply(
            self,
            content,
            server=self.base_url,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=choice.get("finish_reason"),
            fingerprint=data.get("system_fingerprint"),
            hint=_LONGER_REPLY,
        )

    def health(self) -> ProviderHealth:
        """Check that the server answers ``GET /models`` (no inference)."""
        try:
            response = self._client.get("/models")
        except httpx.HTTPError as exc:
            return ProviderHealth(False, self.name, self.model, f"unreachable: {exc}")
        if response.status_code >= 400:
            return ProviderHealth(
                False, self.name, self.model, f"HTTP {response.status_code} from /models"
            )
        try:
            ids = listed(response.json(), "data", "id")
        except (ValueError, RecursionError):
            ids = []
        if ids and self.model not in ids:
            return ProviderHealth(
                False, self.name, self.model, f"model '{self.model}' not listed by the server"
            )
        return ProviderHealth(True, self.name, self.model, f"reachable at {self.base_url}")
