"""Local inference through Ollama's native REST API (https://ollama.com).

Models run on your own hardware, at no cost and with no API key. Start the
server with ``ollama serve`` and download a model with ``ollama pull <model>``.
Small local models are noticeably weaker judges than large hosted ones, so
expect more repair retries and noisier scores.

By default Ollama drops part of a prompt that exceeds the model's context window,
and on a small machine that window is only 4,096 tokens. The judge would then score
texts it never saw in full, so this provider asks the server to refuse such a prompt
instead.
"""

from __future__ import annotations

import re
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
    retry_after_seconds,
    shorten,
    split_login,
    token_count,
)

_TOO_LONG = re.compile(r"context (length|size|window)", re.I)
_LARGER_WINDOW = (
    "Set JUDGE_OLLAMA_NUM_CTX to a larger window (for example 16384; it takes more memory), "
    "or shorten the texts."
)
_CUT_OFF = f"{_LARGER_WINDOW} If the model only repeats itself, a larger model helps instead."


def _same_model(requested: str, available: str) -> bool:
    """Ollama treats ``llama3.2`` and ``llama3.2:latest`` as the same model."""

    def norm(name: str) -> str:
        return name if ":" in name else f"{name}:latest"

    return norm(requested) == norm(available)


class OllamaProvider(SchemaProvider):
    """:class:`~llm_judge.providers.base.LLMProvider` for a local Ollama server."""

    name = "ollama"

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        num_ctx: int = 0,
        timeout: float = 120.0,
        strict_json: bool = True,
        reasoning_effort: str = "",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(strict_json=strict_json)
        if not model:
            raise ConfigurationError("OllamaProvider needs a model name, e.g. 'llama3.2'.")
        url, login = split_login(base_url)
        self.base_url = url.rstrip("/")
        self.model = model
        self.usage = UsageTracker()
        self._options: dict[str, Any] = {"temperature": temperature}
        self._num_ctx = num_ctx
        if num_ctx:  # else the server picks a window for this machine
            self._options["num_ctx"] = num_ctx
        #: Ollama's own switch: a level, or False for a reply without thinking first.
        self._think: str | bool | None = reasoning_effort or None
        if reasoning_effort == "none":
            self._think = False
        self._client = httpx.Client(
            base_url=self.base_url, auth=login, timeout=timeout, transport=transport
        )

    def _send(self, request: JudgeRequest) -> JudgeReply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": request.messages,
            "stream": False,
            "format": request.schema or "json",
            "options": self._options | ({} if request.seed is None else {"seed": request.seed}),
            # Refuse a prompt that doesn't fit, and end a reply at the limit, rather than
            # dropping text to make room. Servers from before October 2025 ignore both.
            "truncate": False,
            "shift": False,
        }
        if self._think is not None:
            body["think"] = self._think
        try:
            response = self._client.post("/api/chat", json=body)
        except httpx.ConnectError as exc:
            raise ProviderError(
                f"Could not connect to Ollama at {self.base_url}. Is it running? "
                "Start it with `ollama serve`.",
                retryable=False,
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderError("Ollama request timed out.", retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"Ollama transport error: {exc}", retryable=True) from exc
        except httpx.HTTPError as exc:  # a body that can't be decoded, a loop of redirects
            again = isinstance(exc, httpx.DecodingError)
            raise ProviderError(f"The request to Ollama failed: {exc}", retryable=again) from exc

        if response.status_code == 404:
            raise ProviderError(
                f"Model '{self.model}' is not available in Ollama. "
                f"Download it with `ollama pull {self.model}`.",
                retryable=False,
            )
        if response.status_code in (400, 413) and _TOO_LONG.search(response.text):
            raise self._prompt_too_long()
        if response.status_code >= 400:
            retryable = response.status_code in RETRYABLE_STATUS
            raise ProviderError(
                f"Ollama returned HTTP {response.status_code}: {shorten(response.text)}",
                retryable=retryable,
                retry_after=(
                    retry_after_seconds(response.headers, response.text) if retryable else None
                ),
                status=response.status_code,
            )

        try:
            data = response.json()
            content = data["message"]["content"]
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            raise ProviderError(f"Malformed Ollama response: {exc}") from exc
        prompt_tokens, completion_tokens = data.get("prompt_eval_count"), data.get("eval_count")
        self.usage.record(prompt_tokens, completion_tokens)
        if self._num_ctx and (token_count(prompt_tokens) or 0) >= self._num_ctx:
            raise self._prompt_too_long()  # an older server that cut the prompt all the same
        return read_reply(
            self,
            content,
            server="Ollama",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=data.get("done_reason"),
            hint=_CUT_OFF,
        )

    def _prompt_too_long(self) -> ProviderError:
        window = f"{self._num_ctx:,}-token context window" if self._num_ctx else "context window"
        return ProviderError(
            f"The texts to judge don't fit in the {window} of '{self.model}'. {_LARGER_WINDOW}",
            retryable=False,
        )

    def health(self) -> ProviderHealth:
        """Check that Ollama is running and the model has been pulled."""
        try:
            response = self._client.get("/api/tags")
            response.raise_for_status()
            names = [n for n in listed(response.json(), "models", "name") if isinstance(n, str)]
        except (httpx.HTTPError, ValueError, RecursionError) as exc:
            return ProviderHealth(
                False, self.name, self.model, f"Ollama not reachable at {self.base_url}: {exc}"
            )
        if not any(_same_model(self.model, n) for n in names):
            return ProviderHealth(
                False,
                self.name,
                self.model,
                f"model not pulled; run `ollama pull {self.model}`",
            )
        return ProviderHealth(True, self.name, self.model, f"running at {self.base_url}")
