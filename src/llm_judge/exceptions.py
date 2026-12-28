"""Exception hierarchy for the llm_judge package.

A single base exception (:class:`LLMJudgeError`) lets callers catch every
error the library raises, while the specific subclasses allow fine-grained
handling (e.g. distinguishing a configuration problem from a transient
provider outage).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic import ValidationError as PydanticValidationError

    from .providers.base import JudgeReply


def describe_problems(exc: PydanticValidationError) -> str:
    """What a Pydantic error found wrong and where, without the values it found.

    The usual text quotes them. They could be a key that was put in the wrong variable, or a
    judge's words about somebody's data, and error texts end up in logs.
    """
    problems = exc.errors(include_url=False, include_context=False, include_input=False)
    return "; ".join(f"{'.'.join(map(str, p['loc'])) or 'reply'}: {p['msg']}" for p in problems)


class LLMJudgeError(Exception):
    """Base class for all errors raised by llm_judge."""


class ConfigurationError(LLMJudgeError):
    """Raised when the library is misconfigured (e.g. missing API key)."""


class ProviderError(LLMJudgeError):
    """Raised when the underlying LLM provider fails or is unreachable.

    ``retryable`` signals whether the failure is transient (rate limits,
    timeouts, 5xx responses) and therefore worth retrying. ``retry_after`` is
    the provider's own hint, in seconds, for how long to wait before retrying
    (from a ``Retry-After`` header or a "try again in 6s" message), if it gave one.
    ``status`` is the HTTP status of the server's answer, if there was one.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
        self.status = status


class ResponseParsingError(LLMJudgeError):
    """Raised when the judge response cannot be parsed into a valid result.

    ``reply`` is set when the provider itself rejected what the judge wrote, so that the
    call still counts towards the evaluation's usage.
    """

    def __init__(
        self, message: str, *, raw_response: str | None = None, reply: JudgeReply | None = None
    ) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.reply = reply


class ReplyCutOffError(ResponseParsingError):
    """Raised when the judge's reply hit a length limit before its JSON was complete."""


class ValidationError(LLMJudgeError):
    """Raised when user-supplied input fails validation before a request."""
