from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from llm_judge.config import Settings
from llm_judge.exceptions import ConfigurationError, ProviderError, ResponseParsingError
from llm_judge.judge import Judge
from llm_judge.providers.base import shorten
from llm_judge.providers.groq_provider import GroqProvider

from .conftest import make_pointwise_payload


def _make_provider() -> GroqProvider:
    """Construct a provider (no network happens until a request is made)."""
    return GroqProvider(api_key="test-key", model="fake-model")


def test_requires_api_key():
    with pytest.raises(ConfigurationError):
        GroqProvider(api_key="", model="m")


@pytest.mark.parametrize(
    "name,expected",
    [
        ("RateLimitError", True),
        ("APITimeoutError", True),
        ("APIConnectionError", True),
        ("InternalServerError", True),
        ("BadRequestError", False),
        ("AuthenticationError", False),
    ],
)
def test_error_classification_by_exception_name(name, expected):
    exc_type = type(name, (Exception,), {})
    result = GroqProvider._to_provider_error(exc_type("boom"))
    assert result.retryable is expected


def test_error_classification_retryable_status_code():
    exc = Exception("rate limited")
    exc.status_code = 429  # type: ignore[attr-defined]
    result = GroqProvider._to_provider_error(exc)
    assert result.retryable is True


def test_complete_json_returns_content():
    provider = _make_provider()
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
    )
    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: fake_response))
    )
    assert provider.complete_json([{"role": "user", "content": "hi"}]) == '{"ok": true}'


def test_complete_json_rejects_empty_response():
    provider = _make_provider()
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="   "))]
    )
    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: fake_response))
    )
    with pytest.raises(ProviderError) as exc:
        provider.complete_json([{"role": "user", "content": "hi"}])
    assert exc.value.retryable is True


def test_complete_json_wraps_client_errors():
    provider = _make_provider()

    def _boom(**kwargs):
        err = RuntimeError("network down")
        err.status_code = 500  # type: ignore[attr-defined]
        raise err

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_boom))
    )
    with pytest.raises(ProviderError) as exc:
        provider.complete_json([{"role": "user", "content": "hi"}])
    assert exc.value.retryable is True


def test_retired_model_error_is_actionable():
    exc = Exception("Error code: 404 - The model `old-model` does not exist")
    exc.status_code = 404  # type: ignore[attr-defined]
    result = GroqProvider._to_provider_error(exc)
    assert result.retryable is False
    assert "GROQ_MODEL" in str(result) and "llm-judge health" in str(result)


def test_provider_errors_leave_out_account_ids():
    """Groq and OpenAI name the account in rate-limit errors, which a public demo shows."""
    message = (
        "Rate limit reached for model openai/gpt-oss-120b in organization "
        "org_01abcdefgh2345jkmnpq service tier on_demand on tokens per minute (TPM). "
        "Please try again in 5.2s."
    )
    error = GroqProvider._to_provider_error(type("RateLimitError", (Exception,), {})(message))
    assert "org_01abcdefgh2345jkmnpq" not in str(error)
    assert "tokens per minute" in str(error) and "gpt-oss-120b" in str(error)
    assert error.retryable and error.retry_after == pytest.approx(5.2)
    openai = shorten("Rate limit reached in organization org-AbCdEf0123456789 and proj_A1b2C3d4E5")
    assert "AbCdEf0123456789" not in openai and "A1b2C3d4E5" not in openai
    assert shorten("The org_chart field is missing") == "The org_chart field is missing"


def test_groq_sdk_retries_are_disabled():
    provider = GroqProvider(api_key="k", model="m")
    assert provider._client.max_retries == 0


def test_groq_json_mode_rejections_get_a_repair_retry():
    provider = GroqProvider(api_key="k", model="m")
    calls = {"n": 0, "always_fail": False}

    class JSONValidateFailed(Exception):
        status_code = 400
        body = {"error": {"code": "json_validate_failed", "failed_generation": "{broken"}}

    def create(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1 or calls["always_fail"]:
            raise JSONValidateFailed("Error code: 400 - json_validate_failed")
        content = json.dumps(make_pointwise_payload(("Helpfulness", 7)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    judge = Judge(provider=provider, settings=Settings(_env_file=None, max_retries=0))
    result = judge.evaluate_pointwise("t", "o")
    assert result.criteria[0].score == 7 and calls["n"] == 2

    calls["always_fail"] = True
    with pytest.raises(ResponseParsingError) as exc:
        Judge(
            provider=provider, settings=Settings(_env_file=None, max_parse_retries=0)
        ).evaluate_pointwise("t", "o")
    assert exc.value.raw_response == "{broken"
