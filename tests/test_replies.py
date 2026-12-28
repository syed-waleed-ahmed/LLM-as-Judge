"""The request/reply seam between the judge and its providers, and the log of one evaluation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from llm_judge.calls import track_calls
from llm_judge.config import Settings
from llm_judge.exceptions import ProviderError
from llm_judge.judge import Judge
from llm_judge.parsing import extract_json_object
from llm_judge.providers import (
    CallBudget,
    FallbackProvider,
    GroqProvider,
    JudgeReply,
    JudgeRequest,
    OllamaProvider,
    OpenAICompatibleProvider,
    QuotaProvider,
    RequestProvider,
)
from llm_judge.providers.base import complete

from .conftest import FakeProvider, make_entry, make_payload

MESSAGES = [{"role": "user", "content": "judge this"}]
PAIRWISE = make_payload(make_entry("Helpfulness", 8, 4))


class Reporting(RequestProvider):
    """A provider that reports what a server would, scripted as (text, finish reason)."""

    name = "reporting"

    def __init__(self, *texts: dict | str, model: str = "reporting-model") -> None:
        self.model = model
        self.texts = [t if isinstance(t, str) else json.dumps(t) for t in texts]
        self.calls = 0

    def complete_request(self, request: JudgeRequest) -> JudgeReply:
        self.calls += 1
        text = self.texts[min(self.calls, len(self.texts)) - 1]
        return JudgeReply(text, self.name, self.model, prompt_tokens=100, completion_tokens=20)


class Down:
    name, model = "down", "down-model"

    def complete_json(self, messages):
        raise ProviderError("503")


def _settings(**changes) -> Settings:
    return Settings(_env_file=None, groq_api_key="test-key", max_retries=0, **changes)


def _groq() -> GroqProvider:
    provider = GroqProvider(api_key="k", model="m")
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content='{"ok": 1}'), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=3),
        system_fingerprint="fp_1",
    )
    completions = SimpleNamespace(create=lambda **_: reply)
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return provider


def _ollama() -> OllamaProvider:
    body = {
        "message": {"content": ' {"ok": 1}\n'},
        "done_reason": "stop",
        "prompt_eval_count": 11,
        "eval_count": 3,
    }
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    return OllamaProvider("m", transport=transport)


def _compatible() -> OpenAICompatibleProvider:
    body = {
        "choices": [{"message": {"content": '{"ok": 1}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3},
        "system_fingerprint": "fp_1",
    }
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    return OpenAICompatibleProvider("http://server/v1", "m", transport=transport)


# --- providers ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "fingerprint"), [(_groq, "fp_1"), (_ollama, None), (_compatible, "fp_1")]
)
def test_a_reply_carries_what_the_server_reported(build, fingerprint):
    provider = build()
    expected = JudgeReply('{"ok": 1}', provider.name, "m", 11, 3, "stop", fingerprint)
    # The same through both wrappers, and the plain interface still returns the text.
    wrapped = QuotaProvider(FallbackProvider(provider, [Down()]), [CallBudget(9)])
    assert complete(provider, JudgeRequest(MESSAGES)) == expected
    assert complete(wrapped, JudgeRequest(MESSAGES)) == expected
    assert wrapped.complete_json(MESSAGES) == '{"ok": 1}'
    assert provider.usage.snapshot() == {
        "requests": 3,
        "prompt_tokens": 33,
        "completion_tokens": 9,
    }


def test_a_plain_provider_still_works_alone_and_inside_both_wrappers():
    plain = FakeProvider(PAIRWISE)  # knows nothing but complete_json, like existing plugins
    for provider in (
        plain,
        QuotaProvider(plain, [CallBudget(9)]),
        FallbackProvider(plain, [Down()]),
        QuotaProvider(FallbackProvider(Down(), [plain]), [CallBudget(9)]),
    ):
        reply = complete(provider, JudgeRequest(MESSAGES))
        assert reply == JudgeReply(json.dumps(PAIRWISE), "fake", "fake-model")
        result = Judge(provider, _settings()).evaluate("t", "a", "b", "Helpfulness")
        assert result.overall_winner.value == "A"


def test_an_overridden_complete_json_is_the_one_that_is_called():
    class Guarded(Reporting):
        def complete_json(self, messages):
            return super().complete_json(messages).replace("x", "y")

    assert complete(Guarded("x"), JudgeRequest(MESSAGES)).text == "y"
    patched = Reporting("x")
    patched.complete_json = lambda messages: "patched"  # type: ignore[method-assign]
    assert complete(patched, JudgeRequest(MESSAGES)).text == "patched"
    assert complete(Reporting("x"), JudgeRequest(MESSAGES)).text == "x"


# --- the calls of one evaluation ------------------------------------------------------------


def test_every_call_of_an_evaluation_is_logged_once():
    provider = Reporting("not json", PAIRWISE)  # one repair retry
    with track_calls() as calls:
        Judge(provider, _settings()).complete_and_parse(MESSAGES, extract_json_object)
    assert calls.judges() == ["reporting-model"]
    assert len(calls.replies) == provider.calls
