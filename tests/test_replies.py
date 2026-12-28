"""The request/reply seam between the judge and its providers, and the log of one evaluation."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import groq
import httpx
import pytest

from llm_judge.cache import ResultCache
from llm_judge.calls import track_calls
from llm_judge.config import Settings, parse_prices
from llm_judge.datasets import DatasetRunner, summarize
from llm_judge.exceptions import LLMJudgeError, ProviderError
from llm_judge.experiments import (
    ExperimentStore,
    compare_runs,
    record_dataset_run,
    run_report,
)
from llm_judge.experiments.report import _run_section
from llm_judge.judge import Judge
from llm_judge.models import Usage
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
from llm_judge.reliability import measure_consistency

from .conftest import (
    FakeProvider,
    make_entry,
    make_payload,
    make_pointwise_payload,
    pairwise_records,
)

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


@pytest.mark.parametrize("parallel", [True, False])
def test_usage_counts_repairs_and_both_orders(parallel):
    judge = Judge(
        Reporting("not json", PAIRWISE),
        _settings(
            mitigate_position_bias=True,
            parallel_bias_runs=parallel,
            prices="reporting-model=0.5/2",
        ),
    )
    usage = judge.evaluate("t", "a", "b", "Helpfulness").metadata["usage"]
    # Two orders and one repair. The cost is per million tokens: 300 x 0.5 + 60 x 2.
    assert usage == {
        "calls": 3,
        "prompt_tokens": 300,
        "completion_tokens": 60,
        "calls_without_tokens": 0,
        "cost": 0.00027,
    }


def test_usage_says_when_a_server_reports_no_tokens():
    usage = Judge(FakeProvider(PAIRWISE), _settings(prices="fake-model=1/1")).evaluate(
        "t", "a", "b", "Helpfulness"
    )
    assert usage.metadata["usage"] == {
        "calls": 1,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "calls_without_tokens": 1,
    }


def test_replies_that_the_provider_rejects_still_count():
    bodies = [("cut", "length"), (json.dumps(PAIRWISE), "stop")]

    def handler(_):
        text, reason = bodies.pop(0)
        body = {
            "message": {"content": text},
            "done_reason": reason,
            "prompt_eval_count": 40,
            "eval_count": 7,
        }
        return httpx.Response(200, json=body)

    ollama = OllamaProvider("m", transport=httpx.MockTransport(handler))
    usage = Judge(ollama, _settings()).evaluate("t", "a", "b", "Helpfulness").metadata["usage"]
    assert (usage["calls"], usage["prompt_tokens"], usage["completion_tokens"]) == (2, 80, 14)

    class JSONValidateFailed(Exception):
        status_code = 400
        body = {"error": {"failed_generation": "{oops"}}

    groq, outcomes = _groq(), [JSONValidateFailed("json_validate_failed"), None]
    answer = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(PAIRWISE)))],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=9),
    )

    def create(**_):
        error = outcomes.pop(0)
        if error:
            raise error
        return answer

    groq._client.chat.completions.create = create
    usage = Judge(groq, _settings()).evaluate("t", "a", "b", "Helpfulness").metadata["usage"]
    # Groq rejects the first reply without saying what it cost.
    assert (usage["calls"], usage["calls_without_tokens"], usage["prompt_tokens"]) == (2, 1, 50)


def test_the_cost_is_left_out_unless_every_call_has_a_price():
    class Once(Reporting):
        def complete_request(self, request):
            if self.calls:
                raise ProviderError("quota")
            return super().complete_request(request)

    def judged(prices: str):
        chain = FallbackProvider(Once(PAIRWISE), [Reporting(PAIRWISE, model="backup-model")])
        settings = _settings(mitigate_position_bias=True, parallel_bias_runs=False, prices=prices)
        return Judge(chain, settings).evaluate("t", "a", "b", "Helpfulness").metadata["usage"]

    assert "cost" not in judged("")
    assert "cost" not in judged("reporting-model=1/1")
    assert judged("reporting-model=1/1, backup-model=2/2")["cost"] == pytest.approx(0.00036)


def test_concurrent_evaluations_count_only_their_own_calls():
    judge = Judge(Reporting(PAIRWISE), _settings(mitigate_position_bias=True))
    with ThreadPoolExecutor(8) as pool:
        results = list(
            pool.map(lambda i: judge.evaluate("t", f"a{i}", "b", "Helpfulness"), range(24))
        )
    assert [r.metadata["usage"]["calls"] for r in results] == [2] * 24


@pytest.mark.parametrize(("strategy", "calls"), [("round_robin", 3), ("pointwise", 3)])
def test_a_ranking_counts_the_calls_of_its_parts(strategy, calls):
    reply = PAIRWISE if strategy == "round_robin" else make_pointwise_payload(("Helpfulness", 7))
    chain = FallbackProvider(Down(), [Reporting(reply)])
    result = Judge(chain, _settings()).rank("t", ["a", "b", "c"], strategy=strategy)
    assert result.metadata["usage"]["calls"] == calls
    assert result.metadata["usage"]["prompt_tokens"] == 100 * calls
    assert len(result.metadata["fallback"]) == calls
    assert [w.code for w in result.warnings if w.code == "provider_fallback"]


def test_a_ranking_also_counts_the_comparisons_that_failed():
    judge = Judge(Reporting(PAIRWISE, "{}"), _settings(max_parse_retries=0, batch_max_workers=1))
    result = judge.rank("t", ["a", "b", "c"])
    assert len([m for m in result.matches if m.error]) == 2
    assert result.metadata["usage"]["calls"] == 3


def test_a_cached_result_used_nothing():
    judge = Judge(
        Reporting(PAIRWISE), _settings(prices="reporting-model=1/1"), cache=ResultCache(9)
    )
    first = judge.evaluate("t", "a", "b", "Helpfulness")
    again = judge.evaluate("t", "a", "b", "Helpfulness")
    assert first.metadata["usage"]["calls"] == 1
    assert again.metadata["cache_hit"] and again.metadata["usage"]["calls"] == 0
    # It leaves the total of a run as it is, cost included.
    parts = [Usage.model_validate(r.metadata["usage"]) for r in (first, again)]
    assert Usage.total(parts) == parts[0]


# --- prices ---------------------------------------------------------------------------------


def test_prices_are_read_per_model():
    assert parse_prices(" openai/gpt-oss-120b=0.15/0.60 , llama3.2:latest=0/0,") == {
        "openai/gpt-oss-120b": (0.15, 0.60),
        "llama3.2:latest": (0, 0),
    }
    assert parse_prices("") == {}


@pytest.mark.parametrize("text", ["m", "m=1", "=1/2", "m=1/x", "m=-1/2", "m=nan/1", "m=1/2/3"])
def test_a_price_that_cannot_be_read_is_refused(text):
    with pytest.raises(ValueError, match="JUDGE_PRICES entry"):
        _settings(prices=text)


# --- runs -----------------------------------------------------------------------------------


def _run(judge: Judge):
    records = pairwise_records(3)
    return DatasetRunner(judge, criteria=["Helpfulness"]).run(records)


def test_a_run_adds_up_its_rows(tmp_path):
    judge = Judge(Reporting(PAIRWISE), _settings(prices="reporting-model=1/1"))
    report = _run(judge)
    usage = summarize(report).usage
    assert usage is not None
    assert (usage.calls, usage.prompt_tokens, usage.completion_tokens) == (3, 300, 60)
    with ExperimentStore(tmp_path / "e.db") as store:
        run = record_dataset_run(store, report, judge)
        assert run.config["prices"] == "reporting-model=1/1"
        text = run_report(store, run.id)
    assert "| Judge calls | 3 judge calls, 300 tokens in and 60 out, cost 0.00036 |" in text
    # A row from an older version doesn't say, so the total isn't known.
    del report.outcomes[0].result.metadata["usage"]
    assert summarize(report).usage is None


# --- repeatable judging ---------------------------------------------------------------------


def _bodies(kind: str, **options) -> list[dict]:
    """What ``kind`` sends for a request with a seed, then for one without."""
    sent: list[dict] = []
    text = {"content": '{"ok": 1}'}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": text, "choices": [{"message": text}]})

    if kind == "groq":
        provider = GroqProvider(api_key="k", model="m", **options)
        provider._client = groq.Groq(
            api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler))
        )
    elif kind == "ollama":
        provider = OllamaProvider("m", transport=httpx.MockTransport(handler), **options)
    else:
        provider = OpenAICompatibleProvider(
            "http://server/v1", "m", transport=httpx.MockTransport(handler), **options
        )
    provider.complete_request(JudgeRequest(MESSAGES, seed=7))
    provider.complete_request(JudgeRequest(MESSAGES))
    return sent


@pytest.mark.parametrize("kind", ["groq", "openai_compatible"])
def test_seed_and_effort_are_sent_only_when_they_are_set(kind):
    seeded, plain = _bodies(kind)
    assert seeded["seed"] == 7 and "seed" not in plain
    assert "reasoning_effort" not in plain
    assert _bodies(kind, reasoning_effort="low")[1]["reasoning_effort"] == "low"


def test_ollama_has_its_own_names_for_seed_and_effort():
    seeded, plain = _bodies("ollama")
    assert seeded["options"] == {"temperature": 0.0, "seed": 7}
    assert plain["options"] == {"temperature": 0.0} and "think" not in plain
    assert _bodies("ollama", reasoning_effort="low")[1]["think"] == "low"
    assert _bodies("ollama", reasoning_effort="none")[1]["think"] is False


class Seeds(Reporting):
    """Notes the seed of every request, and reports a model build that depends on it."""

    def __init__(self, reply: dict) -> None:
        super().__init__(reply)
        self.seeds: list[int | None] = []

    def complete_request(self, request):
        self.seeds.append(request.seed)
        reply = super().complete_request(request)
        return replace(reply, fingerprint=f"fp_{(request.seed or 0) % 2}")


def test_the_consistency_check_gives_every_sample_its_own_seed():
    # One seed for all of them would show a judge that never varies.
    provider = Seeds(PAIRWISE)
    judge = Judge(provider, _settings(seed=40, temperature=0.7))
    measure_consistency(judge, "t", output_a="a", output_b="b", samples=4)
    assert sorted(provider.seeds) == [40, 41, 42, 43]
    assert judge.settings.seed == 40
    judge.evaluate("t", "a", "b", "Helpfulness")
    assert provider.seeds[-1] == 40
    unseeded = Seeds(PAIRWISE)
    measure_consistency(Judge(unseeded, _settings()), "t", output="o", criteria="Helpfulness")
    assert set(unseeded.seeds) == {None}


def test_the_models_builds_are_recorded(tmp_path):
    judge = Judge(Seeds(PAIRWISE), _settings(seed=1, reasoning_effort=" High "))
    assert judge.evaluate("t", "a", "b", "Helpfulness").metadata["fingerprints"] == ["fp_1"]
    assert (
        "fingerprints"
        not in Judge(Reporting(PAIRWISE), _settings())
        .evaluate("t", "a", "b", "Helpfulness")
        .metadata
    )
    report = _run(judge)
    assert summarize(report).fingerprints == {"fp_1": 3}
    with ExperimentStore(tmp_path / "e.db") as store:
        run = record_dataset_run(store, report, judge)
        assert run.config["settings"]["seed"] == 1
        assert run.config["settings"]["reasoning_effort"] == "high"
        assert "`fp_1`: 3 row(s)" in run_report(store, run.id)
        # Groq gives another id on nearly every call, which listed a build for every row.
        many = {f"fp_{i}": 1 for i in range(40)}
        run = run.model_copy(update={"summary": {**run.summary, "fingerprints": many}})
        text = "\n".join(_run_section(run))
        assert "| 40 different ones," in text and "fp_7" not in text
        eager = Judge(Seeds(PAIRWISE), _settings(seed=2, reasoning_effort="low"))
        other = record_dataset_run(store, _run(eager), eager)
        [warning] = compare_runs(store, run.id, other.id).warnings
    assert "reasoning effort (high vs low)" in warning  # another seed is no other setup


def test_a_checkpoint_is_not_resumed_with_another_seed_or_effort(tmp_path):
    def judged(resume: bool, **changes) -> int:
        provider = Reporting(PAIRWISE)
        DatasetRunner(
            Judge(provider, _settings(**changes)),
            criteria=["Helpfulness"],
            checkpoint=tmp_path / "c.jsonl",
            resume=resume,
        ).run(pairwise_records(2))
        return provider.calls

    assert judged(False, seed=1) == 2
    assert judged(True, seed=1) == 0
    for changes in ({"seed": 2}, {}, {"seed": 1, "reasoning_effort": "low"}):
        with pytest.raises(LLMJudgeError, match="different"):
            judged(True, **changes)


def test_a_blank_seed_is_no_seed():
    assert _settings(seed="").seed is None
    assert _settings(seed=" 7 ").seed == 7
