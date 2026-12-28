"""One log line per evaluation, running totals, and no texts in either."""

from __future__ import annotations

import io
import json
import logging
import sys

import pytest

from llm_judge import Criterion, Judge
from llm_judge.config import Settings
from llm_judge.datasets import DatasetRunner
from llm_judge.exceptions import ProviderError, ResponseParsingError
from llm_judge.jobs import JobManager
from llm_judge.logging_config import configure_logging, log_context
from llm_judge.providers.base import JudgeReply, RequestProvider

from .conftest import (
    FakeProvider,
    FlakyProvider,
    FnProvider,
    make_entry,
    make_payload,
    make_pointwise_payload,
    pairwise_records,
)

SECRETS = ("the task of Mr Smith", "Mr Smith is unwell", "Mr Smith is well", "Smith reads better")


class Counting(RequestProvider):
    """Reports 100 tokens in and 10 out for each call."""

    name = "counting"
    model = "counting-1"

    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def complete_request(self, request):
        return JudgeReply(json.dumps(self.payload), self.name, self.model, 100, 10)


@pytest.fixture
def log(capsys):
    """What a program that logs JSON writes, as a function that parses the lines so far."""
    lines = []

    def read():
        lines.extend(json.loads(line) for line in capsys.readouterr().err.splitlines())
        return lines

    configure_logging("INFO", "json")
    yield read
    configure_logging("INFO")


def _evaluations(lines):
    return [line for line in lines if line.get("event") == "evaluation"]


def _settings(**changes):
    return Settings(_env_file=None, **{"max_retries": 1, "max_parse_retries": 0, **changes})


def _provider_error(retryable=False):
    def fail(messages):
        raise ProviderError("a message about Mr Smith is unwell", retryable=retryable)

    return FnProvider(fail)


def _payload():
    entry = make_entry("Clarity", 8, 5)
    entry["explanation_a"] = SECRETS[3]
    return make_payload(entry)


def test_an_evaluation_is_one_line_that_leaves_the_texts_out(log):
    judge = Judge(Counting(_payload()), _settings(mitigate_position_bias=True))
    result = judge.evaluate(*SECRETS[:3], "Clarity")

    [line] = _evaluations(log())
    assert line["evaluation_id"] == result.metadata["evaluation_id"]
    assert (line["mode"], line["outcome"]) == ("pairwise", "ok")
    assert (line["provider"], line["model"]) == ("counting", "counting-1")
    assert (line["calls"], line["prompt_tokens"], line["completion_tokens"]) == (2, 200, 20)
    assert line["latency_seconds"] >= 0
    assert not any(secret in json.dumps(log()) for secret in SECRETS)


def test_every_way_to_judge_has_its_mode(log):
    judge = Judge(FakeProvider(make_pointwise_payload(("Clarity", 8))), _settings())
    judge.evaluate_pointwise("t", "o", "Clarity")
    judge.evaluate_reference("t", "o", "r", "Clarity")
    rag = {
        "claims": [],
        "contexts": [{"context_id": 1, "relevant": True}],
        "answer_relevance": {"score": 8, "reason": ""},
    }
    Judge(FakeProvider(rag), _settings()).evaluate_rag("q", ["passage"], "a")
    assert [line["mode"] for line in _evaluations(log())] == ["pointwise", "reference", "rag"]


def test_a_failed_evaluation_is_logged_and_counted_by_the_type_of_its_error(log):
    judge = Judge(_provider_error(), _settings())
    with pytest.raises(ProviderError):
        judge.evaluate_pointwise("t", "o", "Clarity")
    [line] = _evaluations(log())
    assert line["outcome"] == "ProviderError"
    assert "Smith" not in json.dumps(line)
    assert judge.activity().failed == {"ProviderError": 1}


def test_a_reply_of_the_wrong_shape_is_not_quoted_in_the_error_or_the_log(log):
    """Pydantic's own message quoted the value, which is the judge's words about the output."""
    entry = make_entry("Clarity", 8, 5)
    entry["output_a_score"] = SECRETS[3]
    judge = Judge(FakeProvider(make_payload(entry)), _settings())
    outcome = DatasetRunner(judge, ["Clarity"]).run(pairwise_records(1)).outcomes[0]
    assert "criteria.0.output_a_score: Input should be a valid number" in outcome.error
    assert SECRETS[3] not in outcome.error
    assert SECRETS[3] not in json.dumps(log())

    grade = make_pointwise_payload(("Clarity", 8))
    grade["criteria"][0]["score"] = SECRETS[3]
    with pytest.raises(ResponseParsingError) as caught:
        Judge(FakeProvider(grade), _settings()).evaluate_pointwise("t", "o", "Clarity")
    assert SECRETS[3] not in str(caught.value)


def test_a_sentence_in_place_of_a_criterion_name_is_cut(log):
    sentence = "Clarity, because the patient record that output A quotes says that " + SECRETS[1]
    judge = Judge(FakeProvider(make_payload(make_entry(sentence, 8, 5))), _settings())
    with pytest.raises(ResponseParsingError, match="unexpected criterion 'Clarity") as caught:
        judge.evaluate("t", "a", "b", "Clarity")
    assert SECRETS[1] not in str(caught.value)


def test_the_totals_cover_copies_of_the_judge_and_failed_calls(log):
    judge = Judge(Counting(_payload()), _settings())
    judge.evaluate("t", "a", "b", "Clarity")
    judge.with_settings(mitigate_position_bias=True).evaluate("t", "a", "b", "Clarity")
    with pytest.raises(ResponseParsingError):  # the reply is about another criterion
        judge.evaluate("t", "a", "b", Criterion(name="Tone", description="d"))
    activity = judge.activity()
    assert (activity.evaluations, activity.failed) == (3, {"ResponseParsingError": 1})
    assert (activity.usage.calls, activity.usage.prompt_tokens) == (4, 400)


def test_an_answer_from_the_cache_is_not_an_evaluation(log):
    judge = Judge(Counting(_payload()), _settings(cache_size=5, temperature=0))
    first = judge.evaluate("cached once", "a", "b", "Clarity")
    again = judge.evaluate("cached once", "a", "b", "Clarity")
    assert again.metadata["cache_hit"] is True
    assert again.metadata["evaluation_id"] == first.metadata["evaluation_id"]
    assert judge.activity().evaluations == 1


def test_a_ranking_is_counted_by_its_comparisons(log):
    judge = Judge(Counting(_payload()), _settings())
    judge.rank("t", ["a", "b", "c"], "Clarity")
    assert [line["mode"] for line in _evaluations(log())] == ["pairwise"] * 3


def test_lines_from_a_job_name_the_job(log):
    judge = Judge(Counting(_payload()), _settings())
    jobs = JobManager()

    def run(rows, stop, progress):
        return DatasetRunner(judge, ["Clarity"], max_workers=2, stop_event=stop).run(rows)

    job, _ = jobs.submit(pairwise_records(3), "pairwise", run, payload={})
    assert job.wait(10)
    jobs.shutdown()
    assert [line["job_id"] for line in _evaluations(log())] == [job.id] * 3


def test_lines_of_the_same_evaluation_share_its_id(log, monkeypatch):
    """A retry can be traced to the result it belongs to, also from another thread."""
    monkeypatch.setattr("llm_judge.judge._sleep", lambda seconds: None)
    flaky = FlakyProvider(_payload(), fail_times=1)
    judge = Judge(flaky, _settings(max_retries=2, mitigate_position_bias=True))
    result = judge.evaluate("t", "a", "b", "Clarity")
    [retry] = [line for line in log() if "Retrying" in line.get("message", "")]
    assert retry["evaluation_id"] == result.metadata["evaluation_id"]


def test_json_lines_carry_the_level_the_time_and_an_exception(log):
    logger = logging.getLogger("llm_judge.test")
    with log_context(request_id="r1"):
        try:
            raise ValueError("oops")
        except ValueError:
            logger.exception("It %s", "failed")
    logger.info("later")
    failed, later = log()
    assert (failed["level"], failed["logger"]) == ("ERROR", "llm_judge.test")
    assert (failed["message"], failed["request_id"]) == ("It failed", "r1")
    assert "ValueError: oops" in failed["exception"]
    assert failed["time"].endswith("+00:00")
    assert "request_id" not in later


def test_a_text_log_leaves_out_the_line_of_each_evaluation(monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    configure_logging("INFO")
    logging.getLogger("llm_judge.test").info("hello")
    Judge(Counting(_payload()), _settings()).evaluate("t", "a", "b", "Clarity")
    assert "INFO     llm_judge.test: hello" in stream.getvalue()
    assert "evaluation" not in stream.getvalue()
