"""The Overview and Analytics pages over recorded runs."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest

from dashboard.activity import recent_series
from llm_judge import Judge
from llm_judge.config import Settings
from llm_judge.datasets import DatasetRunner, PairwiseRecord, PointwiseRecord
from llm_judge.exceptions import ProviderError
from llm_judge.experiments import ExperimentStore, RunInfo, record_dataset_run
from llm_judge.providers import JudgeReply, JudgeRequest, RequestProvider

from .conftest import make_entry, make_payload, make_pointwise_payload
from .test_app import APP, _open, app  # noqa: F401  (a fixture)

Fn = Callable[[str], dict[str, Any]]


class Reporting(RequestProvider):
    """A judge that also reports tokens, as a real server does."""

    name, model = "groq", "openai/gpt-oss-120b"

    def __init__(self, fn: Fn) -> None:
        self.fn = fn

    def complete_request(self, request: JudgeRequest) -> JudgeReply:
        text = json.dumps(self.fn(request.messages[-1]["content"]))
        return JudgeReply(text, self.name, self.model, prompt_tokens=600, completion_tokens=100)


@pytest.fixture
def store(tmp_path):
    with ExperimentStore(str(tmp_path / "experiments.db")) as opened:
        yield opened


@pytest.fixture
def start(tmp_path, monkeypatch, store):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_DB_PATH", str(tmp_path / "experiments.db"))

    def run(page: str = "overview") -> AppTest:
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()
        assert not at.exception, at.exception
        return at if page == "overview" else _open(at, page)

    return run


def _record(store, records: Sequence[Any], fn: Fn, name: str, **where: Any) -> RunInfo:
    judge = Judge(Reporting(fn), Settings(_env_file=None, provider="mock", max_retries=0))
    report = DatasetRunner(judge, ["Clarity"]).run(records)
    return record_dataset_run(store, report, judge, name=name, **where)


def _graded(
    store,
    score: float,
    name: str,
    experiment: str = "bot",
    *,
    output: str | None = None,
    **where: Any,
) -> RunInfo:
    """Six graded rows around ``score``. Their outputs hold the run's name, or ``output``."""
    word = output or name
    records = [
        PointwiseRecord(id=f"q{i}", task_description=f"Task {i}", output=f"{word} {i}")
        for i in range(6)
    ]

    def fn(text: str) -> dict[str, Any]:
        row = next(i for i in range(6) if f"{word} {i}" in text)
        return make_pointwise_payload(("Clarity", score + 0.1 * (row % 3)))

    return _record(store, records, fn, name, experiment=experiment, **where)


def _pairs(n: int, **fields: Any) -> list[PairwiseRecord]:
    return [
        PairwiseRecord(
            id=f"p{i}",
            task_description=f"Task {i}",
            output_a=f"left {i}",
            output_b="right side",
            **fields,
        )
        for i in range(n)
    ]


def _links(at: AppTest) -> dict[str, str]:
    """The page links in the page itself, by label, with the query they carry."""
    return {link.proto.label: link.proto.query_string for link in at.main.get("page_link")}


def test_the_overview_shows_recent_runs_and_what_in_them_needs_a_look(start, store):
    def fn(text: str) -> dict[str, Any]:
        if "left 3" in text:
            raise ProviderError("The server is down.", retryable=False)
        return make_payload(make_entry("Clarity", 9, 2))

    records = _pairs(4)
    records[0] = records[0].model_copy(
        update={"output_a": "right side"}
    )  # equal texts, yet one wins
    records[1] = records[1].model_copy(update={"output_a": "right side"})
    run = _record(store, records, fn, "First *try*")
    at = start()
    assert at.title[0].value == "Overview"
    links = _links(at)
    assert links["**First \\*try\\***"] == f"id={run.id}"
    assert links["1 failed"] == f"id={run.id}&view=failed"
    assert links["2 flagged"] == f"run={run.id}&queue=doubtful"
    figures = {m.label: m.value for m in at.metric}
    assert figures["Rows judged"] == "3" and figures["Rows without a verdict"] == "1"
    assert figures["Tokens"] == "2,100"
    store.save_review(run.id, "p0", verdict="tie")
    assert "1 flagged" in _links(start())  # a reviewed row no longer waits


def test_two_runs_have_no_trend_line(start, store):
    """It fills its box, so a change of 0.001 between two runs looked like a steep one."""
    for score in (5.0, 5.01):
        _graded(store, score, f"v{score}")
    bot = next(m for m in start().metric if m.label == "bot")
    assert bot.delta and not bot.proto.chart_data


def test_a_change_is_colored_only_when_it_counts(start, store):
    for score in (5.0, 5.1, 8.0):
        _graded(store, score, f"v{score}")
    at = start()
    bot = next(m for m in at.metric if m.label == "bot")
    assert (bot.value, bot.delta) == ("0.789", "+0.322")
    assert bot.proto.color == bot.proto.MetricColor.GREEN
    assert any("Better than the run before" in c.value for c in at.caption)
    assert _links(at)["Compare the last two runs"].startswith("baseline=")
    assert len(bot.proto.chart_data) == 3

    _graded(store, 8.05, "v8.05")
    at = start()
    bot = next(m for m in at.metric if m.label == "bot")
    assert bot.delta.startswith("+0.00")
    assert bot.proto.color == bot.proto.MetricColor.GRAY
    assert any("No clear change since the run before" in c.value for c in at.caption)


def test_only_runs_over_the_same_rows_make_a_series(store):
    for name in ("qa", "code"):
        _graded(store, 5, f"{name} 1", "benchmarks", dataset_source=f"sample:{name}")
    _graded(store, 6, "qa 2", "benchmarks", dataset_source="sample:qa")
    _graded(store, 6, "One question", "playground")
    _graded(store, 6, "No experiment", None)
    _record(
        store,
        _pairs(2),
        lambda _: make_payload(make_entry("Clarity", 8, 4)),
        "pairs",
        experiment="bot",
    )
    _graded(store, 6, "graded", "bot")
    series = recent_series(store.list_runs(), 10)
    assert [(s.name, [r.name for r in s.runs]) for s in series] == [
        ("benchmarks: qa", ["qa 1", "qa 2"]),  # the only one with something to compare
        ("bot (pointwise)", ["graded"]),
        ("bot (pairwise)", ["pairs"]),
        ("benchmarks: code", ["code 1"]),
    ]
    assert series[2].scores == [pytest.approx(4 / 9, abs=0.001)]  # A's lead


def test_a_link_opens_a_run_at_a_group_of_its_rows(start, store):
    def fn(text: str) -> dict[str, Any]:
        if "left 1" in text:
            raise ProviderError("The server is down.", retryable=False)
        return make_payload(make_entry("Clarity", 9, 2))

    run = _record(store, _pairs(3), fn, "Linked")
    at = start()
    at.query_params["id"] = run.id
    at.query_params["view"] = "failed"
    _open(at, "run")
    assert at.session_state["run:view"] == "failed"
    assert any("Row 1 of 1" in m.value for m in at.markdown)
    at.query_params["view"] = "nonsense"
    _open(_open(at, "about"), "run")
    assert at.session_state["run:view"] == "all"


def test_analytics_shows_agreement_with_people_over_time(start, store):
    for votes in ("A", "A|B"):
        _record(
            store,
            _pairs(4, human_winner=votes),
            lambda _: make_payload(make_entry("Clarity", 9, 2)),
            f"labels {votes}",
        )
    _record(store, _pairs(2), lambda _: make_payload(make_entry("Clarity", 9, 2)), "no labels")
    at = start("analytics")
    at.session_state["an:tab"] = "Agreement with people"
    at.run()
    assert not at.exception, at.exception
    figure = json.loads(at.get("plotly_chart")[0].proto.spec)
    judge = next(trace for trace in figure["data"] if trace["name"] == "Judge")
    assert judge["y"] == [1.0, 0.5]
    table = at.dataframe[0].value
    assert list(table["votes"]) == [4, 8] and list(table["run"]) == ["labels A", "labels A|B"]


def _scored(store, scores: Sequence[str | None], name: str) -> RunInfo:
    """A graded run in which the judge gives each output one point more than the last."""
    records = [
        PointwiseRecord(id=f"q{i}", task_description=f"Task {i}", output=f"o{i}", human_score=score)
        for i, score in enumerate(scores)
    ]
    grade = re.compile(r"\no(\d)\n")
    return _record(
        store,
        records,
        lambda text: make_pointwise_payload(("Clarity", 1 + int(grade.search(text)[1]))),
        name,
        experiment="graded",
    )


def test_analytics_shows_how_grades_follow_human_scores(start, store):
    _scored(store, [None] * 6, "no labels")
    _scored(store, ["0", "0.2", "0.4", "0.6", "0.8", "1"], "same order")
    _scored(store, ["1", "0.8"], "two labels")
    at = start("analytics")
    at.session_state["an:tab"] = "Agreement with people"
    at.run()
    assert not at.exception, at.exception
    [chart] = at.get("plotly_chart")
    assert json.loads(chart.proto.spec)["data"][0]["y"] == [1.0]  # two rows have no correlation
    table = at.dataframe[0].value.set_index("run")
    assert list(table.index) == ["same order", "two labels"]
    assert table["number"].to_list()[0] == 1 and table["number"].isna().to_list() == [False, True]


@pytest.mark.parametrize("kind", ["graded", "pairwise", "unlabelled"])
def test_a_run_shows_its_agreement_with_people(start, store, kind):
    if kind == "graded":
        run = _scored(store, ["0", "0.2", "0.4", "0.6", "0.8", "1"], "labelled")
    else:
        extra = {"human_winner": "A|B"} if kind == "pairwise" else {}
        payload = make_payload(make_entry("Clarity", 9, 2))
        run = _record(store, _pairs(4, **extra), lambda _: payload, "pairs")
    at = start()
    at.query_params["id"] = run.id
    _open(at, "run")
    tabs = [tab.label for tab in at.tabs]
    assert ("Agreement with people" in tabs) is (kind != "unlabelled")
    figures = {m.label: m.value for m in at.metric}
    assert figures.get("Agreement with human votes") == ("50.0%" if kind == "pairwise" else None)
    if kind == "graded":
        at.number_input(key="run:pass").set_value(0.5).run()
        assert not at.exception, at.exception
        measures = {m for d in at.dataframe if "Measure" in d.value for m in d.value["Measure"]}
        assert {"Rank correlation with people", "Fails what people fail"} <= measures


def test_analytics_shows_time_tokens_and_why_rows_failed(start, store):
    def fn(text: str) -> dict[str, Any]:
        if "left 1" in text or "left 2" in text:
            raise ProviderError(f"HTTP 503 for request {text.count('a')}x9", retryable=False)
        return make_payload(make_entry("Clarity", 9, 2))

    _record(store, _pairs(3), fn, "half down")
    at = start("analytics")
    at.session_state["an:tab"] = "Time and tokens"
    at.run()
    assert not at.exception, at.exception
    effort, reasons = (frame.value for frame in at.dataframe)
    assert effort.loc[0, ["rows", "without", "calls", "tokens_in"]].tolist() == [3, 2, 1, 600]
    assert list(reasons["rows"]) == [2]
    assert reasons.loc[0, "reason"].startswith("HTTP 503 for request")
    assert any("1 judge call, 600 tokens in and 100 out" in m.value for m in at.markdown)


def test_a_run_choice_that_the_filters_hide_is_replaced(start, store):
    _graded(store, 5, "old", "one")
    newest = _graded(store, 5, "new", "two")
    at = start("analytics")
    at.session_state["an:tab"] = "Scores"
    at.run()
    assert at.selectbox(key="an:dist").value == newest.id
    at.selectbox(key="an:scope").select("one").run()
    assert not at.exception
    assert at.selectbox(key="an:dist").value != newest.id


def test_reliability_links_to_the_rows_where_two_judges_differ(start, store):
    first = _graded(store, 5, "first", output="answer")
    second = _graded(store, 7, "second", output="answer")
    links = _links(start("reliability"))
    query = links["See the rows where they differ"]
    assert first.id in query and second.id in query


def test_reliability_pairs_no_rows_of_two_runs_over_other_outputs(start, store):
    """Two versions of a model are not two judges: their rows share ids and tasks, not texts."""
    _graded(store, 5, "first")
    _graded(store, 7, "second")
    at = start("reliability")
    assert "See the rows where they differ" not in _links(at)
    assert any("other texts" in caption.value for caption in at.caption)
