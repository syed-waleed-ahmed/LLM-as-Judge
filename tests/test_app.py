"""Dashboard smoke and flow tests with Streamlit's headless AppTest harness.

Each test runs in a temporary directory with its own database and no .env file,
using the offline mock judge, so nothing touches the network.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard import charts
from dashboard.text import plain
from llm_judge import Judge, reliability
from llm_judge.config import Settings
from llm_judge.datasets import SAMPLE_DATASETS, DatasetRunner, PairwiseRecord, load_sample
from llm_judge.exceptions import ProviderError
from llm_judge.experiments import (
    ExperimentStore,
    RunInfo,
    StoreUnavailableError,
    record_dataset_run,
)
from llm_judge.providers import MockProvider, registry

from .conftest import FnProvider, make_entry, make_payload

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
PAGES = [
    "overview",
    "playground",
    "datasets",
    "benchmarks",
    "rag",
    "agents",
    "experiments",
    "run",
    "compare",
    "review",
    "analytics",
    "reliability",
    "profiles",
    "settings",
    "about",
]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no developer .env, so no live judge
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr("dashboard.results._DOUBLE_CLICK_SECONDS", 0)  # tests click faster
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def _open(at: AppTest, page: str) -> AppTest:
    at.switch_page(f"dashboard/views/{page}.py")
    # A browser no longer sends the old page's inputs once another page opens; AppTest would.
    at.main.children.clear()
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(app, page):
    _open(app, page)
    assert app.title[0].value


@pytest.mark.parametrize("page", ["playground", "datasets", "benchmarks", "profiles"])
def test_pages_open_when_one_criterion_is_the_limit(page, tmp_path, monkeypatch):
    """A page's own choice of two criteria was more than its picker takes then."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setenv("JUDGE_MAX_CRITERIA", "1")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    _open(at, page)
    pickers = [m for m in at.multiselect if m.label == "Criteria"]
    assert all(len(m.value) <= 1 for m in pickers)


def test_a_longer_choice_than_the_limit_is_cut_to_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_MAX_CRITERIA", "2")

    def script():
        import streamlit as st

        from dashboard.inputs import criteria_picker, fill

        if "filled" not in st.session_state:  # as a judge profile from another server would
            st.session_state["filled"] = True
            fill("x:criteria", ["Helpfulness", "Conciseness", "Creativity"])
        chosen = criteria_picker("x", default=["Helpfulness"], from_profile=False)
        st.write(",".join(c.name for c in chosen))

    at = AppTest.from_function(script, default_timeout=60)
    at.run()
    assert not at.exception
    assert at.markdown[-1].value == "Helpfulness,Conciseness"
    assert "first 2 of 3" in at.toast[0].value
    at.run()
    assert not at.exception and not at.toast


def test_overview_explains_the_mock_judge(app):
    assert app.title[0].value == "LLM-as-Judge"
    assert any("offline mock judge" in i.value for i in app.info)
    assert app.session_state["judge_mode"] == "mock"


def test_playground_compares_two_outputs(app):
    _open(app, "playground")
    app.text_area(key="pw:task").set_value("Explain what an API is to a non-technical reader")
    app.text_area(key="pw:a").set_value(
        "An API is like a waiter: it takes your request to the kitchen and brings back what "
        "you asked for, so you never need to know how the kitchen works."
    )
    app.text_area(key="pw:b").set_value("An interface.")
    app.button(key="pw:run").click().run()
    assert not app.exception
    assert any("preferred overall" in s.value or "tie" in s.value for s in app.subheader)


def test_playground_applies_judge_instructions(app):
    _open(app, "playground")
    app.text_area(key="pw:task").set_value("Explain recursion")
    app.text_area(key="pw:a").set_value("A function that calls itself, with a base case.")
    app.text_area(key="pw:b").set_value("Stuff repeats.")
    app.text_area(key="pw:instructions").set_value("Penalise answers without a base case.")
    app.button(key="pw:run").click().run()
    assert not app.exception
    # The app test runs the mock judge, which can't follow instructions, and says so.
    assert any("mock judge ignores instructions" in c.value for c in app.caption)


def test_playground_validates_inputs(app):
    _open(app, "playground")
    app.button(key="pw:run").click().run()
    assert any("Fill in the task and both outputs" in e.value for e in app.error)


def test_playground_reference_and_grading(app):
    _open(app, "playground")
    app.text_area(key="ref:task").set_value("When did Apollo 11 land?")
    app.text_area(key="ref:output").set_value("Apollo 11 landed in 1969.")
    app.text_area(key="ref:reference").set_value("Apollo 11 landed on 20 July 1969.")
    app.button(key="ref:run").click().run()
    assert not app.exception
    assert any("Reference grading" in s.value for s in app.subheader)

    app.text_area(key="pt:task").set_value("Explain DNS briefly")
    app.text_area(key="pt:output").set_value("DNS translates domain names into IP addresses.")
    app.button(key="pt:run").click().run()
    assert any("Pointwise grading" in s.value for s in app.subheader)


def test_benchmark_runs_are_recorded_and_comparable(app):
    _open(app, "benchmarks")
    app.button(key="bm:run").click().run()
    assert not app.exception
    assert any("not an LLM" in c.value for c in app.caption)
    # The first benchmark grades outputs on their own, so there is nothing to win.
    assert list(app.dataframe[0].value.columns) == ["Model", "Rows", "Mean overall score"]
    app.button(key="bm:run").click().run()  # a second run to compare against

    _open(app, "compare")
    newest, before = _runs()
    assert app.selectbox(key="cmp:base").value == before.id
    assert app.selectbox(key="cmp:cand").value == newest.id
    assert any("No significant change" in i.value for i in app.info)
    assert app.get("download_button")


def _runs() -> list[RunInfo]:
    """The runs in the app's database, newest first."""
    with ExperimentStore("experiments.db") as store:
        return store.list_runs()


def _select(at: AppTest, table: str, *rows: int) -> AppTest:
    """Tick rows of a table, as the visitor's browser reports it."""
    at.session_state[table] = {"selection": {"rows": list(rows), "columns": [], "cells": []}}
    at.run()
    assert not at.exception, at.exception
    return at


def _record_benchmarks(at: AppTest, *names: str) -> list[RunInfo]:
    _open(at, "benchmarks")
    for name in names:
        at.selectbox(key="bm:name").select(name).run()
        at.button(key="bm:run").click().run()
    return _runs()


def test_the_selection_decides_what_can_be_done_with_runs(app):
    _record_benchmarks(app, "safety", "general_qa", "safety")
    _open(app, "experiments")

    def enabled() -> list[str]:
        keys = ("ex:open", "ex:compare", "ex:delete")
        return [key for key in keys if not app.button(key=key).disabled]

    assert enabled() == []
    _select(app, "ex:runs", 0)
    assert enabled() == ["ex:open", "ex:delete"]
    _select(app, "ex:runs", 0, 1)  # of two kinds
    assert enabled() == ["ex:delete"]
    _select(app, "ex:runs", 2, 0)
    assert enabled() == ["ex:compare", "ex:delete"]
    app.button(key="ex:compare").click().run()
    newest, _, oldest = _runs()
    assert app.title[0].value == "Compare runs"
    assert app.selectbox(key="cmp:base").value == oldest.id  # whichever was ticked first
    assert app.selectbox(key="cmp:cand").value == newest.id
    app.button(key="cmp:swap").click().run()
    assert app.selectbox(key="cmp:base").value == newest.id


def test_a_selection_follows_the_run_when_a_filter_moves_it(app):
    """Streamlit keeps row numbers, so a filter would have moved the tick to another run."""
    _record_benchmarks(app, "safety", "general_qa", "summarization")
    _open(app, "experiments")
    _select(app, "ex:runs", 2)
    app.text_input(key="ex:search").set_value("SAFETY").run()
    assert list(app.dataframe[0].value["run"]) == ["safety · mock"]
    assert app.session_state["ex:runs"]["selection"]["rows"] == [0]
    app.button(key="ex:clear").click().run()
    assert app.session_state["ex:runs"]["selection"]["rows"] == [2]
    app.selectbox(key="ex:kind").select("reference").run()  # hides the selected run
    assert app.session_state["ex:runs"]["selection"]["rows"] == []
    assert app.button(key="ex:delete").disabled
    app.text_input(key="ex:search").set_value("no such run").run()
    assert any("No run matches" in i.value for i in app.info)


def test_a_run_page_shows_the_reasoning_of_each_row(app):
    [run] = _record_benchmarks(app, "safety")
    _open(app, "experiments")
    _select(app, "ex:runs", 0)
    app.button(key="ex:open").click().run()
    assert not app.exception
    assert app.title[0].value == plain(run.name)
    rows = list(app.dataframe[0].value["row"])
    assert app.query_params["row"] == rows[0]  # the first row is open from the start
    table = f"run:rows:{run.id}"
    _select(app, table, 2)
    assert any(m.value == f"#### Row {plain(rows[2])}" for m in app.markdown)
    assert any("preferred overall" in s.value or "tie" in s.value for s in app.subheader)
    app.button(key="run:next").click().run()
    assert app.query_params["row"] == rows[3]
    app.button(key="run:previous").click().run()
    assert app.session_state[table]["selection"]["rows"] == [2]
    task = {r.id: r.task_description for r in load_sample("safety")}[rows[2]]
    assert any(m.value == plain(task) for m in app.markdown)  # a bundled sample is no secret


def test_a_run_page_can_be_linked_down_to_the_row(app):
    [run] = _record_benchmarks(app, "safety")
    with ExperimentStore("experiments.db") as store:
        rows = [r.row_id for r in store.get_rows(run.id)]
    app.query_params["id"] = run.id
    app.query_params["row"] = rows[3]
    _open(app, "run")
    assert any(m.value == f"#### Row {plain(rows[3])}" for m in app.markdown)
    app.query_params["id"] = "gone"
    _open(app, "run")
    assert any("no run 'gone'" in i.value for i in app.info)


@pytest.mark.parametrize("stored", [False, True])
def test_a_run_page_shows_the_texts_only_if_they_were_stored(app, stored):
    judge = Judge(
        FnProvider(lambda _: make_payload(make_entry("Helpfulness", 9, 2))),
        Settings(_env_file=None, store_inputs=stored),
    )
    secret = PairwiseRecord(id="1", task_description="A private task", output_a="a", output_b="b")
    with ExperimentStore("experiments.db") as store:
        run = record_dataset_run(store, DatasetRunner(judge).run([secret]), judge)
    app.query_params["id"] = run.id
    _open(app, "run")
    assert any(m.value == "A private task" for m in app.markdown) is stored
    assert any("only hashes" in c.value for c in app.caption) is not stored


def test_rows_of_a_run_are_grouped_by_what_needs_attention(app):
    def reply(messages):
        if "broken" in messages[-1]["content"]:
            raise ProviderError("no answer", retryable=False)
        return make_payload(make_entry("Helpfulness", 9, 2))

    judge = Judge(FnProvider(reply), Settings(_env_file=None))
    records = [
        PairwiseRecord(id="fine", task_description="Explain DNS", output_a="a", output_b="b"),
        PairwiseRecord(id="lost", task_description="broken", output_a="a", output_b="b"),
    ]
    with ExperimentStore("experiments.db") as store:
        run = record_dataset_run(store, DatasetRunner(judge).run(records), judge, name="mixed")
    app.query_params["id"] = run.id
    _open(app, "run")
    app.segmented_control(key="run:view").set_value("failed").run()
    assert list(app.dataframe[0].value["row"]) == ["lost"]
    assert any("was not judged" in e.value for e in app.error)
    app.segmented_control(key="run:view").set_value("flagged").run()
    assert any("No row of this run" in i.value for i in app.info)


def test_a_comparison_opens_the_row_that_changed(app):
    record = PairwiseRecord(
        id="one", task_description="Explain DNS", output_a="Names to addresses.", output_b="No."
    )
    judge = Judge(MockProvider(), Settings(_env_file=None, provider="mock"))
    with ExperimentStore("experiments.db") as store:
        full = "DNS turns the names people type, such as example.com, into IP addresses."
        for name, output in (("before", full), ("after", "Names to addresses.")):
            changed = record.model_copy(update={"output_a": output})
            report = DatasetRunner(judge).run(
                [
                    changed,
                    record.model_copy(update={"id": "two"}),
                    record.model_copy(update={"id": "three"}),
                ]
            )
            record_dataset_run(store, report, judge, name=name)
    _open(app, "compare")
    assert len(app.dataframe[0].value) == 3
    app.toggle(key="cmp:changed").set_value(True).run()
    assert list(app.dataframe[0].value["row"]) == ["one"]
    _select(app, "cmp:rows", 0)
    texts = [m.value for m in app.markdown]
    assert "**Baseline: before**" in texts and "**Candidate: after**" in texts


def test_a_run_is_deleted_only_after_a_confirmation(app):
    """One click used to delete the run that happened to be selected."""
    _open(app, "benchmarks")
    app.button(key="bm:run").click().run()
    with ExperimentStore("experiments.db") as store:
        [run] = store.list_runs()
    _open(app, "experiments")
    _select(app, "ex:runs", 0)
    app.button(key="ex:delete").click().run()
    assert not app.exception
    assert any(plain(run.name) in m.value for m in app.markdown)
    with ExperimentStore("experiments.db") as store:
        assert store.count_runs() == 1
    # A dialog is a fragment, which AppTest can't rerun alone: both clicks go in one run.
    app.button(key="ex:delete").click()
    app.button(key="runs:delete-now").click().run()
    with ExperimentStore("experiments.db") as store:
        assert store.count_runs() == 0


def _store_down(*_args, **_kwargs):
    raise StoreUnavailableError("The PostgreSQL store at db can't be used: OperationalError")


def test_results_survive_when_the_run_cannot_be_recorded(app, monkeypatch):
    """Recording came first, so a database error threw away verdicts that cost live calls."""
    _open(app, "benchmarks")
    with monkeypatch.context() as down:
        down.setattr(ExperimentStore, "record_run", _store_down)
        app.button(key="bm:run").click().run()
    assert not app.exception
    assert any("not recorded" in e.value for e in app.error)
    assert any(m.label == "Rows evaluated" for m in app.metric)
    app.button(key="bm:record").click().run()
    assert not app.error and any("Recorded in the 'benchmarks'" in m.value for m in app.markdown)


def test_an_unavailable_store_is_explained(app, monkeypatch):
    monkeypatch.setattr(ExperimentStore, "count_runs", _store_down)
    _open(app, "experiments")  # which also checks that no traceback is shown
    assert any("can't be used" in e.value and "Playground" in e.value for e in app.error)


def test_datasets_page_runs_a_sample(app):
    _open(app, "datasets")
    app.button(key="ds:run").click().run()
    assert not app.exception
    assert any(m.label == "Rows evaluated" for m in app.metric)


@pytest.mark.skipif(
    not hasattr(AppTest, "file_uploader"), reason="this Streamlit can't simulate uploads"
)
@pytest.mark.parametrize("labelled", [True, False])
def test_a_labelled_upload_is_scored_against_the_human_votes(app, labelled):
    header, row = "task_description,output_a,output_b", "Explain DNS,DNS maps names to IPs.,No."
    if labelled:
        header, row = f"{header},human_winner", f"{row},A|A|tie"
    _open(app, "datasets")
    app.radio(key="ds:source").set_value("Upload a file").run()
    upload = ("labelled.csv", f"{header}\n{row}\n".encode(), "text/csv")
    app.file_uploader(key="ds:upload").set_value(upload).run()
    app.button(key="ds:run").click().run()
    assert not app.exception
    shown = any("Agreement with human labels" in m.value for m in app.markdown)
    assert shown is labelled
    assert any("not an LLM" in c.value and "numbers" in c.value for c in app.caption) is labelled


@pytest.mark.skipif(
    not hasattr(AppTest, "file_uploader"), reason="this Streamlit can't simulate uploads"
)
def test_human_scores_on_another_scale_are_used_once_it_is_named(app):
    rows = "".join(
        f"Explain DNS,{'DNS maps the names of hosts to IPs ' * i},{1 + i % 5}\n"
        for i in range(1, 7)
    )
    content = f"task_description,output,human_score\n{rows}".encode()
    _open(app, "datasets")
    app.radio(key="ds:source").set_value("Upload a file").run()
    app.file_uploader(key="ds:upload").set_value(("graded.csv", content, "text/csv")).run()
    assert any("lowest and highest score" in w.value for w in app.warning)
    for box, value in zip([n for n in app.number_input if "human" in n.label], (1, 5), strict=True):
        box.set_value(value)
    app.run()
    assert not any("human score" in w.value for w in app.warning)

    app.button(key="ds:run").click().run()
    assert not app.exception, app.exception
    assert any("6 row(s) with 6 human score(s)" in c.value for c in app.caption)

    def measures() -> set[str]:
        return {m for d in app.dataframe if "Measure" in d.value for m in d.value["Measure"]}

    assert "Rank correlation with people" in measures()
    assert "Passes what people pass" not in measures()
    app.number_input(key="ds:pass").set_value(0.5).run()
    assert not app.exception, app.exception
    assert "Passes what people pass" in measures()


def test_demo_mode_is_labelled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_DEMO_MODE", "true")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert any("Public demo" in c.value for c in at.sidebar.caption)
    _open(at, "about")
    assert any("public demo" in m.value.lower() for m in at.markdown)


def test_dataset_criteria_follow_the_selected_sample(app):
    at = _open(app, "datasets")
    assert at.multiselect(key="ds:general_qa:criteria").value == ["Correctness", "Completeness"]
    at.selectbox(key="ds:sample").select("summarization").run()
    assert at.multiselect(key="ds:summarization:criteria").value == [
        "Factual Accuracy",
        "Conciseness",
    ]
    at.multiselect(key="ds:summarization:criteria").set_value([]).run()
    at.button(key="ds:run").click().run()
    assert any("Choose at least one criterion" in e.value for e in at.error)
    assert not at.exception


def test_dashboard_rag_page(app):
    _open(app, "rag").button(key="rag:run").click().run()
    assert not app.exception
    labels = {m.label: m.value for m in app.metric}
    assert labels["Faithfulness"] == "50%"  # the example's helmet claim is unsupported
    assert labels["Context recall"] == "100%"


def test_dashboard_agent_page(app):
    _open(app, "agents").button(key="ag:run").click().run()
    assert not app.exception
    assert any("missing required argument" in e.value for e in app.error)

    app.text_area(key="ag:trace:example").set_value("{not json").run()
    app.button(key="ag:run").click().run()
    assert any("not valid" in e.value for e in app.error)


def test_dashboard_reliability_page(app):
    _open(app, "reliability").button(key="rel:run").click().run()
    assert not app.exception
    labels = {m.label: m.value for m in app.metric}
    assert labels["Agreement with modal verdict"] == "100%"
    assert any("Record at least two runs" in i.value for i in app.info)


# --- analytics and settings -----------------------------------------------------------------


def test_analytics_explains_the_empty_state(app):
    _open(app, "analytics")
    assert any("No recorded runs yet" in i.value for i in app.info)


def test_analytics_charts_recorded_runs(app):
    _open(app, "benchmarks")
    app.button(key="bm:run").click().run()
    app.button(key="bm:run").click().run()
    _open(app, "analytics")
    assert not app.exception
    assert app.selectbox(key="an:scope").value == "All runs"
    assert len(app.get("plotly_chart")) == 1  # the trend: only the open tab is worked out
    for tab, chooser in (("Scores", "an:dist"), ("Criteria", "an:crit"), ("Warnings", None)):
        app.session_state["an:tab"] = tab
        app.run()
        assert not app.exception
        assert len(app.get("plotly_chart")) == 1, tab
        assert chooser is None or app.selectbox(key=chooser).value
        assert any(m.label == "Rows" for m in app.metric) == (tab == "Scores")


def test_the_run_numbers_of_the_time_chart_are_those_of_its_table(app, tmp_path):
    """A run that came from the cache has no time per verdict, and no place on the chart."""
    judge = Judge(
        FnProvider(lambda _m: make_payload(make_entry("Helpfulness", 9, 2))),
        Settings(_env_file=None, provider="mock", cache_size=64),
    )

    def rows(tag: str) -> list[PairwiseRecord]:
        return [
            PairwiseRecord(id=str(i), task_description=f"t {tag}", output_a=f"a{i}", output_b="b")
            for i in range(3)
        ]

    with ExperimentStore(tmp_path / "experiments.db") as store:
        for name, tag in (("first", "one"), ("cached", "one"), ("third", "three")):
            record_dataset_run(store, DatasetRunner(judge).run(rows(tag)), judge, name=name)
    _open(app, "analytics")
    app.session_state["an:tab"] = "Time and tokens"
    app.run()
    assert not app.exception
    (chart,) = [json.loads(c.proto.spec) for c in app.get("plotly_chart")]
    drawn = dict(zip(chart["data"][0]["x"], ["first", "third"], strict=True))
    table = next(d.value for d in app.dataframe if "median" in d.value.columns)
    listed = {row.run: row.number for row in table.itertuples()}
    assert {name: listed[name] for name in drawn.values()} == {v: k for k, v in drawn.items()}
    assert math.isnan(listed["cached"])  # no number: it is not on the chart


def test_the_same_failure_is_one_reason_across_runs(app, tmp_path):
    """Two runs that met the same limit, with other waiting times, made two reasons."""
    waits = iter(["1.5", "2.5", "3.5", "4.5"])

    def limited(_messages):
        message = f"Rate limit reached for model fn-model: try again in {next(waits)}s"
        raise ProviderError(message, retryable=False)

    judge = Judge(FnProvider(limited), Settings(_env_file=None, provider="mock", max_retries=0))
    with ExperimentStore(tmp_path / "experiments.db") as store:
        for name in ("monday", "tuesday"):
            records = [
                PairwiseRecord(id=f"{name}{i}", task_description="t", output_a="a", output_b="b")
                for i in range(2)
            ]
            report = DatasetRunner(judge, max_workers=1).run(records)
            record_dataset_run(store, report, judge, name=name)
    _open(app, "analytics")
    app.session_state["an:tab"] = "Time and tokens"
    app.run()
    assert not app.exception
    table = next(d.value for d in app.dataframe if "reason" in d.value.columns)
    assert [(row.rows, row.runs) for row in table.itertuples()] == [(4, 2)]


def test_analytics_draws_the_criterion_means_of_both_outputs(app):
    _open(app, "benchmarks")
    app.selectbox(key="bm:name").select("summarization").run()
    app.button(key="bm:run").click().run()
    _open(app, "analytics")
    app.session_state["an:tab"] = "Criteria"
    app.run()
    figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    figure = next(f for f in figures if f["layout"].get("barmode") == "group")
    # The mock judge scores every sample above the bottom of its scale.
    assert {trace["name"] for trace in figure["data"]} == {"Output A", "Output B"}
    assert all(value > 0 for trace in figure["data"] for value in trace["x"])
    labels = [label for trace in figure["data"] for label in trace["text"]]
    assert all(re.fullmatch(r"\d\.\d\d", label) for label in labels), labels


def test_session_settings_reach_the_judge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")

    def script():
        import streamlit as st

        from dashboard.session import current_judge

        st.session_state["set:temperature"] = 0.7
        st.session_state["set:tie_margin"] = 0.15
        judge = current_judge()
        explicit = current_judge(temperature=0.2)
        st.write(
            f"t={judge.settings.temperature} m={judge.settings.tie_margin} "
            f"explicit={explicit.settings.temperature}"
        )

    at = AppTest.from_function(script, default_timeout=60)
    at.run()
    assert not at.exception
    assert at.markdown[0].value == "t=0.7 m=0.15 explicit=0.2"


def test_judges_share_a_client_until_its_settings_change(tmp_path, monkeypatch):
    """The client was kept by Groq's settings alone, whichever provider was in use."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "ollama")
    monkeypatch.setenv("JUDGE_OLLAMA_BASE_URL", "http://one:11434")

    def script():
        import os

        import streamlit as st

        from dashboard.session import current_judge

        st.session_state["judge_mode"] = "live"
        first, both_orders = current_judge(), current_judge(mitigate=True)
        first._cooldown.extend(30)
        os.environ["JUDGE_OLLAMA_BASE_URL"] = "http://two:11434"
        moved = current_judge()
        st.write(
            f"same={first.provider is both_orders.provider} "
            f"waits={both_orders._cooldown.remaining() > 0} "
            f"moved={moved.provider.base_url} moved_waits={moved._cooldown.remaining() > 0}"
        )

    at = AppTest.from_function(script, default_timeout=60)
    at.run()
    assert not at.exception
    assert at.markdown[0].value == ("same=True waits=True moved=http://two:11434 moved_waits=False")


def test_settings_health_check_and_reset(app, monkeypatch):
    monkeypatch.setattr(registry, "build_provider", lambda settings, name=None: MockProvider())
    _open(app, "settings")
    app.slider(key="set:temperature").set_value(0.5).run()
    assert app.session_state["set:temperature"] == 0.5
    app.button(key="set:health").click().run()
    assert not app.exception
    assert len(app.dataframe) >= 3  # judges, health results, limits
    app.button(key="set:reset").click().run()
    assert app.slider(key="set:temperature").value == 0.0


def test_the_demo_does_not_show_the_addresses_of_the_servers_judges(tmp_path, monkeypatch):
    """Every visitor read the base URLs whole, with a login or an account id in them."""
    address = "https://gateway.internal.example/accounts/0123456789abcdef/ai/v1"
    monkeypatch.setenv("JUDGE_OLLAMA_BASE_URL", "http://ollama.internal.example:11434")
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", address)
    monkeypatch.setenv("JUDGE_OPENAI_MODEL", "some-model")

    def unreachable(settings, name=None):
        raise RuntimeError(f"Could not reach {address}: refused")

    monkeypatch.setattr(registry, "build_provider", unreachable)
    at = _open(_demo_app(tmp_path, monkeypatch), "settings")
    at.button(key="set:health").click().run()
    assert not at.exception
    tables = " ".join(frame.value.to_string() for frame in at.dataframe)
    assert "model some-model" in tables and "Could not reach" in tables
    assert "internal.example" not in tables and "0123456789abcdef" not in tables


def test_outside_a_demo_the_settings_page_shows_the_addresses(app, monkeypatch):
    monkeypatch.setenv("JUDGE_OLLAMA_BASE_URL", "http://ollama.internal.example:11434")
    _open(app, "settings")
    assert "ollama.internal.example" in " ".join(f.value.to_string() for f in app.dataframe)


def _failing(*args, **kwargs):
    raise RuntimeError(r"boom in D:\server\folder")


def test_a_demo_page_that_fails_shows_no_traceback(tmp_path, monkeypatch, capsys):
    """An unhandled error showed every visitor the traceback, with the server's folders."""
    at = _demo_app(tmp_path, monkeypatch)
    monkeypatch.setattr("dashboard.judge_bar.judge_bar", _failing)
    _open(at, "rag")
    assert not at.exception
    assert [e.value for e in at.error if "error" in e.value] == [
        "This page ran into an error and can't show a result. Try again, or with other input."
    ]
    assert "boom in D:" in capsys.readouterr().err  # the person who runs the demo reads it


def test_outside_a_demo_a_page_that_fails_shows_its_traceback(app, monkeypatch):
    monkeypatch.setattr("dashboard.judge_bar.judge_bar", _failing)
    app.switch_page("dashboard/views/rag.py")
    app.main.children.clear()
    app.run()
    assert [e.message for e in app.exception] == [r"boom in D:\server\folder"]


def test_demo_settings_can_delete_the_session_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_DEMO_MODE", "true")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    _open(at, "benchmarks")
    at.button(key="bm:run").click().run()
    assert at.session_state["demo_store"].count_runs() == 1
    _open(at, "settings")
    assert any("left this session" in m.value for m in at.markdown)
    at.button(key="set:forget").click().run()
    assert at.session_state["demo_store"].count_runs() == 0
    assert any("deleted" in s.value for s in at.success)


# --- what a visitor sees and types -------------------------------------


def _demo_app(tmp_path, monkeypatch) -> AppTest:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_DEMO_MODE", "true")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def _fill_comparison(at: AppTest) -> None:
    at.text_area(key="pw:task").set_value("Explain what an API is to a non-technical reader")
    at.text_area(key="pw:a").set_value("An API is like a waiter: it carries your order.")
    at.text_area(key="pw:b").set_value("An interface.")


def _pick(at: AppTest, form: str, *names: str) -> AppTest:
    """Choose criteria, which may be new ones, without running the page yet."""
    at.multiselect(key=f"{form}:criteria").set_value(list(names))
    return at


uploads = pytest.mark.skipif(
    not hasattr(AppTest, "file_uploader"), reason="this Streamlit can't simulate uploads"
)


def test_session_settings_still_apply_after_leaving_the_settings_page(app):
    _open(app, "settings")
    app.slider(key="set:temperature").set_value(0.7).run()
    app.slider(key="set:tie_margin").set_value(0.2).run()
    _open(app, "playground")
    _fill_comparison(app)
    app.button(key="pw:run").click().run()
    assert any("a difference within 0.2 counts as a tie" in c.value for c in app.caption)
    _open(app, "settings")
    assert app.slider(key="set:temperature").value == 0.7
    assert app.slider(key="set:tie_margin").value == 0.2


def test_settings_page_opens_with_every_value_the_server_accepts(tmp_path, monkeypatch):
    monkeypatch.setenv("JUDGE_TEMPERATURE", "1.5")
    monkeypatch.setenv("JUDGE_TIE_MARGIN", "0.4")
    at = _demo_app(tmp_path, monkeypatch)
    _open(at, "settings")
    assert at.slider(key="set:temperature").value == 1.5
    assert at.slider(key="set:tie_margin").value == 0.4


def test_a_custom_criterion_that_names_a_preset_counts_once(app):
    _open(app, "playground")
    _fill_comparison(app)
    _pick(app, "pw", "helpfulness", "Politeness", "POLITENESS").run()
    weights = [n.key for n in app.number_input if (n.key or "").startswith("pw:weight:")]
    assert weights == ["pw:weight:Helpfulness", "pw:weight:Politeness"]
    app.button(key="pw:run").click().run()
    assert not app.exception and not app.error


def test_an_unusable_custom_criterion_is_explained_and_left_out(app):
    _open(app, "playground")
    _fill_comparison(app)
    _pick(app, "pw", "Helpfulness", "long " * 30).run()
    assert not app.exception
    assert any("at most 120 characters" in e.value for e in app.error)
    app.button(key="pw:run").click().run()
    assert any("preferred overall" in s.value or "tie" in s.value for s in app.subheader)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            [
                {"id": "a", "output": "One."},
                {"id": "a ", "output": "Two."},
                {"id": "b", "output": "Three."},
            ],
            "'a'",
        ),
        ([{"id": "2", "output": "One."}, {"id": " ", "output": "Two."}], "'2'"),
    ],
)
def test_ranking_refuses_candidates_that_share_an_id(app, monkeypatch, rows, message):
    monkeypatch.setattr(st, "data_editor", lambda *args, **kwargs: rows)
    _open(app, "playground")
    app.button(key="rk:run").click().run()
    assert not app.exception
    assert any("own id" in e.value and message in e.value for e in app.error)
    assert not any("Leaderboard" in s.value for s in app.subheader)


def test_a_shared_first_place_names_every_winner(app, monkeypatch):
    same = "Your thoughts, encrypted and only ever yours."
    rows = [{"id": name, "output": same} for name in ("calm", "copy")]
    monkeypatch.setattr(st, "data_editor", lambda *args, **kwargs: rows)
    _open(app, "playground")
    app.button(key="rk:run").click().run()
    assert any("'calm' and 'copy' share first place" in s.value for s in app.subheader)


def test_ranked_bars_keep_the_given_order_for_equal_values():
    figure = charts.ranked_bars(
        ["calm", "busy", "best"], [0.5, 0.5, 0.9], theme=charts.LIGHT, x_title="Win rate"
    )
    top_to_bottom = list(figure.data[0].y)[::-1]
    assert top_to_bottom == ["best", "calm", "busy"]


@uploads
def test_agent_page_explains_an_upload_that_is_not_utf8(app):
    _open(app, "agents")
    upload = ("trace.json", '{"task": "café"}'.encode("latin-1"), "application/json")
    app.file_uploader(key="ag:upload").set_value(upload).run()
    assert not app.exception
    assert any("UTF-8" in e.value for e in app.error)


@uploads
def test_agent_page_reads_a_trace_saved_with_a_byte_order_mark(app):
    _open(app, "agents")
    trace = '\ufeff{"task": "Say hi", "steps": [], "final_answer": "Hi"}'.encode()
    app.file_uploader(key="ag:upload").set_value(("t.json", trace, "application/json")).run()
    app.button(key="ag:run").click().run()
    assert not app.exception and not app.error
    assert any(m.label == "Tool calls" for m in app.metric)


def test_the_demo_limits_the_length_of_a_trace(tmp_path, monkeypatch):
    """Every other text box of the demo had a limit; a trace of any length was evaluated."""
    monkeypatch.setenv("JUDGE_DEMO_MAX_INPUT_CHARS", "200")
    at = _open(_demo_app(tmp_path, monkeypatch), "agents")
    assert at.text_area(key="ag:trace:example").proto.max_chars == 2000
    # A browser keeps to the limit of the box. Streamlit cuts what another client sends.
    at.session_state["ag:trace:example"] = json.dumps({"task": "t", "final_answer": "x" * 2000})
    at.button(key="ag:run").click().run()
    assert not at.exception
    assert any("The trace is not valid" in e.value for e in at.error)
    assert not any(m.label == "Tool calls" for m in at.metric)


@uploads
def test_the_demo_refuses_an_uploaded_trace_that_is_too_long(tmp_path, monkeypatch):
    monkeypatch.setenv("JUDGE_DEMO_MAX_INPUT_CHARS", "200")
    at = _open(_demo_app(tmp_path, monkeypatch), "agents")
    trace = json.dumps({"task": "t", "final_answer": "x" * 2000}).encode()
    at.file_uploader(key="ag:upload").set_value(("t.json", trace, "application/json")).run()
    assert not at.exception
    assert any("this demo takes a trace of up to 2,000" in e.value for e in at.error)


def test_the_agent_page_draws_a_limited_number_of_checks(app):
    """One box per check, drawn again at every rerun: 20,000 of them took the page 4 seconds."""
    _open(app, "agents")
    trace = {"task": "t", "final_answer": "x", "expected_tools": [f"t{n}" for n in range(120)]}
    app.text_area(key="ag:trace:example").set_value(json.dumps(trace))
    app.button(key="ag:run").click().run()
    assert not app.exception
    assert len(app.warning) == 50
    assert any("And 70 more" in c.value for c in app.caption)


def test_agent_page_names_the_field_that_is_wrong(app):
    _open(app, "agents")
    app.text_area(key="ag:trace:example").set_value('{"task": 1, "steps": []}')
    app.button(key="ag:run").click().run()
    assert any("not valid at task:" in e.value for e in app.error)
    app.text_area(key="ag:trace:example").set_value("{oops")
    app.button(key="ag:run").click().run()
    assert any("not valid: Invalid JSON" in e.value and "()" not in e.value for e in app.error)


def test_deleting_the_session_runs_updates_the_counts_at_once(tmp_path, monkeypatch):
    at = _demo_app(tmp_path, monkeypatch)
    _open(at, "benchmarks")
    at.button(key="bm:run").click().run()
    _open(at, "settings")
    assert any("1 run(s)" in m.value for m in at.markdown)
    at.button(key="set:forget").click().run()
    assert any("deleted" in s.value for s in at.success)
    assert any("0 run(s)" in m.value for m in at.markdown)
    _open(at, "benchmarks")  # the last result was part of the session too
    assert not at.metric


@pytest.mark.parametrize("page", ["experiments", "analytics"])
def test_the_demo_notice_stays_on_pages_that_stop_early(tmp_path, monkeypatch, page):
    at = _demo_app(tmp_path, monkeypatch)
    _open(at, page)  # nothing recorded yet, so the page ends with st.stop()
    assert any("nothing you enter is stored" in c.value for c in at.sidebar.caption)


def test_reliability_needs_a_task_and_both_outputs(app):
    _open(app, "reliability")
    app.text_input(key="rel:task").set_value(" ")
    app.button(key="rel:run").click().run()
    assert any("Fill in the task and both outputs" in e.value for e in app.error)
    assert not app.metric and not app.warning


def test_reliability_inputs_are_capped_in_the_demo(tmp_path, monkeypatch):
    at = _demo_app(tmp_path, monkeypatch)
    _open(at, "reliability")
    assert at.text_input(key="rel:task").max_chars == 4000
    assert at.text_area(key="rel:a").max_chars == at.text_area(key="rel:b").max_chars == 4000
    _open(at, "rag")
    assert at.text_input(key="rag:question").max_chars == 4000


def test_reliability_reports_a_repeated_failure_once(app, monkeypatch):
    report = reliability.ConsistencyReport(
        mode="pairwise",
        samples=5,
        succeeded=0,
        temperature=0.7,
        metric="m",
        errors=["No quota"] * 5,
    )
    monkeypatch.setattr(reliability, "measure_consistency", lambda *args, **kwargs: report)
    _open(app, "reliability")
    app.button(key="rel:run").click().run()
    assert [w.value for w in app.warning] == ["5 of 5 samples failed: No quota"]


def test_benchmarks_page_counts_the_bundled_datasets(app):
    _open(app, "benchmarks")
    assert any(c.value.startswith(f"{len(SAMPLE_DATASETS)} small") for c in app.caption)


@uploads
@pytest.mark.parametrize(
    ("content", "problem"),
    [(b"foo,bar\n1,2\n", "Can't infer the dataset kind"), (b"question,output\n", "has no rows")],
)
def test_an_upload_without_a_kind_says_so(app, content, problem):
    _open(app, "datasets")
    app.radio(key="ds:source").set_value("Upload a file").run()
    app.file_uploader(key="ds:upload").set_value(("x.csv", content, "text/csv")).run()
    labels = [e.label for e in app.expander]
    assert any("unknown kind" in label for label in labels)
    assert not any("None" in label for label in labels)
    assert any(problem in e.value for e in app.error)


@uploads
def test_a_recorded_upload_keeps_its_file_name(app, tmp_path):
    _open(app, "datasets")
    app.radio(key="ds:source").set_value("Upload a file").run()
    content = b"question,output_a,output_b\nExplain DNS,DNS maps names to IPs.,No.\n"
    app.file_uploader(key="ds:upload").set_value(("my pairs.csv", content, "text/csv")).run()
    app.text_input(key="ds:experiment").set_value("named").run()
    app.button(key="ds:run").click().run()
    assert any("Recorded in the 'named'" in m.value for m in app.markdown)
    (run,) = ExperimentStore(str(tmp_path / "experiments.db")).list_runs()
    assert run.dataset_source == "my pairs.csv"


# --- results stay on the page ---------------------------------------------------------------


def test_a_dataset_result_survives_naming_the_experiment_and_can_then_be_recorded(app, tmp_path):
    _open(app, "datasets")
    app.button(key="ds:run").click().run()
    app.text_input(key="ds:experiment").set_value("named later").run()
    assert any(m.label == "Rows evaluated" for m in app.metric)
    app.button(key="ds:record").click().run()
    assert not app.exception
    assert any("Recorded in the 'named later'" in m.value for m in app.markdown)
    (run,) = ExperimentStore(str(tmp_path / "experiments.db")).list_runs()
    assert run.experiment == "named later"


def test_a_comparison_stays_until_its_inputs_change(app):
    _open(app, "playground")
    _fill_comparison(app)
    app.button(key="pw:run").click().run()
    verdict = [s.value for s in app.subheader]
    assert verdict
    app.toggle(key="mitigate_bias").set_value(True).run()
    assert [s.value for s in app.subheader] == verdict
    app.text_area(key="pw:b").set_value("Something else entirely.").run()
    assert not app.subheader  # a verdict about other text would mislead


@pytest.mark.parametrize(
    ("page", "button"),
    [
        ("benchmarks", "bm:run"),
        ("rag", "rag:run"),
        ("agents", "ag:run"),
        ("reliability", "rel:run"),
    ],
)
def test_other_results_stay_when_the_judge_is_changed(app, page, button):
    _open(app, page)
    app.button(key=button).click().run()
    metrics = [(m.label, m.value) for m in app.metric]
    assert metrics
    app.session_state["mitigate_bias"] = True
    app.run()
    assert not app.exception
    assert [(m.label, m.value) for m in app.metric] == metrics


@pytest.mark.parametrize(
    ("page", "tab"), [("overview", None), ("analytics", "Scores"), ("analytics", "Time and tokens")]
)
def test_demo_rows_never_enter_the_cache_all_visitors_share(tmp_path, monkeypatch, page, tab):
    at = _demo_app(tmp_path, monkeypatch)
    _open(at, "benchmarks")
    at.button(key="bm:run").click().run()
    at.button(key="bm:run").click().run()  # two runs, so the overview compares them
    reads: list[str] = []
    original = ExperimentStore.get_rows

    def get_rows(self, run_id, *args, **kwargs):
        reads.append(run_id)
        return original(self, run_id, *args, **kwargs)

    monkeypatch.setattr(ExperimentStore, "get_rows", get_rows)
    _open(at, page)
    if tab:
        at.session_state["an:tab"] = tab
        at.run()
    reads.clear()
    at.run()
    first = len(reads)
    assert first
    at.run()
    assert len(reads) == 2 * first


# --- judge text is shown as text --------------------------------------------------------------

LIVELY = "# Big ![x](https://example.invalid/x.png) :material/home: :red[r] $5 `code`"


def test_judge_text_is_never_rendered_as_markdown():
    def script(text):
        from dashboard.render import render_pairwise, render_pointwise
        from llm_judge import JudgeResult, PointwiseResult, resolve_criterion

        warning = {"code": "note", "message": text}
        render_pairwise(
            JudgeResult.model_validate(
                {
                    "criteria": [
                        {
                            "criterion": "Helpfulness",
                            "output_a_score": 8,
                            "output_b_score": 2,
                            "output_a_explanation": text,
                            "output_b_explanation": text,
                            "winner": "A",
                        }
                    ],
                    "overall_winner": "A",
                    "overall_comment": text,
                    "warnings": [warning],
                }
            ),
            [resolve_criterion("Helpfulness")],
            key="pw",
        )
        render_pointwise(
            PointwiseResult.model_validate(
                {
                    "mode": "reference",
                    "criteria": [{"criterion": "Correctness", "score": 5, "explanation": text}],
                    "overall_score": 0.5,
                    "feedback": text,
                    "missing_information": [text],
                    "unsupported_claims": [text],
                    "warnings": [warning],
                }
            ),
            key="pt",
        )

    at = AppTest.from_function(script, kwargs={"text": LIVELY}, default_timeout=60)
    at.run()
    assert not at.exception
    shown = [e.value for e in (*at.markdown, *at.info, *at.warning)]
    carrying = [value for value in shown if "example.invalid" in value]
    assert len(carrying) == 9  # comment, two explanations, two warnings, feedback, two lists, one
    for value in carrying:
        for live in ("![x]", " :material/home:", " :red[r]", "\n# Big", " $5", " `code`"):
            assert live not in value


def test_plain_text_escapes_markdown_but_keeps_ordinary_sentences():
    sentence = "Clear, correct (mostly) and 3.5x faster; it's well-structured."
    assert plain(sentence) == sentence
    assert plain("a_b *c*") == r"a\_b \*c\*"
    assert plain("- one\n1. two\n    three") == "\\- one  \n1\\. two  \nthree"
    # Streamlit looks for icons and emoji after Markdown is parsed, so a backslash before the
    # first colon alone doesn't stop them (checked in a browser).
    assert plain(":material/home: :smile:") == r"\:material\/home\: \:smile\:"


# --- what a visitor typed survives a visit to another page ------------------------------------


def _visit_another_page(at: AppTest, page: str) -> None:
    _open(at, "about")
    at.run()  # Streamlit drops a page's widgets after the first run without them
    _open(at, page)


@pytest.mark.parametrize(
    ("page", "typed"),
    [
        ("playground", {"pw:task": "Explain DNS", "pw:a": "A phone book.", "pw:b": "No."}),
        ("playground", {"pt:task": "Explain DNS", "pt:output": "A phone book."}),
        ("playground", {"ref:task": "Explain DNS", "ref:output": "x", "ref:reference": "y"}),
        ("playground", {"rk:task": "Name a cafe", "pw:instructions": "Be strict."}),
        ("rag", {"rag:answer": "It has a range of 80 km.", "rag:reference": ""}),
        ("reliability", {"rel:a": "One.", "rel:b": "Two."}),
        ("agents", {"ag:trace:example": '{"task": "Edited"}'}),
    ],
)
def test_typed_text_survives_a_visit_to_another_page(app, page, typed):
    _open(app, page)
    for key, text in typed.items():
        app.text_area(key=key).set_value(text)
    app.run()
    for _ in range(2):  # the second visit must not bring back an older text
        _visit_another_page(app, page)
        assert {key: app.text_area(key=key).value for key in typed} == typed
        typed = {key: f"{text} Edited." for key, text in typed.items()}
        for key, text in typed.items():
            app.text_area(key=key).set_value(text)
        app.run()
    assert not app.warning


def test_text_is_drawn_again_when_a_click_reopens_the_same_page(app):
    """Leaving a text box by clicking a page link can open that page and then this one again,
    with the text still in session state but the boxes on screen new and empty."""
    _open(app, "playground")
    app.text_area(key="pw:task").set_value("Explain DNS").run()
    assert not app.text_area(key="pw:b").proto.set_value  # nothing pushed while typing
    sent = app._tree.get_widget_states()
    _open(app, "rag")
    app.switch_page("dashboard/views/playground.py")._run(sent)
    assert app.text_area(key="pw:task").value == "Explain DNS"
    assert app.text_area(key="pw:task").proto.set_value


def test_criteria_weights_and_the_verdict_survive_a_visit_to_another_page(app):
    _open(app, "playground")
    _fill_comparison(app)
    _pick(app, "pw", "Safety", "Politeness").run()
    app.text_area(key="pw:description:Politeness").set_value("No insults.")
    app.number_input(key="pw:weight:Politeness").set_value(3.0).run()
    app.button(key="pw:run").click().run()
    verdict = [s.value for s in app.subheader]
    assert verdict
    _visit_another_page(app, "playground")
    assert app.multiselect(key="pw:criteria").value == ["Safety", "Politeness"]
    assert app.text_area(key="pw:description:Politeness").value == "No insults."
    assert app.number_input(key="pw:weight:Politeness").value == 3.0
    assert [s.value for s in app.subheader] == verdict


@pytest.mark.parametrize(
    ("page", "edited", "after"),
    [
        (
            "playground",
            [
                {"id": "one", "output": "First.", "model": "qwen3-32b"},
                {"id": None, "output": "Second.", "model": None},
            ],
            2,
        ),
        ("rag", [{"passage": "Only passage."}], 1),
        ("rag", [], 1),  # every row deleted: a blank row keeps the table's columns
    ],
)
def test_edited_tables_survive_a_visit_to_another_page(app, monkeypatch, page, edited, after):
    given = []

    def editor(rows, **kwargs):
        given.append(rows)
        return edited

    monkeypatch.setattr(st, "data_editor", editor)
    _open(app, page)
    app.run()
    assert given[0] == given[1]  # new data on the same page would reset the editor
    _visit_another_page(app, page)
    assert len(given[-1]) == after
    assert set(given[-1][0]) == set(given[0][0])
    assert [list(row.values()) for row in given[-1]] == (
        [[value or "" for value in row.values()] for row in edited] or [[""]]
    )


def test_deleting_the_session_also_clears_what_was_typed(tmp_path, monkeypatch):
    at = _demo_app(tmp_path, monkeypatch)
    _open(at, "playground")
    _fill_comparison(at)
    at.run()
    _open(at, "settings")
    at.button(key="set:forget").click().run()
    assert not at.exception
    _open(at, "playground")
    assert at.text_area(key="pw:task").value == ""


def test_dashboard_charts_import_pandas_before_plotly():
    """Plotly must never see a half-imported pandas.

    Newer Streamlit versions import pandas lazily in another thread. Plotly looks
    pandas up in ``sys.modules`` without the import lock, so a chart built during
    that import failed with "partially initialized module 'pandas'". The charts
    module therefore imports pandas itself, which waits for any import in progress.
    """
    code = (
        "import sys, dashboard.charts; "
        "m = sys.modules.get('pandas'); "
        "assert m is not None and hasattr(m, 'Series'), 'pandas not loaded by dashboard.charts'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


@pytest.mark.parametrize("stored", [False, True])
def test_the_app_says_what_is_stored_of_the_judged_texts(request, monkeypatch, stored):
    monkeypatch.setenv("JUDGE_STORE_INPUTS", str(stored))
    at = request.getfixturevalue("app")
    for page in ("settings", "about"):
        _open(at, page)
        text = " ".join(m.value for m in at.markdown)
        assert ("The judged texts are stored with each run" in text) is stored
        assert ("stored only as hashes" in text) is not stored


def test_long_names_leave_room_for_the_bars():
    names = ["A criterion whose name is a whole sentence, as people do write them", "Short"]
    figure = charts.ranked_bars(names, [0.5, 0.6], theme=charts.LIGHT, x_title="x")
    assert figure.layout.margin.l < 300
    axis = figure.layout.yaxis
    assert list(axis.ticktext) == ["A criterion whose name is a who…", "Short"]
    assert list(axis.tickvals) == list(figure.data[0].y)  # hovering still gives the full name


def test_a_run_that_somebody_deleted_can_be_deleted(app, tmp_path):
    from dashboard.runs import delete_runs

    for _ in range(2):
        _open(app, "benchmarks")
        app.button(key="bm:run").click().run()
    runs = _runs()
    with ExperimentStore("experiments.db") as store:
        store.delete_run(runs[0].id)
    delete_runs(runs)
    assert _runs() == []
