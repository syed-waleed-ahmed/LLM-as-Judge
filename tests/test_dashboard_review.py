"""The Review page: a person's answers on judged rows, before they see the judge's."""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest

from dashboard.runs import run_label, run_labels
from llm_judge import Judge
from llm_judge.config import Settings
from llm_judge.datasets import DatasetRunner, PairwiseRecord, PointwiseRecord, load_sample
from llm_judge.experiments import ExperimentStore, RunInfo, random_order, record_dataset_run

from .conftest import FnProvider, make_entry, make_payload, make_pointwise_payload
from .test_app import APP, _open

SECRET = "The judge's private reasoning"


@pytest.fixture
def store(tmp_path):
    with ExperimentStore(str(tmp_path / "experiments.db")) as opened:
        yield opened


@pytest.fixture
def start(tmp_path, monkeypatch, store):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_DB_PATH", str(tmp_path / "experiments.db"))

    def run(page: str = "review", **query: str) -> AppTest:
        at = AppTest.from_file(APP, default_timeout=60)
        for name, value in query.items():
            at.query_params[name] = value
        at.run()
        assert not at.exception, at.exception
        return at if page == "overview" else _open(at, page)

    return run


def _pairs(n: int) -> list[PairwiseRecord]:
    return [
        PairwiseRecord(id=f"p{i}", task_description=f"Task {i}", output_a=f"left{i}", output_b="b")
        for i in range(n)
    ]


def _record(store, records: Any, payload: dict, *, texts: bool = True, **where: Any) -> RunInfo:
    settings = Settings(_env_file=None, provider="mock", store_inputs=texts, cache_enabled=False)
    judge = Judge(FnProvider(lambda _: payload), settings)
    report = DatasetRunner(judge, ["Clarity"]).run(records)
    return record_dataset_run(store, report, judge, **where)


def _verdict() -> dict:
    return make_payload(make_entry("Clarity", 9, 2, SECRET, SECRET), comment=SECRET)


def _page_text(at: AppTest) -> str:
    return "\n".join(element.value for element in [*at.markdown, *at.caption, *at.info])


def test_the_verdict_stays_hidden_until_the_person_has_answered(start, store):
    run = _record(store, _pairs(5), _verdict())
    first, second = (row.row_id for row in random_order(run, store.get_rows(run.id))[:2])
    at = start(run=run.id)
    before = _page_text(at)
    assert f"Task {first[1:]}" in before
    assert SECRET not in before and "judge said" not in before

    at.text_input(key=f"rv:comment:{run.id}:{first}").set_value("Clearer *steps*")
    at.button(key=f"rv:B:{run.id}:{first}").click().run()
    assert not at.exception, at.exception
    after = _page_text(at)
    assert "You and the judge differ" in after and "The judge said: A is better." in after
    assert SECRET in after and "Clearer \\*steps\\*" in after
    [review] = store.list_reviews(run.id)
    assert (review.row_id, review.verdict, review.source) == (first, "B", "random")

    at.button(key="rv:next").click().run()
    after = _page_text(at)
    assert f"Task {second[1:]}" in after and SECRET not in after
    assert {m.label: m.value for m in at.metric}["Agreement with human votes"] == "0.0%"


def test_an_answer_can_be_undone(start, store):
    run = _record(store, _pairs(3), _verdict())
    first = random_order(run, store.get_rows(run.id))[0].row_id
    at = start()
    at.button(key=f"rv:A:{run.id}:{first}").click().run()
    assert "You agree with the judge" in _page_text(at)
    at.button(key="rv:undo").click().run()
    assert store.list_reviews(run.id) == []
    # The judge's answer is known by now, so another one from this person measures nothing.
    at.button(key=f"rv:A:{run.id}:{first}").click().run()
    [review] = store.list_reviews(run.id)
    assert (review.row_id, review.source) == (first, "seen")
    assert not at.metric


def test_a_row_of_the_sample_is_not_reported_as_outside_it(start, store):
    """A second answer, given after the judge's was seen, counted the row in both notes."""
    run = _record(store, _pairs(4), _verdict())
    first, second = (row.row_id for row in random_order(run, store.get_rows(run.id))[:2])
    at = start()
    at.button(key=f"rv:A:{run.id}:{first}").click().run()
    at.button(key="rv:undo").click().run()
    at.button(key=f"rv:A:{run.id}:{first}").click().run()
    at.button(key="rv:next").click().run()
    at.button(key=f"rv:A:{run.id}:{second}").click().run()
    notes = " ".join(c.value for c in at.caption)
    assert "1 row(s) of the sample were skipped, or answered by somebody who knew" in notes
    assert "outside the random sample" not in notes


def test_a_skipped_row_is_left_out_and_can_come_back(start, store):
    run = _record(store, _pairs(4), _verdict())
    first, second = (row.row_id for row in random_order(run, store.get_rows(run.id))[:2])
    at = start()
    at.button(key=f"rv:skip:{run.id}:{first}").click().run()
    at.button(key=f"rv:A:{run.id}:{second}").click().run()
    assert any("1 row(s) of the sample were skipped" in c.value for c in at.caption)
    at.button(key="rv:next").click().run()
    at.button(key="rv:again").click().run()
    assert at.button(key=f"rv:A:{run.id}:{first}")


def test_doubtful_rows_are_reviewed_apart_from_the_sample(start, store):
    longer = [r.model_copy(update={"output_a": f"{r.output_a} and more"}) for r in _pairs(4)]
    run = _record(store, longer, _verdict())  # the longer answer wins every row
    at = start("overview")
    _open(at, "review")
    at.query_params["queue"] = "doubtful"
    _open(_open(at, "about"), "review")
    assert at.session_state["rv:queue"] == "doubtful"
    prefix = f"rv:A:{run.id}:"
    row_id = next(b.key for b in at.button if b.key.startswith(prefix)).removeprefix(prefix)
    at.button(key=f"rv:A:{run.id}:{row_id}").click().run()
    [review] = store.list_reviews(run.id)
    assert (review.source, review.reasons) == (
        "flagged",
        ["possible_verbosity_bias"],
    )
    assert not at.metric  # one doubtful row says nothing about the judge
    assert any("can't measure the judge" in c.value for c in at.caption)


def test_each_person_reviews_the_same_sample(start, store):
    run = _record(store, _pairs(3), _verdict())
    first = random_order(run, store.get_rows(run.id))[0].row_id
    at = start()
    at.button(key=f"rv:A:{run.id}:{first}").click().run()
    assert at.metric
    at.text_input(key="rv:name").set_value(" Sam ").run()
    assert not at.metric  # the agreement would give away what the judge and the first one said
    assert any("shows once you have answered" in c.value for c in at.caption)
    at.button(key=f"rv:B:{run.id}:{first}").click().run()
    assert {(r.reviewer, r.verdict) for r in store.list_reviews(run.id)} == {
        ("", "A"),
        ("Sam", "B"),
    }
    assert {m.label: m.value for m in at.metric}["Agreement with human votes"] == "50.0%"


def test_a_grade_is_given_on_the_scale_of_the_criteria(start, store):
    records = [PointwiseRecord(id=f"g{i}", task_description="t", output=f"o{i}") for i in range(3)]
    run = _record(store, records, make_pointwise_payload(("Clarity", 10), feedback=SECRET))
    first = random_order(run, store.get_rows(run.id))[0].row_id
    at = start()
    assert at.button(key=f"rv:save:{run.id}:{first}").disabled
    at.segmented_control(key=f"rv:score:{run.id}:{first}").set_value(4.0).run()
    at.button(key=f"rv:save:{run.id}:{first}").click().run()
    assert not at.exception, at.exception
    assert store.list_reviews(run.id)[0].score == pytest.approx(3 / 9)
    assert "You gave 0.33, the judge 1.00" in _page_text(at)


def test_the_texts_of_a_bundled_sample_are_known(start, store):
    records = load_sample("general_qa")
    grade = make_pointwise_payload(("Clarity", 8), feedback=SECRET)
    run = _record(store, records, grade, texts=False, dataset_source="sample:general_qa")
    first = random_order(run, store.get_rows(run.id))[0]
    task = next(r for r in records if r.id == first.row_id).task_description
    assert first.inputs is None
    assert task[:20] in _page_text(start()).replace("\\", "")


@pytest.mark.skipif(
    not hasattr(AppTest, "file_uploader"), reason="this Streamlit can't simulate uploads"
)
def test_a_run_without_texts_asks_for_its_dataset(start, store):
    records = _pairs(3)
    run = _record(store, records, _verdict(), texts=False)
    first = random_order(run, store.get_rows(run.id))[0].row_id
    at = start()
    assert "stored only hashes" in _page_text(at)
    assert not [b for b in at.button if b.key.startswith("rv:A:")]

    changed = [record.model_copy(update={"output_a": "changed"}) for record in records]
    for rows, readable in ((changed, False), (records, True)):
        content = "".join(row.model_dump_json(exclude_none=True) + "\n" for row in rows).encode()
        upload = (f"pairs-{readable}.jsonl", content, "application/jsonl")
        at.file_uploader(key="rv:upload").set_value(upload).run()
        assert not at.exception, at.exception
        assert bool([b for b in at.button if b.key == f"rv:A:{run.id}:{first}"]) is readable
        assert any("doesn't hold the texts" in w.value for w in at.warning) is not readable


def test_the_reviews_show_on_the_page_of_the_run(start, store):
    run = _record(store, _pairs(3), _verdict())
    order = random_order(run, store.get_rows(run.id))
    at = start("overview", id=run.id)
    assert "Agreement with people" not in [t.label for t in _open(at, "run").tabs]
    store.save_review(
        run.id, order[0].row_id, verdict="tie", comment="Both *fine*", source="random"
    )
    at = start("overview", id=run.id, row=order[0].row_id)
    _open(at, "run")
    assert "Agreement with people" in [t.label for t in at.tabs]
    assert any("Equally good" in i.value and "Both \\*fine\\*" in i.value for i in at.info)


def test_the_sample_can_be_downloaded_as_a_labelled_dataset(store, monkeypatch):
    from dashboard import reviews
    from llm_judge.datasets import load_rows
    from llm_judge.experiments import with_review_labels

    run = _record(store, _pairs(3), _verdict())
    rows = store.get_rows(run.id)
    first = random_order(run, rows)[0].row_id
    store.save_review(run.id, first, verdict="tie", source="random")
    found = with_review_labels(run, rows, store.list_reviews(run.id))
    text = reviews.labelled_jsonl(run, found, {r.row_id: r.inputs for r in rows})
    records, report = load_rows([json.loads(line) for line in text.splitlines()])
    assert report.ok
    assert [(r.id, r.human_winner) for r in records] == [(first, "tie")]


@pytest.mark.parametrize("graded", [False, True])
def test_an_answer_never_reaches_the_row_of_another_run(start, store, graded):
    """Every run saved from the Playground has one row, and its id is always "1"."""
    if graded:
        rows: list[Any] = [PointwiseRecord(id="1", task_description="t", output="o")]
        payload = make_pointwise_payload(("Clarity", 8))
    else:
        rows, payload = [_pairs(1)[0].model_copy(update={"id": "1"})], _verdict()
    other, shown = (_record(store, rows, payload, name=name) for name in ("other", "shown"))
    at = start(run=shown.id)
    assert at.selectbox(key="rv:run").value == shown.id
    if graded:
        at.segmented_control(key=f"rv:score:{shown.id}:1").set_value(7.0).run()
        at.selectbox(key="rv:run").set_value(other.id).run()
        assert at.segmented_control(key=f"rv:score:{other.id}:1").value is None
        assert at.button(key=f"rv:save:{other.id}:1").disabled
        return
    store.delete_run(shown.id)  # by somebody else
    at.button(key=f"rv:B:{shown.id}:1").click().run()
    assert not at.exception, at.exception
    assert store.list_reviews(other.id) == []
    assert any("was deleted" in w.value for w in at.warning)
    assert at.selectbox(key="rv:run").value == other.id


@pytest.fixture
def twins(store, monkeypatch) -> tuple[RunInfo, RunInfo]:
    """Two runs of one dataset in the same minute, the older one first.

    The browser returns the label of what was chosen. With one label for both, every click on
    the page exchanged one run for the other.
    """
    monkeypatch.setattr("llm_judge.experiments.store._now", lambda: "2026-12-28T20:06:00+00:00")
    older, newer = (_record(store, _pairs(6), _verdict(), name="twice") for _ in range(2))
    return older, newer


def test_an_answer_reaches_the_newer_of_two_runs_alike(start, store, twins):
    _, newer = twins
    first = random_order(newer, store.get_rows(newer.id))[0].row_id
    at = start()
    assert at.selectbox(key="rv:run").value == newer.id
    at.button(key=f"rv:B:{newer.id}:{first}").click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key="rv:run").value == newer.id
    assert [review.row_id for review in store.list_reviews(newer.id)] == [first]


def test_two_runs_alike_are_not_exchanged_in_a_comparison(start, twins):
    older, newer = twins
    at = start("compare")
    assert (at.selectbox(key="cmp:base").value, at.selectbox(key="cmp:cand").value) == (
        older.id,
        newer.id,
    )
    at.button(key="cmp:swap").click().run()
    at.slider(key="cmp:effect").set_value(0.05).run()  # now the browser has sent the labels
    assert not at.exception, at.exception
    assert at.selectbox(key="cmp:base").value == newer.id
    assert at.selectbox(key="cmp:cand").value == older.id


def test_two_runs_alike_are_not_exchanged_in_the_judge_agreement(start, twins):
    older, newer = twins
    at = start("reliability")
    for _ in range(2):  # the second time, the browser has sent the labels
        assert at.selectbox(key="rel:ra").value == newer.id
        assert at.selectbox(key="rel:rb").value == older.id
        at.run()
        assert not at.exception, at.exception


@pytest.mark.parametrize("key", ["an:dist", "an:crit"])
def test_analytics_keeps_the_newer_of_two_runs_alike(start, twins, key):
    _, newer = twins
    at = start("analytics")
    at.session_state["an:tab"] = {"an:dist": "Scores", "an:crit": "Criteria"}[key]
    at.run()
    assert at.selectbox(key=key).value == newer.id
    at.run()
    assert not at.exception, at.exception
    assert at.selectbox(key=key).value == newer.id


def test_the_label_of_a_run_stays_when_another_like_it_is_recorded(store, twins):
    older, newer = twins
    labels = run_labels(store.list_runs())
    assert labels[older.id] == run_label(older) == run_labels([older])[older.id]
    assert labels[newer.id] == f"{run_label(newer)} ({newer.id[-6:]})"


def test_a_link_with_the_start_of_an_id_opens_that_run_or_none(start, store):
    runs = [_record(store, _pairs(1), _verdict(), name=f"r{i}") for i in range(4)]
    for page, parameter in (("review", "run"), ("compare", "candidate")):
        assert start(page, **{parameter: runs[0].id[:4]}).title  # the year: any run, but no error
    at = start(run=runs[3].id[:-1])
    assert at.selectbox(key="rv:run").value == runs[3].id
