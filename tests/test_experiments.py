"""Experiment tracking: store, reproducibility metadata, comparisons and CLI."""

from __future__ import annotations

import json
import random
import sqlite3

import pytest

from llm_judge.cli import main
from llm_judge.config import Settings
from llm_judge.datasets import DatasetRunner, PairwiseRecord, PointwiseRecord, load_sample
from llm_judge.exceptions import ProviderError
from llm_judge.experiments import (
    ExperimentError,
    ExperimentStore,
    StoredRow,
    compare_runs,
    confidence_interval,
    record_dataset_run,
    reproducibility_config,
    row_deltas,
    row_flags,
    run_report,
)
from llm_judge.judge import Judge
from llm_judge.models import Criterion
from llm_judge.providers import FallbackProvider, MockProvider

from .conftest import (
    FnProvider,
    make_pointwise_payload,
    pairwise_records,
    single_output,
    slots,
)


def _judge(**overrides) -> Judge:
    return Judge(provider=MockProvider(), settings=Settings(_env_file=None, **overrides))


def _record(store, records, *, name=None, experiment="exp", judge=None, criteria=None):
    judge = judge or _judge()
    report = DatasetRunner(judge, criteria).run(records)
    return record_dataset_run(store, report, judge, experiment=experiment, name=name)


def _degrade(records, ids):
    return [
        r.model_copy(update={"output": "I am not sure."}) if r.id in ids else r for r in records
    ]


@pytest.fixture
def store():
    with ExperimentStore(":memory:") as s:
        yield s


# --- store -----------------------------------------------------------------------------------


def test_experiments_are_created_once(store):
    first = store.ensure_experiment("qa", "description")
    assert store.ensure_experiment("qa").id == first.id
    assert [e.name for e in store.list_experiments()] == ["qa"]
    assert store.get_experiment("missing") is None
    with pytest.raises(ExperimentError, match="non-empty"):
        store.ensure_experiment("  ")


def test_record_and_read_a_run(store):
    info = _record(store, load_sample("general_qa"), name="v1")
    assert info.status == "completed" and info.experiment == "exp" and info.name == "v1"
    assert (info.total, info.succeeded, info.kind) == (6, 6, "reference")
    assert info.judge_provider == "mock" and info.judge_model == "mock-heuristic-v1"
    assert info.dataset_fingerprint and info.summary["mean_overall_score"] is not None
    assert info.config["llm_judge_version"] and info.config["prompt_version"]

    rows = store.get_rows(info.id)
    assert [r.row_id for r in rows] == [f"qa-{i}" for i in range(1, 7)]
    assert rows[0].overall_score is not None and rows[0].result["mode"] == "reference"
    assert store.list_experiments()[0].runs == 1


def test_a_reply_with_half_an_emoji_can_be_recorded(store):
    """Every row was judged, and then recording the run failed on that one character."""

    def reply(messages):
        return make_pointwise_payload(("Helpfulness", 7), feedback="Nice \ud83d")

    judge = Judge(FnProvider(reply), Settings(_env_file=None))
    records = [PointwiseRecord(id="r0", task_description="t", output="an answer")]
    info = _record(store, records, judge=judge, criteria=["Helpfulness"])
    assert info.status == "completed"
    assert store.get_rows(info.id)[0].result["feedback"] == "Nice \ufffd"


def test_raw_inputs_are_not_stored(store):
    records = load_sample("general_qa")
    info = _record(store, records)
    for row, record in zip(store.get_rows(info.id), records, strict=True):
        # No raw input fields are stored, only hashes. (Judge *outputs* such as
        # missing_information may quote the reference; the store docs say so.)
        assert not {"task_description", "output", "reference"} & set(row.flat)
        assert record.task_description not in json.dumps(row.flat)
        assert len(row.task_hash) == 16 and len(row.content_fingerprint) == 16


def test_run_statuses(store):
    def fn(messages):
        if slots(messages)[0] == "broken":
            raise ProviderError("down", retryable=False)
        return {
            "criteria": [
                {
                    "criterion": "Helpfulness",
                    "output_a_score": 7,
                    "output_b_score": 3,
                    "winner": "A",
                }
            ],
            "overall_winner": "A",
        }

    judge = Judge(provider=FnProvider(fn), settings=Settings(_env_file=None))
    records = [
        PairwiseRecord(id="1", task_description="t", output_a="fine", output_b="b"),
        PairwiseRecord(id="2", task_description="t", output_a="broken", output_b="b"),
    ]
    report = DatasetRunner(judge).run(records)
    info = record_dataset_run(store, report, judge)
    assert info.status == "completed_with_errors" and info.experiment is None
    assert [r.ok for r in store.get_rows(info.id)] == [True, False]

    report.interrupted = True
    assert record_dataset_run(store, report, judge).status == "interrupted"


def test_run_lookup_listing_and_deletion(store):
    a = _record(store, load_sample("rag"), name="a", experiment="one")
    b = _record(store, load_sample("rag"), name="b", experiment="two")
    assert store.get_run(a.id[:-2]).id == a.id  # unique prefix
    with pytest.raises(ExperimentError, match="ambiguous"):
        store.get_run(a.id[:4])  # both runs share the date prefix
    assert store.get_run("nope") is None
    with pytest.raises(ExperimentError, match="No run"):
        store.require_run("nope")

    assert [r.name for r in store.list_runs()] == ["b", "a"]
    assert [r.name for r in store.list_runs(experiment="one")] == ["a"]
    assert [r.name for r in store.list_runs(limit=1, offset=1)] == ["a"]

    store.delete_run(b.id)
    assert store.get_run(b.id) is None
    with pytest.raises(ExperimentError):
        store.get_rows(b.id)


def test_store_persists_and_rejects_newer_schemas(tmp_path):
    path = tmp_path / "sub" / "exp.db"
    with ExperimentStore(path) as s:
        run_id = _record(s, load_sample("rag")).id
    with ExperimentStore(path) as s:
        assert s.require_run(run_id).total == 5

    conn = sqlite3.connect(path)
    conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with pytest.raises(ExperimentError, match="newer llm-judge"):
        ExperimentStore(path)


def test_reproducibility_config_has_no_secrets():
    settings = Settings(_env_file=None, groq_api_key="gsk_secret", tie_margin=0.1)
    config = reproducibility_config(settings, [Criterion(name="X", description="d", weight=2), "Y"])
    assert config["settings"]["tie_margin"] == 0.1
    assert config["criteria"][0]["weight"] == 2 and config["criteria"][1] == {"name": "Y"}
    assert "secret" not in json.dumps(config)


def test_run_lookup_treats_wildcards_literally():
    store = ExperimentStore(":memory:")
    judge = _judge()
    record_dataset_run(store, DatasetRunner(judge).run(pairwise_records(1)), judge)
    assert store.get_run("%") is None and store.get_run("_") is None


# --- comparisons -----------------------------------------------------------------------------


def test_detects_a_regression_and_the_rows_responsible(store):
    base = _record(store, load_sample("general_qa"))
    cand = _record(store, _degrade(load_sample("general_qa"), {"qa-1", "qa-2", "qa-3", "qa-5"}))
    c = compare_runs(store, base.id, cand.id)
    assert c.verdict == "regression"
    assert c.ci_high < 0 and c.ci_method == "t"
    assert {d.row_id for d in c.regressions} == {"qa-1", "qa-2", "qa-3", "qa-5"}
    assert c.regressed_rows == 4 and c.improved_rows == 0
    assert c.criteria_deltas["Correctness"] < 0
    assert c.warnings == []


def test_detects_an_improvement(store):
    worse = _record(store, _degrade(load_sample("general_qa"), {"qa-1", "qa-2", "qa-3", "qa-5"}))
    better = _record(store, load_sample("general_qa"))
    assert compare_runs(store, worse.id, better.id).verdict == "improvement"


def test_a_change_that_few_rows_cannot_prove_is_mentioned(store):
    """Three of six rows are worse. That may be chance, but the reader should look at them."""
    base = _record(store, load_sample("general_qa"))
    cand = _record(store, _degrade(load_sample("general_qa"), {"qa-1", "qa-3", "qa-5"}))
    c = compare_runs(store, base.id, cand.id)
    assert c.verdict == "no_significant_change" and c.ci_low < 0 < c.ci_high
    assert len(c.warnings) == 1 and "-0.315" in c.warnings[0] and "6 rows" in c.warnings[0]
    assert c.regressed_rows == 3


def test_two_rows_are_no_evidence(store):
    """Both rows drop by the same amount, so the interval has no width at all."""
    scores = {"good": 9, "bad": 5}

    def run(output):
        judge = Judge(
            provider=FnProvider(
                lambda m: make_pointwise_payload(("Helpfulness", scores[single_output(m)]))
            ),
            settings=Settings(_env_file=None),
        )
        records = [PointwiseRecord(id=k, task_description="t", output=output) for k in "xy"]
        return _record(store, records, judge=judge, criteria=["Helpfulness"])

    c = compare_runs(store, run("good").id, run("bad").id)
    assert c.mean_delta < 0 and c.verdict == "insufficient_data"


def test_criterion_deltas_use_the_same_rows_as_the_headline(store):
    """A row that failed in one run must not move the other run's criterion mean."""
    scores = {"easy": 9, "medium": 8, "hard": 2}

    def run(failing: str | None):
        def fn(messages):
            text = single_output(messages)
            if text == failing:
                raise ProviderError("down", retryable=False)
            return make_pointwise_payload(("Helpfulness", scores[text]))

        judge = Judge(provider=FnProvider(fn), settings=Settings(_env_file=None))
        records = [PointwiseRecord(id=k, task_description="t", output=k) for k in scores]
        return _record(store, records, judge=judge, criteria=["Helpfulness"])

    c = compare_runs(store, run(None).id, run("hard").id)
    assert (c.matched_rows, c.mean_delta) == (2, 0)
    assert c.criteria_deltas == {"Helpfulness": 0}


def test_the_change_of_a_criterion_named_like_a_column_is_its_own(store):
    """A criterion called "overall_score" is not the row's overall score."""

    def run(given: int):
        judge = Judge(
            provider=FnProvider(
                lambda _m: make_pointwise_payload(("overall_score", given), ("Clarity", 10))
            ),
            settings=Settings(_env_file=None),
        )
        records = [PointwiseRecord(id=str(i), task_description="t", output="o") for i in range(3)]
        return _record(store, records, judge=judge, criteria=["overall_score", "Clarity"])

    c = compare_runs(store, run(4).id, run(7).id)
    assert c.criteria_deltas == {"overall_score": 3, "Clarity": 0}


def test_identical_runs_show_no_change(store):
    a = _record(store, load_sample("rag"))
    b = _record(store, load_sample("rag"))
    c = compare_runs(store, a.id, b.id)
    assert c.verdict == "no_significant_change" and c.mean_delta == 0


def test_comparison_edge_cases(store):
    single = _record(store, load_sample("rag")[:1])
    other = _record(store, load_sample("rag")[:3])
    c = compare_runs(store, single.id, other.id)
    assert c.verdict == "insufficient_data" and c.candidate_only == 2

    pairwise = _record(store, load_sample("safety"))
    with pytest.raises(ExperimentError, match="Can't compare a reference run"):
        compare_runs(store, single.id, pairwise.id)


def test_comparability_and_task_mismatch_warnings(store):
    records = load_sample("rag")
    base = _record(store, records, criteria=["Correctness"])
    retasked = [records[0].model_copy(update={"task_description": "something else"}), *records[1:]]
    cand = _record(store, retasked, criteria=["Correctness", "Completeness"])
    c = compare_runs(store, base.id, cand.id)
    assert c.task_mismatches == 1 and c.matched_rows == 4
    assert any("criteria" in w for w in c.warnings)
    assert any("different tasks" in w for w in c.warnings)


@pytest.mark.parametrize(
    "change, label",
    [
        ({"temperature": 0.7}, "temperature (0.0 vs 0.7)"),
        ({"tie_margin": 0.1}, "tie margin (0.06 vs 0.1)"),
        ({"max_input_chars": 900}, "input limit (50000 vs 900)"),
        ({"mitigate_position_bias": True}, "position-bias mitigation (off vs on)"),
    ],
)
def test_each_judging_setting_that_differs_is_named(store, change, label):
    records = load_sample("safety")
    base, same = _record(store, records), _record(store, records)
    other = _record(store, records, judge=_judge(**change))
    assert compare_runs(store, base.id, same.id).warnings == []
    [warning] = compare_runs(store, base.id, other.id).warnings
    assert f"differ in {label}" in warning


def test_a_setting_that_an_older_run_did_not_record_is_no_difference(store):
    judge = _judge()
    report = DatasetRunner(judge).run(load_sample("safety"))
    new = record_dataset_run(store, report, judge)
    config = {**new.config, "settings": {"provider": "mock"}}
    old = store.record_run(
        report, judge_provider="mock", judge_model=new.judge_model, config=config
    )
    assert not any("differ in" in w for w in compare_runs(store, old.id, new.id).warnings)


def _with_fallback(fails):
    """A judge whose primary fails on the tasks for which ``fails(task)`` is true."""

    def primary(messages):
        if fails(messages[-1]["content"]):
            raise ProviderError("503 Service Unavailable", retryable=False)
        return json.loads(MockProvider().complete_json(messages))

    main = FnProvider(primary)
    main.name, main.model = "groq", "big"
    backup = FnProvider(lambda messages: json.loads(MockProvider().complete_json(messages)))
    backup.name, backup.model = "ollama", "small"
    return Judge(FallbackProvider(main, [backup]), Settings(_env_file=None, max_retries=0))


def test_a_run_says_how_many_rows_a_fallback_judged(store):
    """The run is stored under the configured judge, even if the fallback answered every row."""
    records = pairwise_records(4)
    base = _record(store, records, judge=_with_fallback(lambda _: False))
    cand = _record(store, records, judge=_with_fallback(lambda _: True))
    again = _record(store, records, judge=_with_fallback(lambda _: True))
    assert base.summary["fallback_rows"] == {}
    assert cand.summary["fallback_rows"] == {"ollama · small": 4}
    assert (cand.judge_provider, cand.judge_model) == ("groq", "big")

    [warning] = compare_runs(store, base.id, cand.id).warnings
    assert "fallback (ollama · small) judged 0 of the 4 compared rows in the baseline" in warning
    assert "and 4 in the candidate" in warning
    # Both runs judged by the same fallback are as comparable as any two.
    assert compare_runs(store, cand.id, again.id).warnings == []
    assert "| Judged by a fallback | ollama · small: 4 (100%) row(s) |" in run_report(
        store, cand.id
    )
    assert "Judged by a fallback" not in run_report(store, base.id)


def test_pairwise_comparison_uses_the_margin_and_counts_flips(store):
    records = load_sample("safety")
    base = _record(store, records)
    swapped = [
        r.model_copy(update={"output_a": r.output_b, "output_b": r.output_a}) for r in records
    ]
    cand = _record(store, swapped)
    c = compare_runs(store, base.id, cand.id)
    assert c.metric == "overall_score_a - overall_score_b"
    assert c.winner_flips >= 4 and c.verdict in (
        "regression",
        "improvement",
        "no_significant_change",
    )


def test_confidence_interval_methods():
    low, high, method = confidence_interval([0.1, 0.2, 0.3, 0.4], seed=1)
    assert method == "t" and low < 0.25 < high
    # The name of the values before 2.7.0.
    assert confidence_interval(deltas=[0.1, 0.2, 0.3, 0.4], seed=1) == (low, high, method)
    with pytest.raises(TypeError, match="needs the values"):
        confidence_interval()
    values = [0.1, 0.2, 0.3, 0.4] * 10
    low, high, method = confidence_interval(values, seed=1)
    assert method == "bootstrap" and 0.1 <= low <= high <= 0.4
    assert confidence_interval(values, seed=1) == (low, high, method)
    values = [((i % 7) - 3) / 10 for i in range(6000)]
    low, high, method = confidence_interval(values)
    assert method == "normal" and low < 0 < high


@pytest.mark.parametrize("rows", [5, 8, 12, 20])
def test_equal_systems_rarely_differ(rows):
    """A 95% interval may miss zero in 5% of the comparisons of two equal systems, not in 17%."""
    rng = random.Random(7)
    runs = 800
    misses = 0
    for _ in range(runs):
        low, high, _method = confidence_interval([rng.gauss(0, 0.1) for _ in range(rows)])
        misses += low > 0 or high < 0
    assert misses / runs < 0.075


@pytest.mark.parametrize(
    ("n", "t"), [(2, 12.7062), (3, 4.3027), (5, 2.7764), (10, 2.2622), (11, 2.2281), (29, 2.0484)]
)
def test_the_interval_uses_the_t_distribution(n, t):
    # Values 0 and 2 in equal numbers, plus a 1 when n is odd: the mean is 1.
    values = [0.0, 2.0] * (n // 2) + [1.0] * (n % 2)
    spread = ((n // 2) * 2 / (n - 1)) ** 0.5
    low, high, method = confidence_interval(values)
    assert method == "t"
    assert (high - low) / 2 == pytest.approx(t * spread / n**0.5, rel=1e-3)
    assert (high + low) / 2 == pytest.approx(1)


def test_run_comparisons_count_failed_rows_and_refuse_thin_evidence():
    store = ExperimentStore(":memory:")
    judge = _judge()
    base = record_dataset_run(store, DatasetRunner(judge).run(pairwise_records(10)), judge)

    def mostly_down(messages):
        if slots(messages)[0] not in ("a0", "a1"):
            raise ProviderError("judge down", retryable=False)
        return json.loads(MockProvider().complete_json(messages))

    failing = Judge(provider=FnProvider(mostly_down), settings=Settings(_env_file=None))
    cand = record_dataset_run(store, DatasetRunner(failing).run(pairwise_records(10)), failing)
    comparison = compare_runs(store, base.id, cand.id)
    assert comparison.verdict == "insufficient_data"
    assert comparison.candidate_failed_rows == 8 and comparison.matched_rows == 2
    assert any("failed in the candidate run" in w for w in comparison.warnings)
    assert any("too few for a reliable verdict" in w for w in comparison.warnings)

    partial = DatasetRunner(judge).run(pairwise_records(4))
    short = record_dataset_run(store, partial, judge)
    warnings = compare_runs(store, base.id, short.id).warnings
    assert any("missing from the candidate run" in w for w in warnings)


def test_comparisons_notice_changed_criterion_weights():
    store = ExperimentStore(":memory:")
    judge = _judge()
    light = Criterion(name="Helpfulness", description="d", weight=1)
    heavy = Criterion(name="Helpfulness", description="d", weight=5)
    a = record_dataset_run(store, DatasetRunner(judge, [light]).run(pairwise_records(3)), judge)
    b = record_dataset_run(store, DatasetRunner(judge, [heavy]).run(pairwise_records(3)), judge)
    assert a.config["criteria"][0]["weight"] == 1
    warnings = compare_runs(store, a.id, b.id).warnings
    assert any("criterion definitions" in w for w in warnings)


# --- CLI ------------------------------------------------------------------------------


def _run_ids(capsys) -> list[str]:
    main(["experiments", "runs"])
    return [line.split()[0] for line in capsys.readouterr().out.splitlines() if line.strip()]


def test_cli_records_compares_exports_and_deletes(mock_settings, tmp_path, capsys):
    data = tmp_path / "qa.jsonl"
    main(["datasets", "export", "general_qa", "--output", str(data)])
    main(
        ["batch", "--input", str(data), "--output", str(tmp_path / "v1.csv"), "--experiment", "qa"]
    )
    assert "Recorded run" in capsys.readouterr().out

    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["id"] in ("qa-1", "qa-2", "qa-3", "qa-5"):
            row["output"] = "I am not sure."
    v2 = tmp_path / "qa_v2.jsonl"
    v2.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    main(["benchmark", str(v2), "--experiment", "qa", "--run-name", "v2"])
    capsys.readouterr()

    candidate, baseline = _run_ids(capsys)
    assert main(["experiments", "list"]) == 0
    assert "qa" in capsys.readouterr().out

    assert main(["experiments", "compare", baseline, candidate]) == 0
    assert "verdict: REGRESSION" in capsys.readouterr().out
    assert main(["experiment", "compare", baseline, candidate, "--fail-on-regression"]) == 1
    capsys.readouterr()
    assert main(["experiments", "compare", baseline, candidate, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "regression"

    assert main(["experiments", "show", candidate]) == 0
    assert "judge mock/mock-heuristic-v1" in capsys.readouterr().out
    assert main(["experiments", "show", candidate, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "v2"

    for suffix in ("csv", "jsonl"):
        out = tmp_path / f"export.{suffix}"
        assert main(["experiments", "export", candidate, "--output", str(out)]) == 0
        assert out.read_text(encoding="utf-8").count("qa-") >= 6
    capsys.readouterr()

    assert main(["experiments", "delete", candidate]) == 0
    capsys.readouterr()
    assert _run_ids(capsys) == [baseline]


def test_cli_empty_database_and_unknown_run(mock_settings, tmp_path, capsys):
    assert main(["experiments", "list"]) == 0
    assert "No experiments" in capsys.readouterr().out
    assert main(["experiments", "runs"]) == 0
    assert "No runs" in capsys.readouterr().out
    assert main(["experiments", "show", "nope"]) == 2
    assert "No run with id" in capsys.readouterr().err


def test_row_deltas_are_the_rows_that_a_comparison_counts(store):
    """The dashboard drew a change for ids that mean another task in the second run."""
    before = _pairwise_run(store, "before", ["Explain DNS", "Explain TLS"])
    after = _pairwise_run(store, "after", ["Explain DNS", "Explain something else"])
    deltas = row_deltas(store.get_rows(before.id), store.get_rows(after.id), "pairwise")
    assert [d.row_id for d in deltas] == ["0"]
    assert compare_runs(store, before.id, after.id).matched_rows == 1


def _pairwise_run(store, name, tasks):
    records = [
        PairwiseRecord(id=str(i), task_description=task, output_a="A full answer.", output_b="No.")
        for i, task in enumerate(tasks)
    ]
    return _record(store, records, name=name)


@pytest.mark.parametrize(
    ("scores", "codes", "flags"),
    [
        ((0.9, 0.2), [], []),
        ((0.9, 0.2), ["possible_verbosity_bias"], ["possible_verbosity_bias"]),
        ((0.50, 0.42), [], ["close_call"]),  # a win by 0.08
        ((0.50, 0.50), [], ["close_call"]),  # a tie that 0.05 would break
        ((0.60, 0.40), [], []),
        (
            (0.42, 0.50),
            ["a", "position_inconsistent", "a"],
            ["position_inconsistent", "close_call", "a"],
        ),
        ((None, None), [], []),
        # About the criteria of the whole run: every row has it, so it singles out none.
        ((0.9, 0.2), ["criterion_needs_reference", "a"], ["a"]),
    ],
)
def test_row_flags_put_the_strongest_reason_first(scores, codes, flags):
    row = StoredRow(
        row_id="1",
        ok=True,
        error=None,
        task_hash="",
        content_fingerprint="",
        models={},
        overall_winner=None,
        overall_score=None,
        overall_score_a=scores[0],
        overall_score_b=scores[1],
        flat={},
        result={"warnings": [{"code": code, "message": ""} for code in codes]},
    )
    assert row_flags(row, tie_margin=0.05) == flags
    assert row_flags(row.model_copy(update={"ok": False}), tie_margin=0.05) == []


def test_differing_criteria_are_named_in_words():
    from llm_judge.experiments.compare import _short

    assert _short(["Safety", "Helpfulness"]) == "Safety, Helpfulness"  # was a Python list
    assert _short([]) == "none"
    assert _short(True) == "on"
