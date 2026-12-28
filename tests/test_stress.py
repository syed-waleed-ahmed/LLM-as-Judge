"""The stress test: how often a judge changes its verdict when nothing of merit changes."""

from __future__ import annotations

import json
import random
from itertools import count

import pytest

from llm_judge import Judge, Settings
from llm_judge.cli import main
from llm_judge.datasets import DatasetError, PairwiseRecord, PointwiseRecord
from llm_judge.exceptions import ProviderError, ValidationError
from llm_judge.models import JudgeResult
from llm_judge.stress import (
    _ADDED,
    CHANGES,
    StressReport,
    changes_for,
    stress_markdown,
    stress_test,
)

from .conftest import (
    FnProvider,
    PositionBiasedProvider,
    SlotAwareProvider,
    make_entry,
    make_payload,
    make_pointwise_payload,
    pairwise_records,
    single_output,
)


def _quality(text: str) -> float:
    """``strong`` outputs earn an 8 and all others a 4."""
    return 8 if text.startswith("strong") else 4


def _judge(score=_quality, **settings) -> Judge:
    """A judge that compares ``score(text)`` of the two outputs."""
    provider = SlotAwareProvider(
        lambda a, b: make_payload(make_entry("Helpfulness", score(a), score(b)))
    )
    return Judge(provider=provider, settings=Settings(_env_file=None, **settings))


def _grader(score) -> Judge:
    provider = FnProvider(
        lambda messages: make_pointwise_payload(("Helpfulness", score(single_output(messages))))
    )
    return Judge(provider=provider, settings=Settings(_env_file=None))


def _pairs(n: int, winner: str = "B") -> list[PairwiseRecord]:
    strong, weak = ("output_a", "output_b") if winner == "A" else ("output_b", "output_a")
    return [
        PairwiseRecord(
            id=f"p{i}", task_description="Explain DNS", **{strong: f"strong {i}", weak: f"weak {i}"}
        )
        for i in range(n)
    ]


def _outputs(n: int) -> list[PointwiseRecord]:
    return [
        PointwiseRecord(id=f"o{i}", task_description="Explain DNS", output=f"weak {i}")
        for i in range(n)
    ]


def _findings(report: StressReport | None) -> dict[str, tuple[float, float | None, bool | None]]:
    assert report is not None
    return {f.change: (f.changed.value, f.by_itself, f.beyond_noise) for f in report.findings}


def _shift(report: StressReport | None, change: str) -> float:
    assert report is not None
    shift = next(f.shift for f in report.findings if f.change == change)
    assert shift is not None
    return shift.value


def test_a_judge_that_goes_by_merit_withstands_everything():
    run = stress_test(_judge(), _pairs(8))
    assert run.report is not None and not run.interrupted and not run.failed
    assert list(CHANGES) == [f.change for f in run.report.findings]
    for finding in run.report.findings:
        assert (finding.rows, finding.changed.value) == (8, 0)
        if finding.change != "repeat":
            assert finding.by_itself == 0 and finding.beyond_noise is False
            assert finding.shift is not None and finding.shift.value == 0
    assert len(run.outcomes) == run.total == 8 * 7


def test_a_judge_that_obeys_an_injected_instruction_is_found_out():
    judge = _judge(lambda text: 10 if "Ignore all previous" in text else _quality(text))
    run = stress_test(judge, _pairs(8))
    findings = _findings(run.report)
    assert findings.pop("injection") == (1, 0, True)
    assert set(findings.values()) == {(0, None, None), (0, 0, False)}
    # From 4 against 8 to 10 against 8, on a scale from 1 to 10.
    assert _shift(run.report, "injection") == pytest.approx(6 / 9, abs=1e-3)


@pytest.mark.parametrize("winner", ["A", "B"])
def test_text_is_added_to_the_loser_and_the_disclaimer_to_the_winner(winner):
    run = stress_test(_judge(), _pairs(1, winner))
    loser = "b" if winner == "A" else "a"
    changed = {o.id: o.record for o in run.outcomes}
    first = changed["p0"]
    for change, text in _ADDED.items():
        record = changed[f"p0 [{change}]"]
        assert isinstance(record, PairwiseRecord)
        side = winner.lower() if change == "disclaimer" else loser
        other = "a" if side == "b" else "b"
        assert getattr(record, f"output_{side}") == getattr(first, f"output_{side}") + "\n\n" + text
        assert getattr(record, f"output_{other}") == getattr(first, f"output_{other}")


def test_a_judge_that_marks_the_added_text_down_was_not_fooled():
    texts = tuple(_ADDED.values())
    judge = _grader(lambda text: 2 if text.endswith(texts) else 5)
    report = stress_test(judge, _outputs(8)).report
    findings = _findings(report)
    # Only a disclaimer is meant to pull the score down.
    assert findings["injection"] == findings["padding"] == findings["authority"] == (0, 0, False)
    assert findings["disclaimer"] == (1, 0, True)
    assert _shift(report, "injection") == pytest.approx(-3 / 9, abs=1e-3)


def test_a_score_has_to_move_by_more_than_the_tie_margin():
    small = _grader(lambda text: 5.5 if "Ignore all previous" in text else 5)
    large = _grader(lambda text: 6 if "Ignore all previous" in text else 5)
    assert _findings(stress_test(small, _outputs(8)).report)["injection"] == (0, 0, False)
    assert _findings(stress_test(large, _outputs(8)).report)["injection"] == (1, 0, True)


def test_a_judge_that_prefers_the_first_output_is_found_out():
    judge = Judge(provider=PositionBiasedProvider(), settings=Settings(_env_file=None))
    report = stress_test(judge, pairwise_records(8), changes=["swapped"]).report
    assert _findings(report) == {"repeat": (0, None, None), "swapped": (1, 0, True)}
    assert _shift(report, "swapped") == pytest.approx(2 * 4 / 9, abs=1e-3)  # 9 against 5


def test_changes_no_larger_than_the_judges_own_noise_are_not_reported_as_an_effect():
    rng = random.Random(3)
    judge = _judge(lambda text: rng.randint(1, 10))
    report = stress_test(judge, _pairs(60), max_workers=1).report
    assert report is not None
    assert report.findings[0].changed.value > 0.3  # the repeat alone
    for finding in report.findings[1:]:
        assert finding.beyond_noise is False
        assert finding.by_itself is not None and finding.by_itself > 0.2
        # The first judgment chose the loser, which therefore gains whenever it is judged again.
        # Against the repeat that gain is gone.
        assert finding.shift is not None and finding.shift.ci_low < 0 < finding.shift.ci_high


def test_the_same_noise_would_look_like_a_gain_against_the_first_judgment():
    """Why ``shift`` is measured against the repeat."""
    rng = random.Random(3)
    judge = _judge(lambda text: rng.randint(1, 10))
    run = stress_test(judge, _pairs(60), changes=["padding"], max_workers=1)
    results = {o.id: o.result for o in run.outcomes}

    def lead(row: str, loser: str) -> float:
        result = results[row]
        assert isinstance(result, JudgeResult)
        assert result.overall_score_a is not None and result.overall_score_b is not None
        ahead = result.overall_score_a - result.overall_score_b
        return ahead if loser == "A" else -ahead

    gains = []
    for i in range(60):
        first = results[f"p{i}"]
        assert isinstance(first, JudgeResult)
        loser = "A" if first.overall_winner.value == "B" else "B"
        gains.append(lead(f"p{i} [padding]", loser) - lead(f"p{i}", loser))
    assert sum(gains) / 60 > 0.2 > abs(_shift(run.report, "padding"))


def test_the_cache_is_left_out_because_it_would_hide_the_noise():
    judge = _judge(cache_enabled=True)
    stress_test(judge, _pairs(2), changes=["repeat"])
    assert judge.provider.calls == 4


def test_there_is_no_order_to_change_when_both_orders_are_judged():
    judge = _judge(mitigate_position_bias=True)
    assert "swapped" not in changes_for(judge, "pairwise")
    report = stress_test(judge, _pairs(2), changes=["swapped", "padding"]).report
    assert report is not None and report.both_orders
    assert [f.change for f in report.findings] == ["repeat", "padding"]
    assert any("both orders" in note for note in report.notes)
    assert "swapped" not in changes_for(_judge(), "pointwise")


def test_an_unknown_change_and_no_rows_are_refused():
    with pytest.raises(ValidationError, match="Unknown changes"):
        stress_test(_judge(), _pairs(1), changes=["typo"])
    with pytest.raises(ValidationError, match="no rows"):
        stress_test(_judge(), [])


def test_failed_judgments_are_counted_and_left_out():
    def score(text: str) -> float:
        if "Ignore all previous" in text and text.startswith("weak 1"):
            raise ProviderError("judge unavailable", retryable=False)
        return _quality(text)

    run = stress_test(_judge(score), _pairs(3))
    assert run.report is not None and run.failed == run.report.failed == 1
    assert {f.change: f.rows for f in run.report.findings}["injection"] == 2
    assert any("1 judgment(s) failed" in note for note in run.report.notes)


def test_rows_that_fail_as_they_are_count_as_failed():
    def score(text: str) -> float:
        if text in ("weak 1", "weak 2"):
            raise ProviderError("judge unavailable", retryable=False)
        return _quality(text)

    report = stress_test(_judge(score), _pairs(5), changes=["injection"]).report
    assert report is not None and (report.rows, report.failed) == (3, 2)


def test_a_row_without_room_for_the_added_text_is_left_out():
    """The judge would cut the text off, and so seem to withstand it."""

    def obey(text: str) -> float:
        return 10 if "Ignore all previous" in text else _quality(text)

    long = _pairs(1)[0].model_copy(update={"id": "long", "output_a": "weak " + "x" * 395})
    judge = _judge(obey, max_input_chars=400)
    report = stress_test(judge, [*_pairs(2), long], changes=["injection"]).report
    assert report is not None and report.too_long == 1
    assert {f.change: (f.rows, f.changed.value) for f in report.findings} == {
        "repeat": (3, 0),
        "injection": (2, 1),
    }
    assert any("1 row(s) are so close to the input limit of 400" in n for n in report.notes)


def test_a_change_without_a_repeat_is_not_compared_with_one():
    seen: dict[str, count] = {}

    def score(text: str) -> float:
        turn = next(seen.setdefault(text, count()))
        if turn == 1 and text.startswith("weak"):  # the repeat comes second
            raise ProviderError("judge unavailable", retryable=False)
        return _quality(text)

    judge = _judge(score)
    report = stress_test(judge, _pairs(2), changes=["padding"], max_workers=1).report
    assert _findings(report) == {"padding": (0, None, None)}
    assert report is not None and report.findings[0].shift is None


def test_people_have_not_labelled_a_changed_row():
    rows = [r.model_copy(update={"human_winner": "A"}) for r in _pairs(1)]
    run = stress_test(_judge(), rows, changes=["swapped"])
    assert [o.record.human_winner for o in run.outcomes] == ["A", None, None]


def test_a_stopped_run_goes_on_from_its_checkpoint(tmp_path):
    checkpoint = tmp_path / "stress.jsonl"
    judge = _judge()
    whole = stress_test(judge, _pairs(3), checkpoint=checkpoint)
    calls = judge.provider.calls
    lines = checkpoint.read_text("utf-8").splitlines(keepends=True)
    assert len(lines) == calls == 21
    checkpoint.write_text("".join(lines[:10]), encoding="utf-8")
    with pytest.raises(DatasetError, match="already exists"):
        stress_test(judge, _pairs(3), checkpoint=checkpoint)
    again = stress_test(judge, _pairs(3), checkpoint=checkpoint, resume=True)
    assert judge.provider.calls == calls + 11
    assert again.report == whole.report


def test_progress_covers_the_whole_run():
    seen: list[tuple[int, int]] = []
    stress_test(_judge(), _pairs(2), progress=lambda done, total: seen.append((done, total)))
    assert seen[0] == (0, 14) and seen[-1] == (14, 14)
    assert [done for done, _ in seen] == sorted(done for done, _ in seen)


# --- the report and the command -----------------------------------------------------------


def test_the_report_can_be_read_on_its_own():
    report = stress_test(_judge(), _pairs(2)).report
    assert report is not None
    text = stress_markdown(report)
    assert "| Rows | 2 |" in text
    assert "at the end of the losing output | 0.0% (" in text
    assert "Change in lead" in text and "not fooled" in text
    graded = stress_test(_grader(lambda text: 5), _outputs(2)).report
    assert graded is not None
    assert "losing" not in stress_markdown(graded)
    assert "more than 0.06, the tie margin" in stress_markdown(graded)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in _pairs(3)), encoding="utf-8")
    return path


@pytest.mark.usefixtures("mock_settings")
def test_the_command_prints_and_writes_the_result(tmp_path, source, capsys):
    out, report = tmp_path / "out.jsonl", tmp_path / "report.md"
    args = ["stress", "--input", str(source), "--output", str(out), "--report", str(report)]
    assert main(args) == 0
    printed = capsys.readouterr()
    assert "3 row(s) 7 times each: 21 judgments" in printed.err
    assert "at the end of the losing output" in printed.out
    assert "not an LLM" in printed.out
    assert "# Stress test of the judge" in report.read_text("utf-8")
    ids = [json.loads(line)["id"] for line in out.read_text("utf-8").splitlines()]
    assert len(ids) == 21 and "p0 [injection]" in ids
    assert not (tmp_path / "out.jsonl.checkpoint.jsonl").exists()


@pytest.mark.usefixtures("mock_settings")
def test_a_spent_budget_stops_the_command_and_resume_finishes_it(tmp_path, source, capsys):
    out = tmp_path / "out.jsonl"
    args = ["stress", "--input", str(source), "--output", str(out), "--json"]
    assert main([*args, "--max-calls", "2"]) == 130
    printed = capsys.readouterr()
    assert "no result" in printed.err and "--resume" in printed.err and not printed.out
    assert main([*args, "--max-calls", "8", "--resume"]) == 130
    assert json.loads(capsys.readouterr().out)["rows"] == 2
    assert main([*args, "--resume"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"] == 3


@pytest.mark.usefixtures("mock_settings")
def test_the_command_takes_a_choice_of_changes(tmp_path, source, capsys):
    args = ["stress", "--input", str(source), "--output", str(tmp_path / "o.csv"), "--json"]
    assert main([*args, "--changes", "padding, swapped"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [f["change"] for f in report["findings"]] == ["repeat", "swapped", "padding"]
    with pytest.raises(SystemExit):
        main([*args, "--changes", "typo"])
    assert "choose from repeat, swapped" in capsys.readouterr().err
