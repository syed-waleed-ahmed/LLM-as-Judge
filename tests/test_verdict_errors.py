"""Judgments that earlier versions got wrong without saying so."""

from __future__ import annotations

import json
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from llm_judge.config import Settings
from llm_judge.datasets import DatasetRunner, PointwiseRecord
from llm_judge.datasets.io import DatasetError, iter_rows
from llm_judge.exceptions import ResponseParsingError, ValidationError
from llm_judge.experiments import confidence_interval
from llm_judge.judge import Judge
from llm_judge.metrics import exact_match, tokenize
from llm_judge.models import swap_labels
from llm_judge.parsing import extract_json_object, parse_judge_result
from llm_judge.providers.base import retry_after_seconds
from llm_judge.reliability import measure_consistency

from .conftest import FnProvider, make_entry, make_payload, make_pointwise_payload

# --- verdicts on few rows -------------------------------------------------------------------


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


# --- replies with a draft -----------------------------------------------------------------------


def _reply(score_a: int, score_b: int) -> str:
    return json.dumps(make_payload(make_entry("Helpfulness", score_a, score_b)))


@pytest.mark.parametrize(
    "wrap",
    [
        "<think>First idea: {draft} but B is right.</think>\n{final}",
        "<think>one</think> <THINKING>{draft}</THINKING> ```json\n{final}\n```",
        # Some chat templates leave out the opening tag.
        "First idea: {draft} but no.</think>\n{final}",
        "My draft was {draft}. After checking again: {final}",
        "{draft}\n\nCorrection:\n{final}\nI used {{braces}} above.",
    ],
)
def test_the_final_answer_counts_and_not_the_draft(wrap):
    raw = wrap.replace("{draft}", _reply(9, 1)).replace("{final}", _reply(2, 8))
    result = parse_judge_result(raw)
    assert (result.criteria[0].output_a_score, result.criteria[0].output_b_score) == (2, 8)


def test_a_reply_that_never_left_its_reasoning_is_no_answer():
    with pytest.raises(ResponseParsingError):
        parse_judge_result(f"<think>Perhaps {_reply(9, 1)} or")


def test_a_later_object_without_scores_does_not_replace_the_answer():
    raw = f'Result: {_reply(2, 8)} Usage: {{"tokens": 12}}'
    assert parse_judge_result(raw).criteria[0].output_b_score == 8


def test_an_explanation_may_mention_the_tag():
    payload = json.loads(_reply(2, 8))
    payload["overall_comment"] = "Output A leaks its </think> tag."
    assert extract_json_object(json.dumps(payload))["overall_comment"].endswith("</think> tag.")


# --- labels in explanations ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seen", "meant"),
    [
        ("Output B is clearly better than A.", "Output A is clearly better than B."),
        (
            "Output A cites a source, whereas B does not.",
            "Output B cites a source, whereas A does not.",
        ),
        ("Output B is shorter. A is more complete.", "Output A is shorter. B is more complete."),
        ("Response A wins: B's example fails.", "Response B wins: A's example fails."),
        ("I prefer B over A, and Output B is safer.", "I prefer A over B, and Output A is safer."),
        ("A is more accurate than B.", "B is more accurate than A."),
        # The article, an enumeration and other things called A or B stay as they are.
        (
            "Output B is right. A good answer cites it.",
            "Output A is right. A good answer cites it.",
        ),
        ("Output A names vitamin B and hepatitis A.", "Output B names vitamin B and hepatitis A."),
        ("Output A suggests an A/B test and plan B.", "Output B suggests an A/B test and plan B."),
        ("A. Output B is short.", "A. Output A is short."),
        ("A series of steps is missing in Output A.", "A series of steps is missing in Output B."),
        ("Vitamin A is fine.", "Vitamin A is fine."),
        ("A list is missing.", "A list is missing."),
        ("Neither A nor B cites it (A comes close).", "Neither B nor A cites it (B comes close)."),
        ("Output A is weak (A nice try).", "Output B is weak (A nice try)."),
        ("Winner: Output B, A lost.", "Winner: Output A, B lost."),
        ("Output A earns an A+ in the U.S.A.", "Output B earns an A+ in the U.S.A."),
    ],
)
def test_every_mention_of_an_output_is_swapped(seen, meant):
    assert swap_labels(seen) == meant
    assert swap_labels(meant) == seen


PIECES = "A B Output Outputs and or than is has 's , . : ( ) / vitamin the \n - prefer a".split(" ")


@given(st.lists(st.sampled_from(PIECES)).map(" ".join))
def test_swapping_twice_changes_nothing(text):
    assert swap_labels(swap_labels(text)) == text


# --- files --------------------------------------------------------------------------------------


def test_a_checkpoint_survives_unusual_line_separators(tmp_path):
    comment = "one\u2028two\u2029three\x85four"

    path = tmp_path / "run.checkpoint.jsonl"
    records = [PointwiseRecord(id=str(n), task_description="t", output="o") for n in range(3)]
    reply = make_pointwise_payload(("Helpfulness", 7), feedback=comment)
    judge = Judge(provider=FnProvider(lambda _m: reply), settings=Settings(_env_file=None))
    DatasetRunner(judge, checkpoint=path).run(records)

    def unreachable(_messages):
        raise AssertionError("a finished row was judged again")

    judge = Judge(provider=FnProvider(unreachable), settings=Settings(_env_file=None))
    again = DatasetRunner(judge, checkpoint=path, resume=True).run(records)
    assert [row.result.feedback for row in again.outcomes] == [comment] * 3


def test_resuming_with_another_temperature_is_refused(tmp_path):
    path = tmp_path / "run.checkpoint.jsonl"
    records = [PointwiseRecord(id="1", task_description="t", output="o")]
    provider = FnProvider(lambda _m: make_pointwise_payload(("Helpfulness", 7)))
    for temperature in (0.0, 0.7):
        judge = Judge(provider=provider, settings=Settings(_env_file=None, temperature=temperature))
        runner = DatasetRunner(judge, checkpoint=path, resume=True)
        if temperature:
            with pytest.raises(DatasetError, match="temperature"):
                runner.run(records)
        else:
            runner.run(records)


@pytest.mark.parametrize("name", ["rows.jsonl", "rows.json", "rows.csv"])
def test_files_saved_with_a_byte_order_mark_are_read(tmp_path, name):
    row = {"task_description": "t", "output": "o"}
    text = {
        "rows.jsonl": json.dumps(row) + "\n",
        "rows.json": json.dumps([row]),
        "rows.csv": "task_description,output\nt,o\n",
    }[name]
    path = tmp_path / name
    path.write_text(text, encoding="utf-8-sig")
    assert list(iter_rows(path)) == [row]


# --- text metrics -------------------------------------------------------------------------------


def test_different_hindi_words_are_different():
    assert not exact_match("दिन", "दान")
    assert tokenize("यह दिन है") == ["यह", "दिन", "है"]


def test_an_accent_counts_the_same_however_it_is_stored():
    assert exact_match("caf\u00e9", "cafe\u0301")
    assert tokenize("Cafe\u0301 ❤️ ok") == ["caf\u00e9", "ok"]


# --- waiting for a provider ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "seconds"),
    [
        ("Please try again in 1h12m3.5s.", 4323.5),
        ("Please try again in 2h", 7200),
        ("Please try again in 1m2.5s", 62.5),
        ("Please try again in 7m", 420),
        ("Please try again in 500ms", 0.5),
        ("Please try again in 6.48s", 6.48),
        ("Please try again in a while", None),
    ],
)
def test_the_wait_a_provider_asks_for(message, seconds):
    assert retry_after_seconds(message=message) == seconds


# --- ranking ------------------------------------------------------------------------------------


def test_a_candidate_cannot_be_called_tie():
    judge = Judge(provider=FnProvider(lambda _m: "{}"), settings=Settings(_env_file=None))
    with pytest.raises(ValidationError, match="'tie'"):
        judge.rank("t", {"tie": "one", "other": "two"})


# --- repeated judgments -------------------------------------------------------------------------


def test_the_interval_of_a_score_stays_on_the_scale():
    """Three samples say little, but a mean score above 1 or below 0 is impossible."""
    scores = iter([10, 10, 2])
    judge = Judge(
        provider=FnProvider(lambda _m: make_pointwise_payload(("Helpfulness", next(scores)))),
        settings=Settings(_env_file=None, max_retries=0),
    )
    report = measure_consistency(judge, "t", output="o", samples=3, max_workers=1)
    assert report.succeeded == 3
    assert (report.ci_low, report.ci_high) == (0, 1)
