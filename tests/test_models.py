from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError as PydanticValidationError

from llm_judge.models import Criterion, CriterionScore, JudgeResult, Winner, swap_labels


def test_winner_swapped():
    assert Winner.A.swapped() is Winner.B
    assert Winner.B.swapped() is Winner.A
    assert Winner.TIE.swapped() is Winner.TIE


def test_criterion_rejects_invalid_scale():
    with pytest.raises(PydanticValidationError):
        Criterion(name="X", description="d", scale_min=5, scale_max=5)
    with pytest.raises(PydanticValidationError):
        Criterion(name="X", description="d", scale_min=8, scale_max=3)


def test_criterion_is_frozen():
    c = Criterion(name="X", description="d")
    with pytest.raises(PydanticValidationError):
        c.name = "Y"  # type: ignore[misc]


def test_criterion_score_swapped():
    score = CriterionScore(
        criterion="C",
        output_a_score=9,
        output_b_score=3,
        output_a_explanation="a",
        output_b_explanation="b",
        winner=Winner.A,
    )
    swapped = score.swapped()
    assert swapped.output_a_score == 3
    assert swapped.output_b_score == 9
    assert swapped.output_a_explanation == "b"
    assert swapped.winner is Winner.B


def test_judge_result_score_for_averages_criteria():
    result = JudgeResult(
        criteria=[
            CriterionScore(criterion="C1", output_a_score=8, output_b_score=2, winner=Winner.A),
            CriterionScore(criterion="C2", output_a_score=6, output_b_score=4, winner=Winner.A),
        ],
        overall_winner=Winner.A,
    )
    assert result.score_for("A") == 7.0
    assert result.score_for("B") == 3.0
    with pytest.raises(ValueError):
        result.score_for("C")


def test_judge_result_requires_at_least_one_criterion():
    with pytest.raises(PydanticValidationError):
        JudgeResult(criteria=[], overall_winner=Winner.TIE)


def test_label_swapping_handles_paired_labels():
    assert swap_labels("Output A and B are close.") == "Output B and A are close."
    assert swap_labels("Outputs A vs B differ") == "Outputs B vs A differ"
    assert swap_labels(swap_labels("Candidates A, B")) == "Candidates A, B"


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
