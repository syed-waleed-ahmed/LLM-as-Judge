"""Multi-candidate ranking."""

from __future__ import annotations

from collections import Counter

import pytest

from llm_judge.config import Settings
from llm_judge.exceptions import LLMJudgeError, ProviderError, ValidationError
from llm_judge.judge import Judge
from llm_judge.ranking import _assign_ranks

from .conftest import (
    QUALITY,
    FnProvider,
    SlotAwareProvider,
    by_quality,
    make_entry,
    make_payload,
    make_pointwise_payload,
    single_output,
)


def _judge(settings, fn=by_quality) -> Judge:
    return Judge(provider=SlotAwareProvider(fn), settings=settings)


def test_round_robin_orders_candidates_by_quality(hermetic_settings):
    result = _judge(hermetic_settings).rank("t", {"x": "weak", "y": "best", "z": "good"})
    assert result.strategy == "round_robin"
    assert [r.candidate for r in result.leaderboard] == ["y", "z", "x"]
    assert [r.rank for r in result.leaderboard] == [1, 2, 3]
    assert [r.score for r in result.leaderboard] == [1.0, 0.5, 0.0]
    best = result.leaderboard[0]
    assert (best.wins, best.losses, best.ties) == (2, 0, 0)
    assert len(result.matches) == 3


def test_round_robin_balances_presentation_order(hermetic_settings):
    result = _judge(hermetic_settings).rank("t", {"x": "weak", "y": "best", "z": "good"})
    shown_first = Counter(m.presented_first for m in result.matches)
    assert shown_first == {"x": 1, "y": 1, "z": 1}


def test_match_scores_are_mapped_back_to_candidate_order(hermetic_settings):
    result = _judge(hermetic_settings).rank("t", {"x": "weak", "y": "best"})
    (match,) = result.matches
    assert match.presented_first == "y"  # pair (0, 1) is presented swapped
    assert (match.candidate_a, match.candidate_b) == ("x", "y")
    assert match.winner == "y"
    assert match.overall_score_a == pytest.approx(round(2 / 9, 4))  # x scored 3 on 1-10
    assert match.overall_score_b == pytest.approx(round(8 / 9, 4))


def test_equal_candidates_share_a_rank(hermetic_settings):
    result = _judge(hermetic_settings).rank("t", {"a": "good", "b": "fine", "c": "weak"})
    ranks = {r.candidate: r.rank for r in result.leaderboard}
    assert ranks == {"a": 1, "b": 1, "c": 3}


def test_equal_mean_scores_share_a_rank_whatever_their_rounding(hermetic_settings):
    """Each beats one and loses to one. x and y both average 5/9 over their matches."""
    given = {
        frozenset(("x", "y")): {"x": 8, "y": 6},
        frozenset(("y", "z")): {"y": 6, "z": 4},
        frozenset(("z", "x")): {"z": 6, "x": 4},
    }

    def reply(slot_a: str, slot_b: str) -> dict:
        scores = given[frozenset((slot_a, slot_b))]
        return make_payload(make_entry("Helpfulness", scores[slot_a], scores[slot_b]))

    result = _judge(hermetic_settings, reply).rank("t", {"X": "x", "Y": "y", "Z": "z"})
    assert {r.candidate: r.score for r in result.leaderboard} == {"X": 0.5, "Y": 0.5, "Z": 0.5}
    # 0.7778 and 0.3333 average 0.55555, twice 0.5556 is 0.5556: one number, rounded twice.
    assert {r.candidate: r.rank for r in result.leaderboard} == {"X": 1, "Y": 1, "Z": 3}


@pytest.mark.parametrize(
    ("means", "ranks"),
    [
        ({"a": 0.5556, "b": 0.5555}, {"a": 1, "b": 2}),  # a difference that the scores show
        ({"a": 0.55555, "b": 0.5556}, {"a": 1, "b": 1}),
        # No chain: c is as far from a as a difference that counts.
        ({"a": 0.5556, "b": 0.55554, "c": 0.55548}, {"a": 1, "b": 1, "c": 3}),
        ({"a": None, "b": 0.0}, {"a": 1, "b": 1}),
    ],
)
def test_a_rank_is_shared_only_within_the_rounding_of_the_scores(means, ranks):
    assert _assign_ranks([(cid, 0.5, mean) for cid, mean in means.items()]) == ranks
    # The win rate decides first, however close the mean scores are.
    rows = [("a", 0.5, 0.1), ("b", 0.75, 0.1)]
    assert _assign_ranks(rows) == {"b": 1, "a": 2}


def test_list_candidates_get_numeric_ids(hermetic_settings):
    result = _judge(hermetic_settings).rank("t", ["weak", "best", "good"])
    assert result.leaderboard[0].candidate == "2"


def test_failed_comparisons_are_isolated(hermetic_settings):
    result = _judge(hermetic_settings).rank("t", {"a": "best", "b": "weak", "c": "broken"})
    assert [r.candidate for r in result.leaderboard] == ["a", "b"]
    codes = Counter(w.code for w in result.warnings)
    assert codes == {"comparison_failed": 2, "candidate_unranked": 1}
    assert sum(1 for m in result.matches if m.error) == 2


def test_all_comparisons_failing_raises(hermetic_settings):
    with pytest.raises(LLMJudgeError, match="All 1 comparisons failed"):
        _judge(hermetic_settings).rank("t", {"a": "broken", "b": "broken"})


def test_round_robin_with_bias_mitigation_doubles_the_calls(hermetic_settings):
    settings = hermetic_settings.model_copy(update={"mitigate_position_bias": True})
    provider = SlotAwareProvider(by_quality)
    result = Judge(provider=provider, settings=settings).rank(
        "t", {"x": "weak", "y": "best", "z": "good"}
    )
    assert provider.calls == 6
    assert result.metadata["position_bias_mitigated"] is True
    assert [r.candidate for r in result.leaderboard] == ["y", "z", "x"]


def test_pointwise_strategy_grades_each_candidate_once(hermetic_settings):
    provider = FnProvider(
        lambda messages: make_pointwise_payload(("Helpfulness", QUALITY[single_output(messages)]))
    )
    result = Judge(provider=provider, settings=hermetic_settings).rank(
        "t", {"x": "weak", "y": "best", "z": "good"}, strategy="pointwise"
    )
    assert provider.calls == 3
    assert result.matches == []
    assert set(result.grades) == {"x", "y", "z"}
    assert [r.candidate for r in result.leaderboard] == ["y", "z", "x"]
    assert result.leaderboard[0].score == pytest.approx(round(8 / 9, 4))


def test_pointwise_strategy_isolates_failures(hermetic_settings):
    def fn(messages):
        text = single_output(messages)
        if text == "broken":
            raise ProviderError("down", retryable=False)
        return make_pointwise_payload(("Helpfulness", QUALITY[text]))

    result = Judge(provider=FnProvider(fn), settings=hermetic_settings).rank(
        "t", {"x": "weak", "y": "broken"}, strategy="pointwise"
    )
    assert [r.candidate for r in result.leaderboard] == ["x"]
    assert [w.code for w in result.warnings] == ["candidate_unranked"]

    with pytest.raises(LLMJudgeError, match="All 2 gradings failed"):
        Judge(provider=FnProvider(fn), settings=hermetic_settings).rank(
            "t", {"x": "broken", "y": "broken"}, strategy="pointwise"
        )


def test_candidate_models_are_recorded_and_validated(hermetic_settings):
    judge = _judge(hermetic_settings)
    result = judge.rank("t", {"x": "weak", "y": "best"}, candidate_models={"y": "gpt-4o"})
    assert result.metadata["candidates"] == {"x": {"model": None}, "y": {"model": "gpt-4o"}}
    assert result.leaderboard[0].model == "gpt-4o"
    with pytest.raises(ValidationError, match="unknown candidates"):
        judge.rank("t", {"x": "weak", "y": "best"}, candidate_models={"z": "m"})


@pytest.mark.parametrize(
    "candidates, models, named",
    [
        ({" x ": "weak", "y": "best"}, {" x ": "gpt-4o"}, "x"),
        ({1: "weak", 2: "best"}, {1: "gpt-4o"}, "1"),
        (["weak", "best"], {1: "gpt-4o"}, "1"),
    ],
    ids=["blanks around the id", "a number as the id", "the number of a list item"],
)
def test_a_model_is_given_under_the_id_as_the_candidates_spell_it(
    candidates, models, named, hermetic_settings
):
    """The ids were trimmed and turned into text, the keys of the models were not."""
    judge = Judge(provider=SlotAwareProvider(by_quality), settings=hermetic_settings)
    result = judge.rank("t", candidates, candidate_models=models)
    assert result.metadata["candidates"][named] == {"model": "gpt-4o"}


@pytest.mark.parametrize("strategy", ["round_robin", "pointwise"])
def test_a_candidate_that_was_cut_is_named_with_the_ranking(strategy, hermetic_settings):
    """The warning was only on the matches, so a leaderboard never said what the judge saw."""
    settings = hermetic_settings.model_copy(update={"max_input_chars": 1000})
    reply = make_payload(make_entry("Helpfulness", 8, 3))
    if strategy == "pointwise":
        reply = make_pointwise_payload(("Helpfulness", 8))
    judge = Judge(provider=FnProvider(lambda _messages: reply), settings=settings)
    result = judge.rank("t", {"long": "best " * 500, "short": "weak"}, strategy=strategy)
    [warning] = [w for w in result.warnings if w.code == "input_truncated"]
    assert "candidate 'long'" in warning.message and "2500 to 1000" in warning.message


@pytest.mark.parametrize("strategy", ["round_robin", "pointwise"])
def test_a_reference_criterion_is_flagged_once_for_a_ranking(strategy, hermetic_settings):
    reply = make_payload(make_entry("Correctness", 8, 3))
    if strategy == "pointwise":
        reply = make_pointwise_payload(("Correctness", 8))
    judge = Judge(provider=FnProvider(lambda _messages: reply), settings=hermetic_settings)
    candidates = {"x": "one", "y": "two", "z": "three"}
    result = judge.rank("t", candidates, "Correctness", strategy=strategy)
    assert [w.code for w in result.warnings].count("criterion_needs_reference") == 1


def test_a_model_given_twice_for_one_candidate_is_refused(hermetic_settings):
    judge = Judge(provider=SlotAwareProvider(by_quality), settings=hermetic_settings)
    with pytest.raises(ValidationError, match="twice"):
        judge.rank("t", {"x": "weak", "y": "best"}, candidate_models={"x": "a", " x ": "b"})


@pytest.mark.parametrize(
    "candidates,message",
    [
        ({"only": "best"}, "between 2 and"),
        ({str(i): "good" for i in range(9)}, "between 2 and 8"),
        ({"a": "best", "b": "   "}, "non-empty"),
        ({"a": "best", " ": "weak"}, "non-empty"),
        ("not a list", "list of texts"),
    ],
)
def test_invalid_candidates_are_rejected(hermetic_settings, candidates, message):
    with pytest.raises(ValidationError, match=message):
        _judge(hermetic_settings).rank("t", candidates)


def test_unknown_strategy_is_rejected(hermetic_settings):
    with pytest.raises(ValidationError, match="Unknown ranking strategy"):
        _judge(hermetic_settings).rank("t", ["weak", "best"], strategy="elo")  # type: ignore[arg-type]


def test_a_candidate_cannot_be_called_tie():
    judge = Judge(provider=FnProvider(lambda _m: "{}"), settings=Settings(_env_file=None))
    with pytest.raises(ValidationError, match="'tie'"):
        judge.rank("t", {"tie": "one", "other": "two"})
