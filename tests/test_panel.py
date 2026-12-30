"""A panel: several judges whose scores are averaged, reported next to its members."""

from __future__ import annotations

import json

import pytest

import llm_judge.judge as judge_module
from llm_judge import Criterion, Judge, Settings
from llm_judge.calibration import measure_score_agreement, score_agreement_markdown
from llm_judge.datasets import DatasetRunner, PairwiseRecord, PointwiseRecord
from llm_judge.diagnostics import related_models
from llm_judge.exceptions import ConfigurationError, ProviderError
from llm_judge.human_agreement import human_agreement_markdown, measure_human_agreement
from llm_judge.providers import (
    CallBudget,
    FallbackProvider,
    PanelProvider,
    ProviderHealth,
    QuotaExceededError,
    QuotaProvider,
    build_provider,
    configuration_status,
)
from llm_judge.providers.registry import panel_labels
from llm_judge.stress import stress_test

from .conftest import (
    FakeProvider,
    FnProvider,
    SlotAwareProvider,
    make_entry,
    make_payload,
    make_pointwise_payload,
    pairwise_records,
    slots,
)


def _named(provider, model: str, name: str = "lab"):
    provider.name, provider.model = name, model
    return provider


def _pair_judge(model: str, a: float, b: float):
    """Scores what it is shown first with ``a`` and the other with ``b``."""
    payload = make_payload(make_entry("Helpfulness", a, b, f"{model} on A", f"{model} on B"))
    return _named(FakeProvider(payload), model)


def _grader(model: str, score: float, **extra):
    payload = make_pointwise_payload(("Helpfulness", score), feedback=f"{model} says", **extra)
    return _named(FakeProvider(payload), model)


def _panel(*members, **settings) -> Judge:
    return Judge(provider=PanelProvider(members), settings=Settings(_env_file=None, **settings))


def _codes(result) -> list[str]:
    return [warning.code for warning in result.warnings]


# --- judging together -----------------------------------------------------------------------


def test_the_scores_are_averaged_and_every_verdict_is_kept():
    judge = _panel(_pair_judge("one", 9, 3), _pair_judge("two", 8, 6))
    result = judge.evaluate("Explain DNS", "a", "b", "Helpfulness")
    score = result.criteria[0]
    assert (score.output_a_score, score.output_b_score) == (8.5, 4.5)
    assert score.output_a_explanation == "[lab:one] one on A\n[lab:two] two on A"
    assert result.overall_winner.value == "A"
    assert result.overall_score_a == pytest.approx(7.5 / 9, abs=1e-4)
    panel = result.metadata["panel"]
    assert [(m["provider"], m["model"], m["overall_winner"]) for m in panel] == [
        ("lab", "one", "A"),
        ("lab", "two", "A"),
    ]
    assert panel[1]["overall_score_b"] == pytest.approx(5 / 9, abs=1e-4)
    assert panel[0]["usage"]["calls"] == 1 and result.metadata["usage"]["calls"] == 2
    assert result.metadata["judge"] == {"provider": "panel", "model": "lab:one + lab:two"}
    assert _codes(result) == []


def test_scales_and_weights_are_those_of_the_criteria():
    criteria = [
        Criterion(name="Style", description="d", scale_min=0, scale_max=4),
        Criterion(name="Truth", description="d", weight=3),
    ]
    members = [
        _named(
            FakeProvider(make_payload(make_entry("Style", s, 0), make_entry("Truth", t, 1))), model
        )
        for model, s, t in (("one", 4, 10), ("two", 2, 1))
    ]
    result = _panel(*members).evaluate("Explain DNS", "a", "b", criteria)
    # Style is 3 of 0-4, and Truth 5.5 of 1-10 with three times the weight.
    assert result.overall_score_a == pytest.approx((0.75 + 3 * 0.5) / 4)


def test_a_split_is_reported_but_leaves_the_scores_alone():
    judge = _panel(_pair_judge("one", 9, 3), _pair_judge("two", 4, 6))
    result = judge.evaluate("Explain DNS", "a", "b", "Helpfulness")
    assert result.overall_winner.value == "A"
    split = [w for w in result.warnings if w.code == "panel_split"]
    assert [w.message for w in split] == [
        "The members of the panel disagree: A by lab:one, B by lab:two."
    ]


@pytest.mark.parametrize(("low", "split"), [(7, False), (6, True)])
def test_grades_split_when_they_are_a_quarter_of_the_scale_apart(low, split):
    result = _panel(_grader("one", 9), _grader("two", low)).evaluate_pointwise("Explain DNS", "x")
    assert result.criteria[0].score == (9 + low) / 2
    assert ("panel_split" in _codes(result)) is split
    assert result.feedback == "[lab:one] one says\n[lab:two] two says"
    assert [m["overall_score"] for m in result.metadata["panel"]] == [
        pytest.approx(8 / 9, abs=1e-4),
        pytest.approx((low - 1) / 9, abs=1e-4),
    ]


def test_what_a_reference_misses_is_listed_once():
    members = [
        _named(
            FakeProvider(
                make_pointwise_payload(
                    ("Correctness", 5), ("Completeness", 5), missing=missing, unsupported=["x"]
                )
            ),
            model,
        )
        for model, missing in (("one", ["ports", "caching"]), ("two", ["caching"]))
    ]
    result = _panel(*members).evaluate_reference("Explain DNS", "out", "ref")
    assert result.mode == "reference"
    assert result.missing_information == ["ports", "caching"]
    assert result.unsupported_claims == ["x"]


def test_each_member_judges_both_orders():
    first = _pair_judge("first", 9, 5)  # always for what it sees first
    fair = _named(
        SlotAwareProvider(
            lambda a, b: make_payload(
                make_entry("Helpfulness", 9 if a == "good" else 3, 9 if b == "good" else 3)
            )
        ),
        "fair",
    )
    judge = _panel(first, fair, mitigate_position_bias=True)
    result = judge.evaluate("Explain DNS", "good", "bad", "Helpfulness")
    assert (first.calls, fair.calls) == (2, 2)
    assert result.overall_winner.value == "A"
    runs = result.metadata["runs"]
    assert runs["original"]["overall_winner"] == "A"
    # (3/9 lead for B from the first member, 6/9 for A from the other) in the swapped order.
    assert runs["swapped"]["overall_score_a"] - runs["swapped"]["overall_score_b"] == pytest.approx(
        ((5 - 9) + (9 - 3)) / 2 / 9, abs=1e-3
    )
    assert result.metadata["panel"][0]["runs"]["swapped"]["overall_winner"] == "B"
    changed = [w.message for w in result.warnings if w.code == "position_inconsistent"]
    assert changed and all(message.startswith("lab:first: ") for message in changed)


def test_a_member_that_fails_fails_the_evaluation_and_is_named():
    def fail(messages):
        raise ProviderError("server on fire", retryable=False)

    judge = _panel(_pair_judge("one", 9, 3), _named(FnProvider(fail), "two"))
    with pytest.raises(ProviderError, match="lab:two: server on fire"):
        judge.evaluate("Explain DNS", "a", "b", "Helpfulness")


def test_a_member_is_named_once_when_it_raises_the_same_error_again():
    """A provider that keeps its error object got the name in front of it on every call."""
    down = ProviderError("down for maintenance", retryable=False)

    def always(_messages):
        raise down

    judge = _panel(_grader("calm", 7), _named(FnProvider(always), "flaky"), max_retries=0)
    for _ in range(3):
        with pytest.raises(ProviderError) as failed:
            judge.evaluate_pointwise("t", "o")
        assert str(failed.value) == "lab:flaky: down for maintenance"


def test_a_repair_is_asked_of_the_member_that_needs_it():
    broken = _named(FnProvider(lambda m: {"nope": 1} if len(m) == 2 else good), "broken")
    good = make_payload(make_entry("Helpfulness", 8, 4))
    fine = _pair_judge("fine", 8, 4)
    result = _panel(broken, fine).evaluate("Explain DNS", "a", "b", "Helpfulness")
    assert (broken.calls, fine.calls) == (2, 1)
    assert [m["usage"]["calls"] for m in result.metadata["panel"]] == [2, 1]


def test_a_pause_holds_up_only_the_member_that_was_asked_to_wait(monkeypatch):
    clock = [0.0]
    waits: list[float] = []
    monkeypatch.setattr(judge_module, "_now", lambda: clock[0])
    monkeypatch.setattr(judge_module, "_sleep", waits.append)
    turns = iter([ProviderError("slow down", retryable=True, retry_after=20.0)])

    def limited(messages):
        if error := next(turns, None):
            raise error
        return make_payload(make_entry("Helpfulness", 8, 4))

    judge = _panel(_named(FnProvider(limited), "limited"), _pair_judge("free", 8, 4))
    judge.evaluate("Explain DNS", "a", "b", "Helpfulness")
    limited_member, free = judge.panel()
    assert limited_member.pause_remaining() == judge.pause_remaining() == 20.0
    assert free._cooldown.remaining() == 0
    assert judge.with_settings(tie_margin=0.1).pause_remaining() == 20.0


def test_every_member_that_favours_its_own_family_is_checked():
    judge = _panel(_pair_judge("qwen3", 9, 3), _pair_judge("gpt-oss", 9, 3))
    result = judge.evaluate(
        "Explain DNS", "a", "b", "Helpfulness", candidate_a_model="gpt-4o", candidate_b_model="qwq"
    )
    risks = [w.candidate for w in result.warnings if w.code == "self_preference_risk"]
    assert risks == ["A", "B"]


def test_only_the_first_member_judges_rag_answers():
    reply = {
        "claims": [{"claim": "c", "supported": True, "context_ids": [1]}],
        "contexts": [{"context_id": 1, "relevant": True, "reason": "r"}],
        "answer_relevance": {"score": 5, "explanation": "ok"},
    }
    first, second = _named(FakeProvider(reply), "first"), _pair_judge("second", 1, 1)
    result = _panel(first, second).evaluate_rag("Q?", ["passage"], "answer")
    assert result.metadata["judge"] == {"provider": "lab", "model": "first"}
    assert second.calls == 0


# --- quotas, runs and identity -------------------------------------------------------------


def test_every_member_is_charged_to_the_budget():
    budget = CallBudget(3, name="test budget")
    one, two = _pair_judge("one", 9, 3), _pair_judge("two", 8, 4)
    judge = Judge(
        provider=QuotaProvider(PanelProvider([one, two]), [budget]),
        settings=Settings(_env_file=None),
    )
    judge.evaluate("Explain DNS", "a", "b", "Helpfulness")
    assert budget.used == 2
    with pytest.raises(QuotaExceededError):
        judge.evaluate("Explain DNS", "a", "b", "Helpfulness")
    assert one.calls + two.calls == 3


def test_a_spent_budget_stops_a_run_even_if_another_member_failed(tmp_path):
    def fail(messages):
        raise ProviderError("down", retryable=False)

    spent = QuotaProvider(_pair_judge("one", 9, 3), [CallBudget(0, name="no budget")])
    judge = _panel(_named(FnProvider(fail), "two"), spent)
    report = DatasetRunner(judge, ["Helpfulness"], max_workers=1).run(pairwise_records(3))
    assert report.interrupted and not report.outcomes
    assert "no budget" in str(report.stop_reason)


def test_another_panel_is_another_judge(tmp_path):
    one, two, three = (_pair_judge(name, 9, 3) for name in ("one", "two", "three"))
    rows = pairwise_records(1)
    names = {
        DatasetRunner(_panel(*members), ["Helpfulness"]).fingerprint(rows)
        for members in ((one, two), (one, three), (one, two, three))
    }
    assert len(names) == 3


def test_a_panel_can_be_stress_tested():
    report = stress_test(
        _panel(_pair_judge("one", 9, 3), _pair_judge("two", 8, 4)),
        pairwise_records(2),
        changes=["swapped"],
    ).report
    assert report is not None
    assert report.judge == "panel/lab:one + lab:two"


def test_a_panel_has_no_reply_of_its_own_and_is_healthy_when_all_members_are():
    one, two = _pair_judge("one", 9, 3), _pair_judge("two", 8, 4)
    one.health = lambda: ProviderHealth(True, "lab", "one", "fine")
    panel = PanelProvider([one, two])
    assert panel.health().ok
    assert "lab:two: no health check" in panel.health().detail
    two.health = lambda: ProviderHealth(False, "lab", "two", "not pulled")
    assert not panel.health().ok
    assert "lab:two: unavailable (not pulled)" in panel.health().detail
    with pytest.raises(ProviderError, match="no single reply"):
        panel.complete_json([])


# --- the setting ---------------------------------------------------------------------------


def _settings(**values) -> Settings:
    return Settings(_env_file=None, provider="panel", groq_api_key="k", **values)


def test_the_setting_names_providers_and_their_models():
    settings = _settings(
        panel="groq:openai/gpt-oss-120b, ollama:qwen3:8b, ollama",
        fallback_providers="ollama",
        ollama_model="llama3.2",
    )
    provider = build_provider(settings)
    assert isinstance(provider, PanelProvider)  # and not a fallback around it
    assert not isinstance(provider, FallbackProvider)
    labels = ["groq:openai/gpt-oss-120b", "ollama:qwen3:8b", "ollama:llama3.2"]
    assert provider.model == " + ".join(labels)
    assert panel_labels(settings) == labels
    assert configuration_status("panel", settings) == (True, " + ".join(labels))
    assert panel_labels(settings.model_copy(update={"provider": "groq"})) == []


@pytest.mark.parametrize(
    ("panel", "problem"),
    [
        ("", "at least two"),
        ("groq", "at least two"),
        ("groq,groq", "same judge twice"),
        ("groq,mock", "mock judge can't"),
        ("groq,panel", "can't contain a panel"),
        ("groq,typo", "Unknown provider"),
    ],
)
def test_a_panel_that_makes_no_sense_is_refused(panel, problem):
    with pytest.raises(ConfigurationError, match=problem):
        build_provider(_settings(panel=panel))


def test_the_status_names_what_is_missing_and_related_models():
    keyless = Settings(_env_file=None, panel="groq,ollama")
    assert configuration_status("panel", keyless)[0] is False
    assert "GROQ_API_KEY" in configuration_status("panel", keyless)[1]
    assert "JUDGE_PANEL" in configuration_status("panel", Settings(_env_file=None))[1]
    related = _settings(panel="groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b,ollama:qwen3")
    ready, detail = configuration_status("panel", related)
    assert ready and "same mistakes: openai/gpt-oss-120b, openai/gpt-oss-20b" in detail


def test_related_models_need_a_shared_family():
    assert related_models(["gpt-oss-120b", "qwen3", "llama3.2"]) == []
    assert related_models(["deepseek-r1-distill-llama-70b", "qwen3", "llama3.2"]) == [
        "deepseek-r1-distill-llama-70b",
        "llama3.2",
    ]


# --- a panel next to its members -----------------------------------------------------------


def _by_text(model: str, rule):
    return _named(
        SlotAwareProvider(lambda a, b: make_payload(make_entry("Helpfulness", rule(a), rule(b)))),
        model,
    )


def test_the_agreement_report_compares_the_panel_with_its_best_member():
    rows = [
        PairwiseRecord(
            id=str(i),
            task_description="Explain DNS",
            output_a=f"good {i}",
            output_b=f"bad {i}",
            human_winner="A",
        )
        for i in range(10)
    ]
    right = _by_text("right", lambda text: 8 if "good" in text else 4)
    wrong = _by_text("wrong", lambda text: 2 if "good" in text else 9)
    judge = _panel(wrong, right)
    report = measure_human_agreement(DatasetRunner(judge, ["Helpfulness"]).run(rows).outcomes)
    assert report.agreement.value == 0  # the wrong one is louder: 5 against 6.5
    best, worst = report.members
    assert (best.judge, best.result.value, best.panel_gain.value) == ("lab/right", 1, -1)
    assert (worst.judge, worst.result.value, worst.panel_gain.value) == ("lab/wrong", 0, 0)
    assert any("flatters" in note for note in report.notes)
    text = human_agreement_markdown(report)
    assert "The panel's best member alone | 100.0%" in text and "Gain from the panel | -100" in text
    assert "## Members of the panel" in text
    alone = Judge(provider=right, settings=Settings(_env_file=None))
    single = measure_human_agreement(DatasetRunner(alone, ["Helpfulness"]).run(rows).outcomes)
    assert single.members == []
    assert "Members of the panel" not in human_agreement_markdown(single)


def test_the_score_report_compares_the_panel_with_its_closest_member():
    rows = [
        PointwiseRecord(id=str(i), task_description="T", output=f"o{i}", human_score="1")
        for i in range(6)
    ]
    judge = _panel(_grader("gpt-harsh", 1), _grader("gpt-kind", 10))
    report = measure_score_agreement(DatasetRunner(judge, ["Helpfulness"]).run(rows).outcomes)
    assert report.mean_error.value == pytest.approx(0.5)
    best, worst = report.members
    assert (best.judge, best.result.value, best.panel_gain.value) == ("lab/gpt-kind", 0, -0.5)
    assert (worst.result.value, worst.panel_gain.value) == (1, 0.5)
    assert any("related models" in note for note in report.notes)
    text = score_agreement_markdown(report)
    assert "Closer thanks to the panel | -0.500" in text and "## Members of the panel" in text


def test_members_are_left_out_when_the_rows_had_different_judges():
    rows = pairwise_records(2)
    rows = [r.model_copy(update={"human_winner": "A"}) for r in rows]
    one, two, three = (_pair_judge(name, 9, 3) for name in ("one", "two", "three"))
    outcomes = [
        *DatasetRunner(_panel(one, two), ["Helpfulness"]).run(rows[:1]).outcomes,
        *DatasetRunner(_panel(one, three), ["Helpfulness"]).run(rows[1:]).outcomes,
    ]
    assert measure_human_agreement(outcomes).members == []


def test_a_result_of_a_panel_survives_being_stored(tmp_path):
    checkpoint = tmp_path / "run.jsonl"
    judge = _panel(_pair_judge("one", 9, 3), _pair_judge("two", 4, 6))
    rows = pairwise_records(2)
    first = DatasetRunner(judge, ["Helpfulness"], checkpoint=checkpoint).run(rows)
    again = DatasetRunner(judge, ["Helpfulness"], checkpoint=checkpoint, resume=True).run(rows)
    assert again.resumed == 2
    assert json.dumps([o.result.metadata for o in again.outcomes]) == json.dumps(
        [o.result.metadata for o in first.outcomes]
    )
    assert slots(judge.panel()[0].provider.messages[0])[1] == "b"
