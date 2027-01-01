"""The MT-Bench study script: votes become a labelled dataset, verdicts become a public table."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest

from llm_judge import Judge, Settings
from llm_judge.datasets import PairwiseRecord, load_rows
from llm_judge.datasets import runner as dataset_runner
from llm_judge.providers import CallBudget, QuotaProvider, RequestProvider
from llm_judge.providers.base import JudgeReply, JudgeRequest

from .conftest import make_entry, make_payload

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("mtbench_study", ROOT / "scripts/mtbench_study.py")
assert _spec and _spec.loader
study = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(study)


def _vote(winner: str, *, a="llama", b="gpt", question=81, turn=1, answers=None) -> dict:
    answers = answers or {"llama": "llama says", "gpt": "gpt says"}

    def conversation(model: str) -> list[dict]:
        return [
            {"role": "user", "content": f"question {question}"},
            {"role": "assistant", "content": answers[model]},
            {"role": "user", "content": "follow-up"},
        ]

    return {
        "question_id": question,
        "model_a": a,
        "model_b": b,
        "winner": winner,
        "turn": turn,
        "conversation_a": conversation(a),
        "conversation_b": conversation(b),
    }


def test_votes_are_merged_per_pair_whichever_way_round_they_were_shown():
    votes = [_vote("model_a"), _vote("model_a", a="gpt", b="llama"), _vote("tie")]
    (row,) = study.build_rows(votes, seed=0)
    assert row == {
        "id": "q81-gpt-llama",
        "task_description": "question 81",
        "output_a": "gpt says",
        "output_b": "llama says",
        "model_a": "gpt",
        "model_b": "llama",
        "human_winner": "B|A|tie",
    }
    assert load_rows([row])[1].ok


def test_only_first_turns_with_two_real_answers_are_kept():
    empty = _vote("model_a", question=83, answers={"llama": " ", "gpt": "gpt says"})
    rows = study.build_rows([_vote("model_a"), _vote("model_a", question=82, turn=2), empty], 0)
    assert [r["id"] for r in rows] == ["q81-gpt-llama"]


def test_a_longer_run_extends_a_shorter_one():
    votes = [_vote("model_a", question=q) for q in range(81, 101)]
    ids = [r["id"] for r in study.build_rows(votes, seed=1)]
    assert ids == [r["id"] for r in study.build_rows(votes[::-1], seed=1)]
    assert ids != sorted(ids)


def _result(row_id: str, votes: str, winner: str, orders=("A", "B")) -> dict:
    def scores(label: str) -> dict:
        a, b = {"A": (0.9, 0.2), "B": (0.2, 0.9), "tie": (0.5, 0.5)}[label]
        return {"overall_winner": label, "overall_score_a": a, "overall_score_b": b}

    entry = {
        "criterion": "Helpfulness",
        "output_a_score": 5,
        "output_b_score": 5,
        "output_a_explanation": "secret text",
        "output_b_explanation": "",
        "winner": winner,
    }
    runs = {"original": scores(orders[0]), "swapped": scores(orders[1])}
    metadata = {"judge": {"provider": "groq", "model": "m"}, "runs": runs}
    result = {**scores(winner), "criteria": [entry], "metadata": metadata}
    return {"id": row_id, "ok": True, "human_winner": votes, "result": result}


def test_published_verdicts_carry_the_numbers_but_none_of_the_texts(tmp_path):
    results = tmp_path / "r.jsonl"
    results.write_text(
        json.dumps(_result("q81-gpt-llama", "A|tie", "A"))
        + "\n"
        + json.dumps({"id": "q82-gpt-llama", "ok": False, "result": None})
        + "\n",
        encoding="utf-8",
    )
    gpt4 = {"q81-gpt-llama": "B"}
    out = tmp_path / "v.csv"
    study.write_verdicts(study.read_results(results), gpt4, out)
    text = out.read_text(encoding="utf-8")
    assert "secret" not in text
    (row,) = csv.DictReader(text.splitlines())
    assert row["id"] == "q81-gpt-llama"
    assert (row["judge"], row["original_order"], row["swapped_order"]) == ("A", "A", "B")
    assert (row["human_votes"], row["gpt4"]) == ("A|tie", "B")


def test_published_verdicts_cannot_carry_a_spreadsheet_formula(tmp_path):
    out = tmp_path / "v.csv"
    study.write_verdicts([_result("=1+1", "A", "A")], {"=1+1": "A"}, out)
    (row,) = csv.DictReader(out.read_text(encoding="utf-8").splitlines())
    assert row["id"] == "'=1+1"


def test_results_may_hold_unicode_line_separators(tmp_path):
    row = {**_result("q81-gpt-llama", "A", "A"), "comment": "first\u2028second"}
    results = tmp_path / "r.jsonl"
    results.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert study.read_results(results) == [row]


def test_results_without_a_judged_row_are_refused(tmp_path):
    results = tmp_path / "r.jsonl"
    results.write_text(json.dumps({"id": "q81-gpt-llama", "ok": False}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no judged row"):
        study.read_results(results)


def test_gpt4_is_scored_on_exactly_the_rows_the_judge_was():
    judged = [_result("q81-gpt-llama", "A|A", "B"), _result("q82-gpt-llama", "B", "B")]
    gpt4 = {"q81-gpt-llama": "A", "q82-gpt-llama": "B", "q99-gpt-llama": "A"}
    report = study.score_labels(judged, gpt4, "gpt-4")
    assert (report.items, report.votes, report.agreement.value) == (2, 3, 1.0)


def test_gpt4_verdicts_are_oriented_like_the_dataset():
    pairs = [_vote("model_a"), _vote("tie (inconsistent)", question=82), _vote("model_b", turn=2)]
    assert study.gpt4_verdicts(pairs) == {"q81-gpt-llama": "B", "q82-gpt-llama": "tie"}


def test_a_changed_download_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "_fetch", lambda url: b"something else")
    with pytest.raises(SystemExit, match="sha256"):
        study.download(tmp_path)
    assert list(tmp_path.iterdir()) == []


def _published(name: str) -> list[dict[str, str]]:
    with (ROOT / "benchmarks/mtbench" / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_the_published_figures_follow_from_the_published_verdicts():
    """The benchmarks page must not drift from benchmarks/mtbench/*.csv, or the other way round."""
    rows, groq = (_published(name) for name in ("gpt-oss-120b.csv", "gpt-oss-120b-groq.csv"))
    judged = [
        _result(
            row["id"],
            row["human_votes"],
            row["judge"],
            orders=(row["original_order"], row["swapped_order"]),
        )
        for row in rows
    ]
    judge = study.score_labels(judged, {r["id"]: r["judge"] for r in rows}, "judge")
    gpt4 = study.score_labels(judged, {r["id"]: r["gpt4"] for r in rows}, "gpt-4")
    flips, groq_flips = (
        sum(r["original_order"] != r["swapped_order"] for r in table) for table in (rows, groq)
    )

    def cell(estimate) -> str:
        return f"{estimate.value:.1%} ({estimate.ci_low:.1%} to {estimate.ci_high:.1%})"

    text = (ROOT / "docs/project/benchmarks.md").read_text(encoding="utf-8")
    for name, report in (("`openai/gpt-oss-120b`", judge), ("GPT-4, published verdicts", gpt4)):
        line = f"| {name} | {cell(report.agreement)} | {cell(report.agreement_without_ties)} |"
        assert line in text, line
    ceiling = judge.human_ceiling
    assert f"| Two people | {cell(ceiling.human)} |" in text
    assert f"{judge.items} pairs, {judge.votes} human votes" in text
    assert f"changed the verdict on {flips} of {len(rows)} pairs" in text

    prose = " ".join(text.split())
    traded = sum({r["original_order"], r["swapped_order"]} == {"A", "B"} for r in rows)
    assert f"On {traded} of them A and B traded places" in prose
    assert f"The judge called {sum(r['judge'] == 'tie' for r in rows)} ties" in prose
    alone = [
        vote == r[order]
        for r in rows
        for vote in r["human_votes"].split("|")
        for order in ("original_order", "swapped_order")
    ]
    gain = judge.agreement.value - sum(alone) / len(alone)
    assert f"added {gain * 100:.1f} points of agreement" in prose

    # The pairs that Groq judged too.
    here = {r["id"]: r for r in rows}
    shared = [here[r["id"]] for r in groq]
    same = sum(a["judge"] == b["judge"] for a, b in zip(shared, groq, strict=True))
    assert f"same verdict on {same} of {len(groq)} pairs" in prose
    shared_flips = sum(r["original_order"] != r["swapped_order"] for r in shared)
    assert f"changed {groq_flips} verdict on Groq and {shared_flips} on Cloudflare" in prose
    for table in (shared, groq):
        hits = [vote == r["judge"] for r in table for vote in r["human_votes"].split("|")]
        agreed = f"{sum(hits) / len(hits):.1%} of their {len(hits)} votes"
        assert f"Each host agrees with {agreed}" in prose


# --- explanation or score first ---------------------------------------------------------------


def _labelled(n: int) -> list[PairwiseRecord]:
    return [
        PairwiseRecord(
            id=f"q{i}", task_description="T", output_a=f"a{i}", output_b="b", human_winner="A"
        )
        for i in range(n)
    ]


class _Orderly(RequestProvider):
    """Prefers A when it is asked to explain first, and else calls every second pair a tie."""

    name, model = "lab", "orderly"

    def __init__(self) -> None:
        self.requests: list[JudgeRequest] = []

    def complete_request(self, request: JudgeRequest) -> JudgeReply:
        self.requests.append(request)
        prompt, user = (m["content"] for m in request.messages)
        explains = prompt.index('"output_a_explanation"') < prompt.index('"output_a_score"')
        even = int(re.search(r"\na(\d+)\n", user)[1]) % 2 == 0
        entry = make_entry("Helpfulness", 8, 4 if explains or even else 8)
        return JudgeReply(json.dumps(make_payload(entry)), self.name, self.model)


def test_the_two_replies_differ_in_nothing_but_their_order(tmp_path):
    provider = _Orderly()
    judge = Judge(provider=provider, settings=Settings(_env_file=None))
    study.compare_orders(judge, _labelled(1), tmp_path)
    usual, explained = provider.requests
    token = re.compile(r"\b[0-9A-F]{12}\b")  # the boundary differs in every request
    texts = [token.sub("", request.messages[0]["content"]) for request in (usual, explained)]
    assert texts[0] != texts[1]
    assert sorted(texts[0].splitlines()) == sorted(texts[1].splitlines())
    fields = [
        list(request.schema["properties"]["criteria"]["items"]["properties"])
        for request in (usual, explained)
    ]
    assert fields[0][1:3] == ["output_a_score", "output_b_score"]
    assert fields[1] == [
        "criterion",
        "output_a_explanation",
        "output_b_explanation",
        "output_a_score",
        "output_b_score",
        "winner",
    ]


def test_the_orders_are_compared_on_the_same_pairs(tmp_path):
    judge = Judge(provider=_Orderly(), settings=Settings(_env_file=None))
    both, stopped = study.compare_orders(judge, _labelled(40), tmp_path)
    assert stopped is None and len(both) == 40
    report = study.order_report(both)
    assert "| Scores first (the default) | 50.0%" in report
    assert "| Explanations first | 100.0%" in report
    assert "changed 20 of 40 verdicts and the agreement by +50.0 points" in report
    assert "excludes zero" in report
    same = study.order_report([(first, first) for first, _ in both])
    assert "+0.0 points" in same and "shows no difference" in same


def test_a_comparison_that_ran_out_of_calls_goes_on(tmp_path):
    provider = _Orderly()
    settings = Settings(_env_file=None)
    limited = Judge(
        provider=QuotaProvider(provider, [CallBudget(25, name="budget")]), settings=settings
    )
    both, stopped = study.compare_orders(limited, _labelled(20), tmp_path)
    assert stopped and len(both) == 10  # the first ten both ways, and five more one way
    both, stopped = study.compare_orders(
        Judge(provider=provider, settings=settings), _labelled(20), tmp_path
    )
    assert stopped is None and len(both) == 20
    assert len(provider.requests) == 40  # none was judged twice


def _ctrl_c_while_waiting(patch: pytest.MonkeyPatch, wait_number: int) -> None:
    """Ctrl+C reaches the main thread, which is waiting for a row at that moment."""
    real, waits = dataset_runner.wait, []

    def wait(*args, **kwargs):
        waits.append(args)
        if len(waits) == wait_number:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    patch.setattr(dataset_runner, "wait", wait)


def test_an_interrupted_comparison_stops_both_ways(tmp_path, monkeypatch):
    """The way that was interrupted stopped, the other one went on through every pair, and
    the command ended as if nothing had happened."""
    settings = Settings(_env_file=None)
    provider = _Orderly()
    with monkeypatch.context() as patch:
        _ctrl_c_while_waiting(patch, 3)
        both, stopped = study.compare_orders(
            Judge(provider=provider, settings=settings), _labelled(40), tmp_path
        )
    assert stopped and both == []
    before = len(provider.requests)
    assert 0 < before < 10  # some of the first ten pairs one way, not the forty of the other
    again = _Orderly()
    both, stopped = study.compare_orders(
        Judge(provider=again, settings=settings), _labelled(40), tmp_path
    )
    assert stopped is None and len(both) == 40
    assert len(again.requests) == 80 - before  # the pairs judged before are not judged again
