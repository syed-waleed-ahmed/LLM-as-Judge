"""Measure the judge against the MT-Bench human votes (see docs/project/benchmarks.md).

MT-Bench human judgments (Zheng et al., 2023, https://arxiv.org/abs/2306.05685) hold
expert votes on pairs of model answers, and GPT-4's verdict on the same pairs. The
dataset is CC-BY-4.0. This script uses the first turn of each conversation.

  python scripts/mtbench_study.py prepare mtbench/          # downloads, writes labelled.jsonl
  llm-judge validate --input mtbench/labelled.jsonl --output mtbench/results.jsonl
  python scripts/mtbench_study.py publish mtbench/ --verdicts verdicts.csv

The rows are in a fixed random order, so the first N are a random sample and a longer
run extends a shorter one. On a free tier, add ``--max-calls 90`` to ``validate`` and
repeat it with ``--resume`` on later days. ``publish`` also accepts an unfinished run's
results. It writes labels and scores only, never the questions or answers.

``prepare`` and ``publish`` need pyarrow, which the ``ui`` extra installs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from llm_judge.csv_safety import safe_rows
from llm_judge.datasets import PairwiseRecord, RowOutcome
from llm_judge.human_agreement import (
    HumanAgreementReport,
    human_agreement_rows,
    measure_human_agreement,
)
from llm_judge.models import CriterionScore, JudgeResult, Winner

REVISION = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"
BASE = f"https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/{REVISION}/data"
#: Local name -> (remote file, sha256).
FILES = {
    "human.parquet": (
        "human-00000-of-00001-25f4910818759289.parquet",
        "4877bc46a40929f4082c3c79593700fb897b1d6c7f4c473032694a01322f5769",
    ),
    "gpt4.parquet": (
        "gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet",
        "57068327ffb5f8fddb15fedbbfe40b26fe862da2326331e5cf64a42320a00e71",
    ),
}
SEED = 0


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return bytes(response.read())


def download(folder: Path) -> None:
    """Fetch the pinned dataset files, refusing anything but the expected content."""
    for name, (remote, sha256) in FILES.items():
        path = folder / name
        data = path.read_bytes() if path.exists() else _fetch(f"{BASE}/{remote}")
        if hashlib.sha256(data).hexdigest() != sha256:
            raise SystemExit(f"{name}: sha256 mismatch; delete it and try again")
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def _read(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as parquet

    rows: list[dict[str, Any]] = parquet.read_table(path).to_pylist()
    return rows


def _oriented(vote: Mapping[str, Any]) -> tuple[str, str]:
    """The pair's id and the vote, with the alphabetically first model always as A."""
    model_a, model_b = vote["model_a"], vote["model_b"]
    first, second = sorted((model_a, model_b))
    label = "tie"
    if not vote["winner"].startswith("tie"):  # GPT-4 also has "tie (inconsistent)"
        label = "A" if vote[vote["winner"]] == first else "B"
    return f"q{vote['question_id']}-{first}-{second}", label


def build_rows(votes: Iterable[Mapping[str, Any]], seed: int = SEED) -> list[dict[str, str]]:
    """One labelled row per question and model pair, holding every human vote on it."""
    rows: dict[str, dict[str, str]] = {}
    for vote in votes:
        if vote["turn"] != 1:
            continue
        row_id, label = _oriented(vote)
        if row_id in rows:
            rows[row_id]["human_winner"] += f"|{label}"
            continue
        answers = {
            vote["model_a"]: vote["conversation_a"][1]["content"],
            vote["model_b"]: vote["conversation_b"][1]["content"],
        }
        first, second = sorted(answers)
        rows[row_id] = {
            "id": row_id,
            "task_description": vote["conversation_a"][0]["content"],
            "output_a": answers[first],
            "output_b": answers[second],
            "model_a": first,
            "model_b": second,
            "human_winner": label,
        }
    kept = [r for r in rows.values() if r["output_a"].strip() and r["output_b"].strip()]
    kept.sort(key=lambda row: row["id"])
    random.Random(seed).shuffle(kept)
    return kept


def gpt4_verdicts(pairs: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """GPT-4's published first-turn verdict per row id."""
    return dict(_oriented(pair) for pair in pairs if pair["turn"] == 1)


def read_results(path: Path) -> list[dict[str, Any]]:
    """The judged rows of a ``validate`` JSONL results file."""
    # Not splitlines(): it also breaks at U+2028, which JSON doesn't escape.
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    judged = [row for row in rows if row["ok"]]
    if not judged:
        raise SystemExit(f"{path} has no judged row; run llm-judge validate first")
    return judged


def _score(row: Mapping[str, Any], result: JudgeResult) -> RowOutcome:
    # The texts are not needed to compare verdicts, so placeholders stand in for them.
    record = PairwiseRecord(
        id=row["id"],
        task_description="-",
        output_a="-",
        output_b="-",
        human_winner=row["human_winner"],
    )
    return RowOutcome(row["id"], "pairwise", ok=True, record=record, result=result)


def score_labels(
    results: Sequence[Mapping[str, Any]], labels: Mapping[str, str], name: str
) -> HumanAgreementReport:
    """Score fixed verdicts, such as GPT-4's, on exactly the rows in ``results``."""
    outcomes = []
    for row in results:
        winner = Winner(labels[row["id"]])
        a, b = {"A": (1.0, 0.0), "B": (0.0, 1.0), "tie": (0.5, 0.5)}[winner.value]
        entry = CriterionScore(
            criterion="Published verdict", output_a_score=a, output_b_score=b, winner=winner
        )
        result = JudgeResult(
            criteria=[entry],
            overall_winner=winner,
            overall_score_a=a,
            overall_score_b=b,
            metadata={"judge": {"provider": "published", "model": name}},
        )
        outcomes.append(_score(row, result))
    return measure_human_agreement(outcomes)


def write_verdicts(
    results: Sequence[Mapping[str, Any]], gpt4: Mapping[str, str], path: Path
) -> None:
    """The numbers behind the published figures, one row per judged pair."""
    rows = []
    for row in results:
        result = row["result"]
        runs = result["metadata"].get("runs") or {}
        rows.append(
            {
                "id": row["id"],
                "human_votes": row["human_winner"],
                "judge": result["overall_winner"],
                "score_a": result["overall_score_a"],
                "score_b": result["overall_score_b"],
                "original_order": runs.get("original", {}).get("overall_winner", ""),
                "swapped_order": runs.get("swapped", {}).get("overall_winner", ""),
                "gpt4": gpt4[row["id"]],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(safe_rows(rows))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and publish the MT-Bench study.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Download the votes and write labelled.jsonl.")
    publish = commands.add_parser("publish", help="Compare results.jsonl with GPT-4's verdicts.")
    for command in (prepare, publish):
        command.add_argument("folder", type=Path)
    publish.add_argument("--results", type=Path, help="Default: <folder>/results.jsonl.")
    publish.add_argument("--verdicts", type=Path, required=True, help="CSV to write.")
    args = parser.parse_args(argv)

    download(args.folder)
    if args.command == "prepare":
        rows = build_rows(_read(args.folder / "human.parquet"))
        out = args.folder / "labelled.jsonl"
        lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        out.write_text("".join(lines), encoding="utf-8")
        print(f"Wrote {len(rows)} labelled pairs to {out}")
        return 0

    results = read_results(args.results or args.folder / "results.jsonl")
    gpt4 = gpt4_verdicts(_read(args.folder / "gpt4.parquet"))
    write_verdicts(results, gpt4, args.verdicts)
    print(f"Wrote {len(results)} verdicts to {args.verdicts}\n")
    print(f"GPT-4 on the same {len(results)} rows:\n")
    for row in human_agreement_rows(score_labels(results, gpt4, "gpt-4")):
        print("| " + " | ".join(row) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
