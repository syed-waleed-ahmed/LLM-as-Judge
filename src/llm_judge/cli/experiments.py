"""The experiments command: browse, compare, export and delete recorded runs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from ..csv_safety import write_csv
from ..datasets import DatasetSummary
from ..experiments import ExperimentStore, compare_runs, run_report
from ..reliability import judge_agreement
from .common import Commands, load_settings
from .output import (
    print_comparison,
    print_json,
    print_judge_agreement,
    print_run_summary,
    write_text,
)


def open_store(args: argparse.Namespace) -> ExperimentStore:
    """The database given with --db, or else the configured one."""
    return ExperimentStore(args.db or load_settings(args).db_path)


def add_experiments(commands: Commands) -> None:
    p = commands.add_parser(
        "experiments",
        aliases=["experiment"],
        help="Browse recorded runs, compare them and detect regressions.",
    )
    p.add_argument("--db", default=None, help="Experiment database (default: JUDGE_DB_PATH).")
    p.set_defaults(handler=_run_action)
    actions = p.add_subparsers(dest="experiments_command", required=True)

    def add(
        name: str, action: Callable[[ExperimentStore, argparse.Namespace], int], help: str
    ) -> argparse.ArgumentParser:
        parser = actions.add_parser(name, help=help)
        parser.set_defaults(action=action)
        return parser

    add("list", _list_experiments, "List experiments.")

    runs = add("runs", _list_runs, "List recorded runs (newest first).")
    runs.add_argument("--experiment", default=None, help="Only runs of this experiment.")
    runs.add_argument("--limit", type=int, default=20)

    show = add("show", _show_run, "Show one run's metadata and summary.")
    show.add_argument("run_id", help="Run id (a unique prefix is enough).")
    show.add_argument("--json", action="store_true")

    compare = add("compare", _compare, "Compare a candidate run against a baseline run.")
    compare.add_argument("baseline", help="Baseline run id.")
    compare.add_argument("candidate", help="Candidate run id.")
    compare.add_argument(
        "--min-effect",
        type=float,
        default=0.02,
        help="Smallest mean change (normalised) counted as a regression/improvement.",
    )
    compare.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with status 1 when the verdict is a regression (for CI gates).",
    )
    compare.add_argument("--json", action="store_true")

    agreement = add(
        "agreement", _agreement, "How closely two runs over the same rows agree (e.g. two judges)."
    )
    agreement.add_argument("run_a")
    agreement.add_argument("run_b")
    agreement.add_argument("--json", action="store_true")

    report = add(
        "report", _report, "Write a shareable Markdown report of a run (optionally vs a baseline)."
    )
    report.add_argument("run_id", help="Run id (a unique prefix is enough).")
    report.add_argument("--baseline", default=None, help="Compare against this baseline run.")
    report.add_argument(
        "--min-effect",
        type=float,
        default=0.02,
        help="Smallest mean change counted as a regression/improvement (with --baseline).",
    )
    report.add_argument("--output", default=None, help="Write to this .md file instead of stdout.")

    export = add("export", _export_run, "Write a stored run's rows to a file.")
    export.add_argument("run_id")
    export.add_argument("--output", required=True, help=".csv or .jsonl")

    delete = add("delete", _delete_run, "Delete a stored run.")
    delete.add_argument("run_id")


def _run_action(args: argparse.Namespace) -> int:
    action: Callable[[ExperimentStore, argparse.Namespace], int] = args.action
    with open_store(args) as store:
        return action(store, args)


def _list_experiments(store: ExperimentStore, args: argparse.Namespace) -> int:
    experiments = store.list_experiments()
    if not experiments:
        print(f"No experiments in {store.location} yet.")
    for e in experiments:
        print(f"  {e.name:<30} {e.runs:>4} run(s)   created {e.created_at}")
    return 0


def _list_runs(store: ExperimentStore, args: argparse.Namespace) -> int:
    runs = store.list_runs(experiment=args.experiment, limit=args.limit)
    if not runs:
        print("No runs recorded yet.")
    for r in runs:
        label = f"{r.name} " if r.name != r.id else ""
        print(
            f"  {r.id}  {label}[{r.experiment or '-'}] {r.kind:<9} {r.status:<22} "
            f"{r.succeeded}/{r.total} ok  judge {r.judge_provider}/{r.judge_model}"
        )
    return 0


def _show_run(store: ExperimentStore, args: argparse.Namespace) -> int:
    run = store.require_run(args.run_id)
    if args.json:
        print_json(run)
        return 0
    print(f"Run {run.id} ({run.name}) in experiment '{run.experiment or '-'}'")
    print(f"  created {run.created_at}; status {run.status}; {run.duration_seconds}s")
    print(f"  dataset {run.dataset_source} (fingerprint {run.dataset_fingerprint})")
    print(
        f"  judge {run.judge_provider}/{run.judge_model}; prompt v{run.prompt_version}; "
        f"llm-judge {run.config.get('llm_judge_version')}"
    )
    print_run_summary(DatasetSummary.model_validate(run.summary))
    return 0


def _compare(store: ExperimentStore, args: argparse.Namespace) -> int:
    comparison = compare_runs(store, args.baseline, args.candidate, min_effect=args.min_effect)
    if args.json:
        print_json(comparison)
    else:
        print_comparison(comparison)
    return 1 if comparison.verdict == "regression" and args.fail_on_regression else 0


def _agreement(store: ExperimentStore, args: argparse.Namespace) -> int:
    agreement = judge_agreement(store, args.run_a, args.run_b)
    if args.json:
        print_json(agreement)
    else:
        print_judge_agreement(agreement)
    return 0


def _report(store: ExperimentStore, args: argparse.Namespace) -> int:
    text = run_report(store, args.run_id, baseline_id=args.baseline, min_effect=args.min_effect)
    if args.output:
        print(f"Wrote the report to {write_text(args.output, text)}")
    else:
        print(text, end="")
    return 0


def _export_run(store: ExperimentStore, args: argparse.Namespace) -> int:
    rows = store.get_rows(args.run_id)
    out = Path(args.output)
    if out.suffix.lower() == ".csv":
        out.parent.mkdir(parents=True, exist_ok=True)
        write_csv(out, [row.flat for row in rows])
    else:
        lines = [json.dumps({**r.flat, "result": r.result}, ensure_ascii=False) for r in rows]
        write_text(args.output, "".join(line + "\n" for line in lines))
    print(f"Wrote {len(rows)} row(s) to {out}")
    return 0


def _delete_run(store: ExperimentStore, args: argparse.Namespace) -> int:
    run = store.require_run(args.run_id)
    store.delete_run(run.id)
    print(f"Deleted run {run.id}")
    return 0
