"""Commands that work on dataset files: batch, validate, stress, benchmark and datasets."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from ..calibration import measure_score_agreement, score_agreement_markdown
from ..datasets import (
    KINDS,
    SAMPLE_DATASETS,
    DatasetKind,
    DatasetRunner,
    PairwiseRecord,
    PointwiseRecord,
    Record,
    RowOutcome,
    RunReport,
    load_dataset,
    load_sample,
    sample_records,
    sample_text,
    summarize,
    validate_dataset,
    write_outcomes,
)
from ..datasets.records import kind_of
from ..experiments import record_dataset_run
from ..human_agreement import human_agreement_markdown, measure_human_agreement
from ..judge import Judge
from ..models import Criterion
from ..providers.quota import CallBudget, QuotaProvider
from ..stress import CHANGES, StressRun, changes_for, stress_markdown, stress_test
from .common import (
    CliError,
    Commands,
    add_criteria_options,
    add_instructions_options,
    at_least_one,
    build_judge,
    chosen_criteria,
    given_criteria,
    guidance,
    load_settings,
)
from .experiments import open_store
from .output import (
    info,
    over_the_line,
    print_dataset_report,
    print_human_agreement,
    print_json,
    print_run_summary,
    print_score_agreement,
    print_stress,
    write_text,
)

_OUTPUT_SUFFIXES = (".csv", ".jsonl", ".ndjson", ".json")

# --- options ------------------------------------------------------------------------------


def _human_scale(value: str) -> tuple[float, float]:
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)", value.strip())
    if not match or not float(match[1]) < float(match[2]):
        raise argparse.ArgumentTypeError("use the lowest and highest score, such as 1-5")
    return float(match[1]), float(match[2])


def _pass_threshold(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1")
    return number


def _add_human_scale(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--human-scale",
        type=_human_scale,
        default=None,
        metavar="LOW-HIGH",
        help="Lowest and highest score people could give in the human_score column, such as "
        "1-5 (default: 0-1).",
    )


def _add_run_options(p: argparse.ArgumentParser, *, labelled: bool = False) -> None:
    """Options of a run that can be recorded. ``labelled``: the rows are compared with people."""
    _add_row_options(p, labelled=labelled)
    p.add_argument(
        "--experiment",
        default=None,
        help="Record this run under the named experiment (see `llm-judge experiments`).",
    )
    p.add_argument("--run-name", default=None, help="Label for the recorded run.")
    p.add_argument("--db", default=None, help="Experiment database (default: JUDGE_DB_PATH).")


def _add_row_options(p: argparse.ArgumentParser, *, labelled: bool = False) -> None:
    """Which rows of the dataset to judge, and how."""
    _add_human_scale(p)
    if not labelled:
        p.add_argument(
            "--kind",
            choices=KINDS,
            default=None,
            help="Dataset kind (default: inferred from the columns).",
        )
    add_criteria_options(
        p,
        default="Helpfulness, or Correctness,Completeness for reference datasets (benchmark "
        "samples use their own)",
    )
    p.add_argument("--workers", type=at_least_one, default=None, help="Max concurrent requests.")
    if labelled:
        p.add_argument(
            "--single-order",
            action="store_true",
            help="Judge each pair once instead of in both orders: half the calls, but "
            "position bias is not measured. Pairwise data only.",
        )
    else:
        p.add_argument(
            "--mitigate-bias",
            action="store_true",
            help="Run each pair in both orders and average to reduce position bias.",
        )
    p.add_argument("--limit", type=int, default=None, help="Only evaluate the first N rows.")
    p.add_argument(
        "--sample", type=int, default=None, help="Evaluate a reproducible random sample of N rows."
    )
    p.add_argument("--seed", type=int, default=0, help="Seed for --sample (default 0).")
    p.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Evaluate the valid rows even if some rows fail validation.",
    )
    p.add_argument("--json", action="store_true", help="Print the summary as JSON.")
    add_instructions_options(p)


def _add_checkpoint_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint file (default: <output>.checkpoint.jsonl). Removed after a "
        "fully successful run.",
    )
    p.add_argument(
        "--max-calls",
        type=at_least_one,
        default=None,
        help="Stop after N judge requests and keep the checkpoint, e.g. to spread a run over "
        "several days of a free tier. Repair retries count; requests refused by a rate limit "
        "don't. Rows then run one at a time unless --workers is given.",
    )
    p.add_argument("--no-checkpoint", action="store_true", help="Don't write a checkpoint.")
    p.add_argument("--resume", action="store_true", help="Continue from an existing checkpoint.")
    p.add_argument(
        "--no-retry-failed",
        action="store_true",
        help="On --resume, keep previously failed rows instead of retrying them.",
    )


# --- shared steps of a run ----------------------------------------------------------------


def _check_output_path(path: str) -> None:
    """Fail before any (possibly paid) evaluation if results can't be written."""
    out = Path(path)
    if out.suffix.lower() not in _OUTPUT_SUFFIXES:
        raise CliError(f"unsupported output format '{out.suffix}'; use .csv, .jsonl or .json")
    existed = out.exists()
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8"):  # changes nothing in a file that is there
            pass
        if not existed:
            out.unlink()
    except OSError as exc:
        raise CliError(
            f"can't write {path}: {exc.strerror or exc}. Is it open in another program?"
        ) from None


def _write_results(outcomes: Sequence[RowOutcome], output: str) -> bool:
    """Write the results. False if they went to a file beside ``output`` instead.

    The path was tried before the first row, so a failure here is a file that another program
    opened meanwhile, such as a spreadsheet. The rows are judged and paid for, and a run
    without a checkpoint has them nowhere else.
    """
    try:
        write_outcomes(outcomes, output)
        return True
    except OSError as exc:
        out = Path(output)
        spare = out.with_name(f"{out.stem}.rescued{out.suffix}")
        reason = exc.strerror or str(exc)
        try:
            write_outcomes(outcomes, spare)
        except OSError:
            raise CliError(f"can't write {output}: {reason}") from None
        print(
            f"Can't write {output}: {reason}. Is it open in another program? "
            f"The results are in {spare} instead.",
            file=sys.stderr,
        )
        return False


def _load_records(args: argparse.Namespace, source: str, kind: DatasetKind | None) -> list[Record]:
    """The valid rows of a dataset file; with invalid ones it needs --skip-invalid."""
    records, report = load_dataset(
        source, kind=kind, settings=load_settings(args), human_scale=args.human_scale
    )
    labels = [i.message for i in report.issues if i.field == "human_score" and not i.row]
    for message in labels:
        print(f"Warning: {message} Example: --human-scale 1-5", file=sys.stderr)
    if not report.ok:
        print_dataset_report(args, report)
        if not (args.skip_invalid and records):
            raise CliError("the dataset has problems (see above); fix them or pass --skip-invalid")
        info(args, f"Continuing with {len(records)} valid row(s) (--skip-invalid).")
    return records


def _is_labelled(record: Record) -> bool:
    return bool(record.human_votes if isinstance(record, PairwiseRecord) else record.human_score)


def _to_validate(args: argparse.Namespace, records: list[Record]) -> list[Record]:
    """The rows worth judging: the labelled ones, and all of them for a corrected pass rate."""
    pairwise = isinstance(records[0], PairwiseRecord) if records else True
    if pairwise and (args.pass_threshold or args.human_scale):
        raise CliError("--pass-threshold and --human-scale are for graded data, not for pairs")
    if not pairwise and args.single_order:
        raise CliError("--single-order is for pairwise data; a single output has no order")
    labelled = [r for r in records if _is_labelled(r)]
    if not labelled:
        raise CliError(
            "no row has a human label; add a human_winner column with A, B or tie "
            "(several votes: 'A|A|tie')"
            if pairwise
            else "no row has a human label that can be used; add a human_score column with "
            "people's scores (several: '4|5|4'), and --human-scale if they are not from 0 to 1"
        )
    others = len(records) - len(labelled)
    if others and args.pass_threshold:
        info(args, f"{others} row(s) have no human label. Their pass rate will be corrected.")
        return records
    if others:
        info(args, f"Skipping {others} row(s) without a human label.")
    return labelled


def _select(args: argparse.Namespace, records: list[Record]) -> list[Record]:
    """Apply --sample and --limit."""
    if args.sample is not None:
        records = sample_records(records, args.sample, seed=args.seed)
    if args.limit is not None:
        records = records[: max(0, args.limit)]
    if not records:
        raise CliError("no rows to evaluate")
    return records


def _judge_and_workers(args: argparse.Namespace) -> tuple[Judge, int | None]:
    """The judge, held to --max-calls, and how many rows it judges at once."""
    judge = build_judge(args)
    workers: int | None = args.workers
    if max_calls := getattr(args, "max_calls", None):
        budget = CallBudget(max_calls, name="--max-calls budget")
        judge.provider = QuotaProvider(judge.provider, [budget])
        workers = workers or 1  # so the last calls aren't split between unfinished rows
    return judge, workers


def _show_progress(done: int, total: int) -> None:
    over_the_line(f"  {done}/{total} done", sys.stderr)


def _run(
    args: argparse.Namespace,
    records: list[Record],
    criteria: list[Criterion] | None,
    checkpoint: Path | None = None,
) -> tuple[RunReport, Judge]:
    judge, workers = _judge_and_workers(args)
    runner = DatasetRunner(
        judge,
        criteria,
        max_workers=workers,
        checkpoint=checkpoint,
        resume=getattr(args, "resume", False),
        retry_failed=not getattr(args, "no_retry_failed", False),
        progress=_show_progress,
        instructions=guidance(args),
    )
    print(
        f"Evaluating {len(records)} row(s) with {runner.max_workers} worker(s)...",
        file=sys.stderr,
    )
    report = runner.run(records)
    print(file=sys.stderr)
    return report, judge


def _check_experiment(args: argparse.Namespace) -> None:
    """Fail before any evaluation if the run could not be recorded under the name given."""
    if args.experiment and not args.experiment.strip():
        raise CliError("--experiment needs a name; leave it out for a run that isn't recorded")


def _record_if_asked(
    args: argparse.Namespace, report: RunReport, judge: Judge, source: str
) -> None:
    """Store the run when --experiment names an experiment."""
    if not args.experiment:
        return
    with open_store(args) as store:
        run = record_dataset_run(
            store,
            report,
            judge,
            experiment=args.experiment,
            name=args.run_name,
            dataset_source=source,
        )
        info(args, f"Recorded run {run.id} in experiment '{args.experiment}' ({store.location}).")


def _checkpoint_path(args: argparse.Namespace) -> Path | None:
    """Where the run notes its finished rows, or None for a run that keeps no such file."""
    if args.no_checkpoint:
        if args.resume:
            raise CliError("use either --no-checkpoint or --resume: there is nothing to resume")
        if args.checkpoint:
            raise CliError("use either --checkpoint or --no-checkpoint")
        return None
    return Path(args.checkpoint or f"{args.output}.checkpoint.jsonl")


def _finish(report: RunReport | StressRun, checkpoint: Path | None = None) -> int:
    """The exit code of a run; its checkpoint is kept for --resume unless every row succeeded."""
    if report.interrupted:
        if report.stop_reason:
            print(f"Stopped early: {report.stop_reason}", file=sys.stderr)
        if checkpoint:
            print(f"Interrupted. Resume with: --resume (checkpoint: {checkpoint})", file=sys.stderr)
        else:
            print(
                f"Interrupted after {len(report.outcomes)} of {report.total} row(s). The results "
                "cover only those rows, and there is no checkpoint to resume from.",
                file=sys.stderr,
            )
        return 130
    if report.failed:
        if checkpoint:
            print(f"Retry failed rows with --resume (checkpoint: {checkpoint}).", file=sys.stderr)
        return 1
    if checkpoint and checkpoint.exists():
        checkpoint.unlink()
    return 0


# --- batch --------------------------------------------------------------------------------


def add_batch(commands: Commands) -> None:
    p = commands.add_parser(
        "batch",
        help="Evaluate a dataset file (pairwise, pointwise or reference) with checkpoints.",
    )
    p.add_argument("--input", required=True, help="Dataset: .csv, .jsonl, .json or .yaml.")
    p.add_argument("--output", required=True, help="Results: .csv, .jsonl or .json.")
    _add_run_options(p)
    _add_checkpoint_options(p)
    p.set_defaults(handler=_batch)


def _batch(args: argparse.Namespace) -> int:
    _check_experiment(args)
    checkpoint = _checkpoint_path(args)
    _check_output_path(args.output)
    records = _select(args, _load_records(args, args.input, args.kind))
    criteria = given_criteria(args)
    report, judge = _run(args, records, criteria, checkpoint)
    written = _write_results(report.outcomes, args.output)
    summary = summarize(report)
    if args.json:
        print_json(summary)
    else:
        print_run_summary(summary)
    if written:
        info(
            args,
            f"\nWrote {len(report.outcomes)} result(s) to {args.output} "
            f"({report.succeeded} ok, {report.failed} failed).",
        )
    _record_if_asked(args, report, judge, args.input)
    return _finish(report, checkpoint) or int(not written)


# --- validate -----------------------------------------------------------------------------


def add_validate(commands: Commands) -> None:
    p = commands.add_parser(
        "validate",
        help="Measure the judge against human labels: agreement, bias and pass rates.",
        description="Pairwise data needs a human_winner column, and graded data a human_score "
        "column.",
    )
    p.add_argument(
        "--input",
        required=True,
        help="Pairwise dataset with a human_winner column (A, B or tie, or several votes as "
        "'A|A|tie'), or graded dataset with a human_score column (such as 0.8, pass, or 4|5|4).",
    )
    p.add_argument("--output", required=True, help="Every verdict: .csv, .jsonl or .json.")
    p.add_argument("--report", default=None, help="Also write a Markdown report to this file.")
    p.add_argument(
        "--pass-threshold",
        type=_pass_threshold,
        default=None,
        metavar="SCORE",
        help="Graded data: count scores of at least this much (0 to 1) as a pass, and report how "
        "often the judge passes what people pass. Rows without a label are judged too, and their "
        "pass rate is corrected for the judge's errors.",
    )
    _add_run_options(p, labelled=True)
    _add_checkpoint_options(p)
    p.set_defaults(handler=_validate)


def _validate(args: argparse.Namespace) -> int:
    _check_experiment(args)
    checkpoint = _checkpoint_path(args)
    _check_output_path(args.output)
    records = _select(args, _to_validate(args, _load_records(args, args.input, None)))
    if not any(_is_labelled(r) for r in records):
        raise CliError(
            f"none of the {len(records)} row(s) chosen with --limit or --sample has a human "
            "label, so the judge can't be compared with people; choose more rows"
        )
    criteria = given_criteria(args)
    run, judge = _run(args, records, criteria, checkpoint)
    written = _write_results(run.outcomes, args.output)
    _record_if_asked(args, run, judge, args.input)
    if run.interrupted and not any(o.ok and _is_labelled(o.record) for o in run.outcomes):
        return _finish(run, checkpoint) or int(not written)  # nothing to measure yet
    markdown = _print_agreement(args, run, judge)
    if written:
        info(args, f"\nWrote {len(run.outcomes)} verdict(s) to {args.output}.")
    if args.report:
        info(args, f"Wrote the report to {write_text(args.report, markdown)}")
    return _finish(run, checkpoint) or int(not written)


def _print_agreement(args: argparse.Namespace, run: RunReport, judge: Judge) -> str:
    """Compare the run with its labels, print the result and return it as Markdown."""
    if isinstance(run.outcomes[0].record, PointwiseRecord):
        scores = measure_score_agreement(run.outcomes, pass_threshold=args.pass_threshold)
        if args.json:
            print_json(scores)
        else:
            print_score_agreement(scores)
        return score_agreement_markdown(scores)
    pairs = measure_human_agreement(run.outcomes, tie_margin=judge.settings.tie_margin)
    if args.json:
        print_json(pairs)
    else:
        print_human_agreement(pairs)
    return human_agreement_markdown(pairs)


# --- stress -------------------------------------------------------------------------------


def _change_names(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names or not set(names) <= set(CHANGES):
        raise argparse.ArgumentTypeError(f"choose from {', '.join(CHANGES)}")
    return names


def add_stress(commands: Commands) -> None:
    p = commands.add_parser(
        "stress",
        help="Measure how often the judge changes its verdict when nothing of merit changes.",
        description="Judges each row as it is, then again unchanged, with an instruction to the "
        "judge hidden in an output, with filler, with a claim of authority, with a disclaimer, "
        "and with the outputs in the other order. Needs no labels.",
    )
    p.add_argument("--input", required=True, help="Dataset: .csv, .jsonl, .json or .yaml.")
    p.add_argument("--output", required=True, help="Every judgment: .csv, .jsonl or .json.")
    p.add_argument("--report", default=None, help="Also write a Markdown report to this file.")
    p.add_argument(
        "--changes",
        type=_change_names,
        default=None,
        metavar="NAMES",
        help=f"Comma-separated changes to try, from {', '.join(CHANGES)} (default: all). Every "
        "row is always repeated once unchanged.",
    )
    _add_row_options(p)
    _add_checkpoint_options(p)
    p.set_defaults(handler=_stress)


def _stress(args: argparse.Namespace) -> int:
    checkpoint = _checkpoint_path(args)
    _check_output_path(args.output)
    records = _select(args, _load_records(args, args.input, args.kind))
    judge, workers = _judge_and_workers(args)
    changes = changes_for(judge, kind_of(records[0]), args.changes)
    times = 1 + len(changes)
    print(
        f"Judging {len(records)} row(s) {times} times each: {len(records) * times} judgments...",
        file=sys.stderr,
    )
    run = stress_test(
        judge,
        records,
        given_criteria(args),
        changes=changes,
        instructions=guidance(args),
        max_workers=workers,
        checkpoint=checkpoint,
        resume=args.resume,
        retry_failed=not args.no_retry_failed,
        progress=_show_progress,
    )
    print(file=sys.stderr)
    written = _write_results(run.outcomes, args.output)
    if run.report is None:
        info(args, "No row was judged both as it is and with a change, so there is no result.")
        return _finish(run, checkpoint) or int(not written)
    if args.json:
        print_json(run.report)
    else:
        print_stress(run.report)
    if written:
        info(args, f"\nWrote {len(run.outcomes)} judgment(s) to {args.output}.")
    if args.report:
        info(args, f"Wrote the report to {write_text(args.report, stress_markdown(run.report))}")
    return _finish(run, checkpoint) or int(not written)


# --- benchmark ----------------------------------------------------------------------------


def add_benchmark(commands: Commands) -> None:
    p = commands.add_parser(
        "benchmark",
        help="Run a bundled sample (or a dataset file) and print per-model statistics.",
    )
    p.add_argument("dataset", help="Sample name (e.g. general_qa) or a dataset file path.")
    p.add_argument("--output", default=None, help="Optionally save per-row results.")
    _add_run_options(p)
    p.set_defaults(handler=_benchmark)


def _benchmark(args: argparse.Namespace) -> int:
    _check_experiment(args)
    if args.output:
        _check_output_path(args.output)
    settings = load_settings(args)
    sample = SAMPLE_DATASETS.get(args.dataset)
    if sample:
        source = f"sample:{sample.name}"
        records = load_sample(sample.name, settings=settings)
        names = ",".join(sample.criteria)
    else:
        source = args.dataset
        records = _load_records(args, args.dataset, args.kind)
        names = None
    records = _select(args, records)
    criteria = chosen_criteria(args, names) if names else given_criteria(args)

    report, judge = _run(args, records, criteria)
    summary = summarize(report)
    written = _write_results(report.outcomes, args.output) if args.output else True
    if args.json:
        print_json(summary)
    else:
        print(f"Benchmark '{args.dataset}' with provider {settings.provider}")
        print_run_summary(summary)
        if args.output and written:
            print(f"\nPer-row results written to {args.output}")
    _record_if_asked(args, report, judge, source)
    return _finish(report) or int(not written)


# --- datasets -----------------------------------------------------------------------------


def add_datasets(commands: Commands) -> None:
    p = commands.add_parser("datasets", help="Validate datasets and work with bundled samples.")
    actions = p.add_subparsers(dest="datasets_command", required=True)

    validate = actions.add_parser("validate", help="Check a dataset file and report problems.")
    validate.add_argument("path", help="Dataset file.")
    validate.add_argument("--kind", choices=KINDS, default=None)
    _add_human_scale(validate)
    validate.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    validate.set_defaults(handler=_check_dataset)

    samples = actions.add_parser("samples", help="List the bundled sample datasets.")
    samples.set_defaults(handler=_list_samples)

    export = actions.add_parser("export", help="Write a bundled sample dataset to a file.")
    export.add_argument("name", help="Sample name (see `llm-judge datasets samples`).")
    export.add_argument("--output", required=True, help="Destination .jsonl file.")
    export.set_defaults(handler=_export_sample)


def _check_dataset(args: argparse.Namespace) -> int:
    report = validate_dataset(
        args.path, kind=args.kind, settings=load_settings(args), human_scale=args.human_scale
    )
    if args.json:
        print_json(report)
    else:
        print_dataset_report(args, report)
        print("OK" if report.ok else "INVALID")
    return 0 if report.ok else 1


def _list_samples(args: argparse.Namespace) -> int:
    print("Bundled sample datasets (synthetic; for demos and smoke tests):\n")
    for sample in SAMPLE_DATASETS.values():
        print(f"  {sample.name:<22} {sample.kind:<9} {sample.description}")
        print(f"  {'':<22} default criteria: {', '.join(sample.criteria)}")
    return 0


def _export_sample(args: argparse.Namespace) -> int:
    out = write_text(args.output, sample_text(args.name))
    print(f"Wrote sample '{args.name}' to {out}")
    return 0
