"""Terminal output of the commands: readable summaries, status lines and JSON."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO, cast

from pydantic import BaseModel

from ..agents import AgentResult
from ..calibration import ScoreAgreementReport, score_agreement_rows
from ..datasets import DatasetReport, DatasetSummary
from ..experiments import RunComparison
from ..human_agreement import HumanAgreementReport, human_agreement_rows
from ..logging_config import CONTROL_ESCAPES
from ..models import EvaluationWarning, JudgeResult, PointwiseResult, RankingResult, Usage
from ..rag import RagResult
from ..reliability import ConsistencyReport, JudgeAgreement
from ..stress import StressReport, stress_rows


def make_console_safe(stream: TextIO) -> None:
    """Never crash on characters the console can't encode.

    LLM output often contains characters such as U+202F (narrow no-break space)
    that legacy consoles (e.g. cp1252 on Windows) can't represent. Replacing them
    is better than a traceback after a successful, paid-for evaluation.
    """
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(errors="replace")
        except (ValueError, OSError):  # pragma: no cover - exotic streams
            pass


#: What a terminal shows in place of a control character. A line break stays one, and so does
#: a carriage return in front of it; any other carriage return is spelled out as well.
_ON_A_TERMINAL = {
    code: shown for code, shown in CONTROL_ESCAPES.items() if code not in (ord("\n"), ord("\r"))
}
_LONE_RETURN = re.compile(r"\r(?!\n)")


class _SpelledOut:
    """A terminal that shows the control characters of what is printed instead of obeying them.

    A report quotes text from a dataset and from a judge: ids, column names, model names,
    explanations. An escape sequence in one could clear the screen, set the title of the
    window or draw over lines of the report.
    """

    def __init__(self, terminal: TextIO) -> None:
        self.terminal = terminal

    def write(self, text: str) -> int:
        self.terminal.write(_LONE_RETURN.sub(r"\\r", text.translate(_ON_A_TERMINAL)))
        return len(text)

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.terminal, name)


def for_a_terminal(stream: TextIO) -> TextIO:
    """``stream``, or a stand-in that spells control characters out if it is a terminal.

    What goes to a file or to another program stays as it is: that is data.
    """
    try:
        terminal = stream.isatty()
    except (AttributeError, ValueError):  # no such method, or a closed stream
        terminal = False
    return cast(TextIO, _SpelledOut(stream)) if terminal else stream


def over_the_line(text: str, stream: TextIO) -> None:
    """Draw ``text`` over the current line of ``stream``: a progress line."""
    start = stream.terminal if isinstance(stream, _SpelledOut) else stream
    start.write("\r")
    stream.write(text)
    stream.flush()


def json_text(payload: object) -> str:
    """Serialise JSON losslessly for the current stdout.

    Non-ASCII is written as-is on UTF-8 streams and as ``\\uXXXX`` escapes
    otherwise, so redirected JSON never loses characters.
    """
    encoding = (getattr(sys.stdout, "encoding", None) or "").lower().replace("-", "")
    return json.dumps(payload, indent=2, ensure_ascii=encoding != "utf8")


def print_json(result: BaseModel) -> None:
    print(json_text(result.model_dump(mode="json")))


def info(args: argparse.Namespace, message: str) -> None:
    """Status output: stderr when --json is on, so stdout stays valid JSON."""
    print(message, file=sys.stderr if args.json else sys.stdout)


def write_text(path: str, text: str) -> Path:
    """Write a UTF-8 file, creating its folder."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


# --- single evaluations -------------------------------------------------------------------


def _print_warnings(warnings: list[EvaluationWarning]) -> None:
    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  - {warning.code}: {warning.message}")


def _print_judged_by(metadata: Mapping[str, Any]) -> None:
    """The last line of a result: who judged it, how long it took and what it used."""
    parts = []
    if "judge" in metadata:
        parts.append(f"model: {metadata['judge']['model']}")
    if "latency_seconds" in metadata:
        parts.append(f"latency: {metadata['latency_seconds']}s")
    if "usage" in metadata:
        parts.append(Usage.model_validate(metadata["usage"]).describe())
    if parts:
        print(f"\n({', '.join(parts)})")


def _print_panel(metadata: Mapping[str, Any]) -> None:
    """What each member of a panel gave on its own."""
    for member in metadata.get("panel") or []:
        given = (
            f"{member['overall_score']:.3f}"
            if "overall_score" in member
            else f"A={member['overall_score_a']:.3f} B={member['overall_score_b']:.3f} "
            f"-> winner {member['overall_winner']}"
        )
        print(f"  ({member['provider']}/{member['model']}) {given}")


def print_judgment(result: JudgeResult) -> None:
    print(f"\nOverall winner: {result.overall_winner.value.upper()}")
    if result.overall_comment:
        print(f"Comment: {result.overall_comment}\n")
    if result.overall_score_a is not None and result.overall_score_b is not None:
        print(
            f"Overall score (weighted, 0-1): A={result.overall_score_a:.3f} "
            f"B={result.overall_score_b:.3f}"
        )
    for score in result.criteria:
        print(
            f"  [{score.criterion}] A={score.output_a_score} "
            f"B={score.output_b_score} -> winner {score.winner.value}"
        )
    _print_panel(result.metadata)
    _print_warnings(result.warnings)
    _print_judged_by(result.metadata)


def print_grade(result: PointwiseResult) -> None:
    label = "Reference grading" if result.mode == "reference" else "Pointwise grading"
    overall = "n/a" if result.overall_score is None else f"{result.overall_score:.3f}"
    print(f"\n{label}: overall score {overall} (weighted, 0-1)")
    for score in result.criteria:
        print(f"  [{score.criterion}] {score.score:g} - {score.explanation}")
    _print_panel(result.metadata)
    if result.feedback:
        print(f"\nFeedback: {result.feedback}")
    for title, items in (
        ("Missing information", result.missing_information),
        ("Unsupported claims", result.unsupported_claims),
    ):
        if items:
            print(f"\n{title}:")
            for item in items:
                print(f"  - {item}")
    if result.reference_metrics:
        m = result.reference_metrics
        print(f"\nReference metrics: token F1 {m.token_f1:.3f}, exact match {m.exact_match}")
        if m.semantic_similarity is not None:
            print(f"  semantic similarity {m.semantic_similarity:.3f} ({m.embedding_model})")
    _print_warnings(result.warnings)
    _print_judged_by(result.metadata)


def print_ranking(result: RankingResult) -> None:
    print(f"\nLeaderboard ({result.strategy}, criteria: {', '.join(result.criteria)}):")
    for row in result.leaderboard:
        record = ""
        if result.strategy == "round_robin":
            record = f"  W-L-T {row.wins}-{row.losses}-{row.ties}"
        print(f"  {row.rank}. {row.candidate}  score {row.score:.3f}{record}")
    _print_warnings(result.warnings)
    _print_judged_by(result.metadata)


def print_rag(result: RagResult) -> None:
    print(
        f"\nFaithfulness:      {_percent(result.faithfulness)} of claims supported by the contexts"
    )
    print(f"Answer relevance:  {_percent(result.answer_relevance)}")
    print(
        f"Context precision: {_percent(result.context_precision)} (relevant contexts ranked early)"
    )
    if result.context_recall is not None:
        print(f"Context recall:    {_percent(result.context_recall)} of the reference covered")
    for claim in result.unsupported_claims:
        print(f"  unsupported: {claim}")
    for verdict in result.contexts:
        mark = "relevant" if verdict.relevant else "not relevant"
        print(f"  context {verdict.context_id}: {mark}")
    _print_warnings(result.warnings)
    _print_judged_by(result.metadata)


def print_agent(result: AgentResult) -> None:
    m = result.metrics
    print(
        f"\nSteps {m.steps}, tool calls {m.tool_calls} "
        f"({m.invalid_tool_calls} invalid, {m.failed_tool_calls} failed, "
        f"{m.repeated_calls} repeated)"
    )
    if m.expected_tool_recall is not None:
        print(f"Expected tools used: {m.expected_tool_recall:.0%}")
    for check in result.checks:
        where = f"step {check.step}: " if check.step else ""
        print(f"  {check.severity}: {where}{check.message}")
    print_grade(result.grade)


def print_consistency(report: ConsistencyReport) -> None:
    print(
        f"\n{report.mode} consistency over {report.succeeded}/{report.samples} sample(s) "
        f"at temperature {report.temperature:g}"
    )
    if report.agreement_rate is not None:
        print(
            f"  modal verdict {report.modal_winner} in {report.agreement_rate:.0%} of samples "
            f"{report.winner_counts}"
        )
    if report.mean is not None:
        print(
            f"  {report.metric}: mean {report.mean:+.3f}, sd {report.std:.3f}, "
            f"95% CI [{report.ci_low:+.3f}, {report.ci_high:+.3f}]"
        )
    for error in report.errors:
        print(f"  failed sample: {error}")
    for note in report.notes:
        print(f"  note: {note}")


# --- datasets and recorded runs -----------------------------------------------------------


def print_dataset_report(args: argparse.Namespace, report: DatasetReport) -> None:
    kind = report.kind or "unknown"
    info(args, f"{report.source}: {report.format}, kind {kind}, {report.rows} row(s)")
    info(args, f"  valid rows: {report.valid_rows}/{report.rows}")
    if report.fingerprint:
        info(args, f"  fingerprint (dataset version): {report.fingerprint}")
    if report.aliases:
        aliases = ", ".join(f"{k} -> {v}" for k, v in report.aliases.items())
        info(args, f"  column aliases: {aliases}")
    if report.unknown_columns:
        info(args, f"  ignored columns: {', '.join(report.unknown_columns)}")
    for issue in report.issues:
        where = f"row {issue.row}" if issue.row else "dataset"
        info(args, f"  {issue.severity}: {where}: {issue.message}")
    if report.issues_truncated:
        info(args, f"  ... and {report.issues_truncated} more issue(s)")


def print_run_summary(summary: DatasetSummary) -> None:
    print(
        f"\n{summary.kind} run: {summary.succeeded}/{summary.total} succeeded, "
        f"{summary.failed} failed" + (f", {summary.resumed} resumed" if summary.resumed else "")
    )
    if summary.kind == "pairwise":
        print(f"  overall winners: A={summary.wins_a} B={summary.wins_b} tie={summary.ties}")
        for m in summary.models:
            print(
                f"  {m.model:<24} win rate {m.win_rate:.3f}  "
                f"(W-L-T {m.wins}-{m.losses}-{m.ties} over {m.rows})"
            )
    else:
        if summary.mean_overall_score is not None:
            print(f"  mean overall score: {summary.mean_overall_score:.3f}")
        if summary.mean_token_f1 is not None:
            print(f"  mean token F1 vs reference: {summary.mean_token_f1:.3f}")
        if summary.mean_semantic_similarity is not None:
            print(f"  mean semantic similarity: {summary.mean_semantic_similarity:.3f}")
        if summary.rows_with_unsupported_claims is not None:
            print(f"  rows with unsupported claims: {summary.rows_with_unsupported_claims}")
        for m in summary.models:
            print(f"  {m.model:<24} mean score {m.mean_overall_score:.3f} over {m.rows} row(s)")
    for name, means in summary.criteria_means.items():
        values = ", ".join(f"{k}={v:g}" for k, v in means.items())
        print(f"  [{name}] mean {values}")
    if summary.warning_counts:
        counts = ", ".join(f"{k}={v}" for k, v in summary.warning_counts.items())
        print(f"  warnings: {counts}")
    for judge, rows in summary.fallback_rows.items():
        print(f"  judged by the fallback {judge}: {rows} of {summary.succeeded} row(s)")
    if summary.usage is not None:
        print(f"  {summary.usage.describe()}")


def print_human_agreement(report: HumanAgreementReport) -> None:
    print(f"\n{report.judge} on {report.items} labelled row(s), {report.votes} human vote(s)\n")
    _print_measures(human_agreement_rows(report), report.notes)


def print_score_agreement(report: ScoreAgreementReport) -> None:
    print(f"\n{report.judge} on {report.items} labelled row(s), {report.votes} human score(s)\n")
    _print_measures(score_agreement_rows(report), report.notes)


def print_stress(report: StressReport) -> None:
    gained = "lead" if report.kind == "pairwise" else "score"
    print(f"\n{report.judge} on {report.rows} row(s)")
    for change, changed, without, more, shift in stress_rows(report):
        print(f"\n  {change}")
        print(f"    verdicts changed   {changed}")
        if without != "-":
            print(f"    without it         {without}  (more often with it: {more})")
        if shift != "-":
            print(f"    change in {gained:<9}{shift}")
    _print_notes(report.notes)


def _print_notes(notes: Sequence[str]) -> None:
    for note in notes:
        print(f"\n  note: {note}")


def _print_measures(rows: Sequence[tuple[str, str, str, str]], notes: Sequence[str]) -> None:
    for measure, value, interval, against in rows:
        print(f"  {measure:<43} {value:>12}  [{interval}]")
        print(f"  {'':<43} {'':>12}  {against}")
    _print_notes(notes)


def print_comparison(c: RunComparison) -> None:
    print(f"Comparing {c.candidate_id} (candidate) against {c.baseline_id} (baseline)")
    print(f"  metric: {c.metric}; matched rows: {c.matched_rows}", end="")
    extra = []
    if c.baseline_only:
        extra.append(f"{c.baseline_only} only in baseline")
    if c.candidate_only:
        extra.append(f"{c.candidate_only} only in candidate")
    print(f" ({', '.join(extra)})" if extra else "")
    if c.mean_delta is not None:
        print(
            f"  mean: {c.baseline_mean:.3f} -> {c.candidate_mean:.3f} "
            f"(change {c.mean_delta:+.3f}, 95% CI [{c.ci_low:+.3f}, {c.ci_high:+.3f}], "
            f"{c.ci_method})"
        )
    print(f"  verdict: {c.verdict.replace('_', ' ').upper()}")
    if c.winner_flips is not None:
        print(f"  winner flips: {c.winner_flips}")
    if c.regressed_rows or c.improved_rows:
        print(f"  rows regressed: {c.regressed_rows}; rows improved: {c.improved_rows}")
    for d in c.regressions[:5]:
        print(f"    worse  {d.row_id}: {d.baseline:.3f} -> {d.candidate:.3f}")
    for name, delta in c.criteria_deltas.items():
        print(f"  [{name}] mean change {delta:+.3f}")
    for warning in c.warnings:
        print(f"  warning: {warning}")


def print_judge_agreement(agreement: JudgeAgreement) -> None:
    print(f"{agreement.judge_a} vs {agreement.judge_b} on {agreement.matched_rows} row(s)")
    if agreement.cohen_kappa is not None:
        print(
            f"  winner agreement {agreement.raw_agreement:.0%}, "
            f"Cohen's kappa {agreement.cohen_kappa:+.3f}"
        )
    if agreement.mean_absolute_difference is not None:
        rho = "n/a" if agreement.spearman is None else f"{agreement.spearman:+.3f}"
        print(
            f"  Spearman rho {rho}, mean absolute score difference "
            f"{agreement.mean_absolute_difference:.3f}"
        )
    for note in agreement.notes:
        print(f"  note: {note}")
