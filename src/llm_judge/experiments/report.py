"""Shareable Markdown reports for recorded evaluation runs.

:func:`run_report` turns a stored run into a self-contained Markdown document:
what was evaluated, how it was judged (criteria, instructions, settings),
the results (overall, per criterion, per model, warnings, failures), an
optional comparison against a baseline run, and the reproducibility metadata.

Reports only restate what the store recorded. They add no numbers of their
own, and they label mock-judge runs as heuristic.
"""

from __future__ import annotations

import json
import re
import string
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

from .. import __version__
from ..models import Usage
from .compare import RunComparison, compare_runs
from .store import ExperimentStore, RunInfo

_VERDICT_TEXT = {
    "regression": "Regression detected",
    "improvement": "Improvement detected",
    "no_significant_change": "No significant change",
    "insufficient_data": "Insufficient data",
}


#: Server fingerprints that a report lists one by one.
_MAX_BUILDS = 3


class _Markdown(str):
    """Text that is Markdown already, and is put into the report as it is."""


_ENTITY = re.compile(r"&#?[0-9A-Za-z]+;")


def _text(value: object) -> str:
    """One line of plain text: what a viewer shows is ``value``, whatever it holds.

    A row id, a model name or the error page of a server is no part of the report's
    layout. Only what would be read as markup is changed, so most names stay as they are.
    """
    text = " ".join(str(value).split())
    struck = text.count("~") > 1  # one alone strikes nothing through
    parts = []
    for index, char in enumerate(text):
        before, after = text[index - 1 : index], text[index + 1 : index + 2]
        if char == "\\":  # an escape only before punctuation, as in C:\_new
            parts.append(char * 2 if not after or after in string.punctuation else char)
        elif char in "`*[]" or (char == "~" and struck):
            parts.append("\\" + char)
        elif char == "_":  # inside a word it marks nothing: row_1
            parts.append(char if before.isalnum() and after.isalnum() else "\\_")
        elif char == "<":
            parts.append("&lt;")
        elif char == "&" and _ENTITY.match(text, index):
            parts.append("&amp;")
        else:
            parts.append(char)
    return "".join(parts)


def _code(value: object) -> _Markdown:
    """``value`` as a code span that a backtick inside it doesn't end."""
    text = " ".join(str(value).split())
    if not text:
        return _Markdown("-")
    fence = "`" * (max((len(run) for run in re.findall("`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return _Markdown(f"{fence}{pad}{text}{pad}{fence}")


def _quote(text: object) -> list[str]:
    """The operator's own words, as written: Markdown in them stays inside the quote."""
    return ["> " + line if line.strip() else ">" for line in str(text).strip().splitlines()]


def _cell(value: object) -> str:
    """Render a table cell: no newlines or pipes, and a dash for missing values."""
    if value is None or value == "":
        return "-"
    if isinstance(value, _Markdown):
        text = " ".join(value.split())
    elif isinstance(value, float):
        text = f"{value:.3f}"
    else:
        text = _text(value)
    return text.replace("|", "\\|")


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return lines


def _pct(part: int | None, whole: int | None) -> str:
    if part is None or not whole:
        return "-"
    return f"{part} ({part / whole:.0%})"


def _run_section(run: RunInfo) -> list[str]:
    fingerprint = (run.dataset_fingerprint or "")[:12] or None
    lines = ["## Run", ""]
    fallbacks: dict[str, int] = run.summary.get("fallback_rows") or {}
    usage = run.summary.get("usage")
    fingerprints: dict[str, int] = run.summary.get("fingerprints") or {}
    builds = ", ".join(f"{_code(build)}: {rows} row(s)" for build, rows in fingerprints.items())
    if len(fingerprints) > _MAX_BUILDS:  # Groq gives another one on nearly every call
        builds = f"{len(fingerprints)} different ones, no single build judged this run"
    lines += _table(
        ["Field", "Value"],
        [
            ("Run id", _code(run.id)),
            ("Experiment", run.experiment),
            ("Recorded", run.created_at),
            ("Kind", run.kind),
            ("Status", run.status),
            ("Dataset", run.dataset_source),
            ("Dataset fingerprint", _code(fingerprint) if fingerprint else None),
            ("Judge", f"{run.judge_provider} · {run.judge_model}"),
            *(
                ("Judged by a fallback", f"{judge}: {_pct(rows, run.succeeded)} row(s)")
                for judge, rows in fallbacks.items()
            ),
            *([("Model builds (server fingerprints)", _Markdown(builds))] if builds else []),
            ("Prompt version", run.prompt_version),
            ("Duration", f"{run.duration_seconds:.1f} s"),
            *([("Judge calls", Usage.model_validate(usage).describe())] if usage else []),
            ("Rows", f"{run.succeeded} succeeded, {run.failed} failed, {run.total} total"),
        ],
    )
    if run.judge_provider == "mock":
        lines += [
            "",
            "> **Mock judge.** These scores come from a deterministic text heuristic, not an "
            "LLM, and it ignores judge instructions. They show how the pipeline works, not "
            "real quality judgments.",
        ]
    notes = run.notes.strip()
    if "\n" in notes:  # so that a heading or a table in them is seen to be theirs
        lines += ["", "Notes:", "", *_quote(notes)]
    elif notes:
        lines += ["", f"Notes: {notes}"]
    return lines


def _config_section(run: RunInfo) -> list[str]:
    config = run.config
    lines = ["## How it was judged", ""]
    criteria = config.get("criteria") or [{"name": c} for c in run.criteria]
    lines += _table(
        ["Criterion", "Scale", "Weight", "Description"],
        [
            (
                c.get("name"),
                f"{c['scale_min']}-{c['scale_max']}" if "scale_min" in c else None,
                None if c.get("weight") is None else f"{c['weight']:g}",
                c.get("description"),
            )
            for c in criteria
        ],
    )
    for c in criteria:
        if levels := c.get("levels"):
            meanings = "; ".join(
                f"{level['score']}: {_text(level['description'])}" for level in levels
            )
            lines += ["", f"Scores of {_text(c.get('name'))}: {meanings}"]
    instructions = config.get("instructions")
    if instructions:
        lines += ["", "Judge instructions:", "", *_quote(instructions)]
    settings = config.get("settings") or {}
    if settings:
        listed = ", ".join(_code(f"{k}={v}") for k, v in sorted(settings.items()))
        lines += ["", f"Settings: {listed}"]
    return lines


def _results_section(run: RunInfo) -> list[str]:
    summary = run.summary
    lines = ["## Results", ""]
    lines += _pairwise_table(summary) if run.kind == "pairwise" else _graded_table(summary)

    means: dict[str, dict[str, float]] = summary.get("criteria_means") or {}
    if means:
        sides = sorted({side for values in means.values() for side in values})
        labels = {"A": "Output A", "B": "Output B", "score": "Mean score"}
        lines += ["", "### Per criterion (raw scale)", ""]
        lines += _table(
            ["Criterion", *(labels.get(side, side) for side in sides)],
            [(name, *(values.get(side) for side in sides)) for name, values in means.items()],
        )
    models: list[dict[str, Any]] = summary.get("models") or []
    if models:
        lines += ["", "### Per model", "", *_model_table(models)]
    warnings: dict[str, int] = summary.get("warning_counts") or {}
    if warnings:
        ordered = sorted(warnings.items(), key=lambda item: (-item[1], item[0]))
        lines += ["", "### Reliability warnings", "", *_table(["Warning", "Rows"], ordered)]
    return lines


def _pairwise_table(summary: dict[str, Any]) -> list[str]:
    judged = summary.get("succeeded")
    wins = [_pct(summary.get(key), judged) for key in ("wins_a", "wins_b", "ties")]
    means = [summary.get("mean_overall_score_a"), summary.get("mean_overall_score_b"), None]
    return _table(
        ["Measure", "Output A", "Output B", "Ties"],
        [("Wins", *wins), ("Mean overall score (0-1)", *means)],
    )


def _graded_table(summary: dict[str, Any]) -> list[str]:
    rows: list[tuple[str, object]] = [
        ("Mean overall score (0-1)", summary.get("mean_overall_score"))
    ]
    if summary.get("mean_token_f1") is not None:
        rows.append(("Mean token F1 vs reference", summary["mean_token_f1"]))
    if summary.get("mean_semantic_similarity") is not None:
        rows.append(("Mean semantic similarity", summary["mean_semantic_similarity"]))
    unsupported = summary.get("rows_with_unsupported_claims")
    if unsupported is not None:
        rows.append(("Rows with unsupported claims", _pct(unsupported, summary.get("succeeded"))))
    return _table(["Measure", "Value"], rows)


def _model_table(models: Iterable[dict[str, Any]]) -> list[str]:
    return _table(
        ["Model", "Rows", "Wins", "Losses", "Ties", "Win rate", "Mean score"],
        [
            (
                m.get("model"),
                m.get("rows"),
                m.get("wins"),
                m.get("losses"),
                m.get("ties"),
                None if m.get("win_rate") is None else f"{m['win_rate']:.0%}",
                m.get("mean_overall_score"),
            )
            for m in models
        ],
    )


def _failures_section(store: ExperimentStore, run: RunInfo, max_rows: int) -> list[str]:
    if not run.failed:
        return []
    failed = [r for r in store.get_rows(run.id) if not r.ok]
    lines = ["## Failed rows", ""]
    lines += _table(
        ["Row", "Error"], [(r.row_id, (r.error or "")[:200]) for r in failed[:max_rows]]
    )
    if len(failed) > max_rows:
        lines += ["", f"... and {len(failed) - max_rows} more."]
    return lines


def _comparison_section(comparison: RunComparison, max_rows: int) -> list[str]:
    c = comparison
    lines = [
        "## Comparison with the baseline",
        "",
        f"**{_VERDICT_TEXT.get(c.verdict, c.verdict)}** (baseline {_code(c.baseline_id)}, "
        f"metric: {c.metric}).",
        "",
    ]
    interval = (
        f"{c.ci_low:+.3f} to {c.ci_high:+.3f} ({c.confidence:.0%}, {c.ci_method})"
        if c.ci_low is not None and c.ci_high is not None
        else None
    )
    lines += _table(
        ["Measure", "Value"],
        [
            ("Matched rows", c.matched_rows),
            ("Baseline mean", c.baseline_mean),
            ("Candidate mean", c.candidate_mean),
            ("Mean change", None if c.mean_delta is None else f"{c.mean_delta:+.3f}"),
            ("Confidence interval", interval),
            ("Smallest change that counts", f"{c.min_effect:.3f}"),
            ("Rows that regressed / improved", f"{c.regressed_rows} / {c.improved_rows}"),
            ("Winner flips", c.winner_flips),
            (
                "Failed rows (baseline / candidate)",
                f"{c.baseline_failed_rows} / {c.candidate_failed_rows}",
            ),
        ],
    )
    if c.criteria_deltas:
        lines += ["", "### Change per criterion", ""]
        lines += _table(
            ["Criterion", "Mean change"],
            [(name, f"{delta:+.3f}") for name, delta in c.criteria_deltas.items()],
        )
    if c.regressions:
        lines += ["", "### Largest regressions", ""]
        lines += _table(
            ["Row", "Baseline", "Candidate", "Change"],
            [
                (d.row_id, d.baseline, d.candidate, f"{d.delta:+.3f}")
                for d in c.regressions[:max_rows]
            ],
        )
    if c.warnings:
        lines += ["", "### Caveats", ""]
        lines += [f"- {_text(w)}" for w in c.warnings]
    return lines


def _reproducibility_section(run: RunInfo) -> list[str]:
    config = {k: v for k, v in run.config.items() if k != "criteria"}
    return [
        "## Reproducibility",
        "",
        "The judging configuration recorded with this run (criteria are listed above):",
        "",
        "```json",
        json.dumps(config, indent=2, sort_keys=True, ensure_ascii=False),
        "```",
    ]


def run_report(
    store: ExperimentStore,
    run_id: str,
    *,
    baseline_id: str | None = None,
    max_rows: int = 10,
    min_effect: float = 0.02,
    generated_at: datetime | None = None,
) -> str:
    """Render a Markdown report for a stored run, optionally compared with a baseline.

    ``run_id`` and ``baseline_id`` accept unique prefixes, as elsewhere in the
    store. ``max_rows`` caps the failed-row and regression listings.
    """
    run = store.require_run(run_id)
    when = (generated_at or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Evaluation report: {_text(run.name or run.id)}",
        "",
        f"Generated by LLM-as-Judge {__version__} on {when}.",
        "",
    ]
    sections = [
        _run_section(run),
        _config_section(run),
        _results_section(run),
        _failures_section(store, run, max_rows),
    ]
    if baseline_id:
        comparison = compare_runs(store, baseline_id, run.id, min_effect=min_effect)
        sections.append(_comparison_section(comparison, max_rows))
    sections.append(_reproducibility_section(run))
    for section in sections:
        if section:
            lines += section + [""]
    return "\n".join(lines).rstrip() + "\n"


__all__ = ["run_report"]
