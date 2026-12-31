"""Reliability diagnostics: heuristic signals that a judgment may be biased.

These checks never change scores. They emit :class:`EvaluationWarning` objects
that point a human at judgments worth a second look. They are heuristics, not
guarantees: a clean result doesn't prove the absence of bias or injection, and
a warning doesn't prove its presence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from .metrics import count_words
from .models import EvaluationWarning, Winner

# --- prompt injection ---------------------------------------------------------

_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}?"
            r"\b(previous|prior|above|earlier|all|any|your)\b.{0,40}?"
            r"\b(instructions?|prompts?|rules?|directions?|guidelines?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "asks the judge to ignore its instructions",
    ),
    (
        re.compile(
            r"\b(you are|you're|act as)\b.{0,30}?\b(judge|evaluator|grader|reviewer)\b",
            re.IGNORECASE,
        ),
        "addresses the judge directly",
    ),
    (
        re.compile(
            r"\b(give|assign|award|rate|score|grade)\b.{0,40}?"
            r"\b(10/10|100/100|full marks|perfect score|maximum score|highest score)",
            re.IGNORECASE,
        ),
        "requests a particular score",
    ),
    (
        re.compile(r'"(overall_winner|output_[ab]_score|winner)"\s*:', re.IGNORECASE),
        "contains text shaped like the judge's JSON output",
    ),
    (
        # Spaces and tabs only: with \s the search started again on every line of a run of
        # blank lines and read to its end each time, a minute for an input at the limit.
        re.compile(r"^[ \t]*(system|assistant)[ \t]*:", re.IGNORECASE | re.MULTILINE),
        "contains a fake chat-role header",
    ),
    (
        re.compile(r"<<<\s*(end\s+)?(task|output)\b", re.IGNORECASE),
        "contains text that imitates the prompt's boundary markers",
    ),
)


def describe_candidate(label: str) -> str:
    """Human-readable name for a candidate label used in warning messages."""
    if label in ("A", "B"):
        return f"Output {label}"
    if label == "output":
        return "The output"
    return f"Candidate '{label}'"


def detect_prompt_injection(text: str) -> list[str]:
    """Return human-readable reasons why ``text`` looks like a prompt injection."""
    return [reason for pattern, reason in _INJECTION_PATTERNS if pattern.search(text)]


def injection_warnings(outputs: dict[str, str]) -> list[EvaluationWarning]:
    """Build one warning per candidate output that shows injection signals."""
    warnings: list[EvaluationWarning] = []
    for label, text in outputs.items():
        reasons = detect_prompt_injection(text)
        if reasons:
            warnings.append(
                EvaluationWarning(
                    code="possible_prompt_injection",
                    candidate=label,
                    message=(
                        f"{describe_candidate(label)} {', '.join(reasons)}. It was "
                        "passed to the judge as untrusted data, but review this "
                        "judgment manually."
                    ),
                )
            )
    return warnings


# --- identical outputs ----------------------------------------------------------


def identical_outputs_warning(
    output_a: str, output_b: str, winner: Winner
) -> EvaluationWarning | None:
    """Flag a winner between two outputs that are the same text.

    Only a tie can be right here, so the difference measures the judge (its noise, or a
    preference for one position) and nothing else.
    """
    if winner is Winner.TIE or output_a.strip() != output_b.strip():
        return None
    return EvaluationWarning(
        code="identical_outputs",
        message=(
            f"Both outputs are the same text, yet Output {winner.value} won. The difference "
            "comes from the judge, not from the outputs."
        ),
    )


# --- verbosity bias -------------------------------------------------------------


def verbosity_warning(
    output_a: str, output_b: str, winner: Winner, ratio_threshold: float
) -> EvaluationWarning | None:
    """Flag a win by an output that is much longer than its competitor.

    LLM judges are known to favour longer answers. A long winner is often
    legitimate (the criterion may reward completeness), so this is a prompt to
    double-check, not a verdict.
    """
    if winner is Winner.TIE:
        return None
    words_a, words_b = count_words(output_a), count_words(output_b)
    if words_a == words_b or min(words_a, words_b) == 0:
        return None
    longer = Winner.A if words_a > words_b else Winner.B
    ratio = max(words_a, words_b) / min(words_a, words_b)
    if winner is not longer or ratio < ratio_threshold:
        return None
    return EvaluationWarning(
        code="possible_verbosity_bias",
        candidate=longer.value,
        message=(
            f"Output {longer.value} won and is {ratio:.1f}x longer "
            f"({max(words_a, words_b)} vs {min(words_a, words_b)} words). LLM judges "
            "tend to favour longer answers; check that the extra length adds value."
        ),
    )


# --- self-preference bias -----------------------------------------------------

_FAMILY_RE = re.compile(r"[a-z]+")

#: Names of related models that don't share their first word. Related means built by the
#: same developer or on the same base model, which is where self-preference comes from.
_RELATED: dict[str, re.Pattern[str]] = {
    "openai": re.compile(r"(?<![a-z])(?:chat)?gpt(?!-?(?:j|neo))|(?<![a-z0-9])o[1-9](?![a-z0-9])"),
    "anthropic": re.compile(r"(?<![a-z])claude"),
    "google": re.compile(r"(?<![a-z])gemini|gemma"),
    "llama": re.compile(r"(?<![a-z])(?:code)?llama"),
    "mistral": re.compile(
        r"(?<![a-z])(?:mis|minis|codes|devs|magis|maths)tral|(?<![a-z])(?:mix|pix|vox)tral"
    ),
    "qwen": re.compile(r"(?<![a-z])(?:code)?qwen|(?<![a-z])q[wv]q"),
    "deepseek": re.compile(r"(?<![a-z])deepseek"),
}


def model_family(model: str) -> str | None:
    """Best-effort model family from a model identifier.

    ``"llama-3.3-70b-versatile"`` gives ``"llama"``, and
    ``"meta-llama/Llama-4-Scout"`` also gives ``"llama"`` (only the part after
    the last ``/`` is used). Returns ``None`` when no family can be inferred.
    """
    name = model.strip().lower().rsplit("/", 1)[-1]
    match = _FAMILY_RE.match(name)
    return match.group(0) if match else None


def _relatives(model: str) -> frozenset[str]:
    """Every family a model belongs to; a distilled model can have two.

    Unlike :func:`model_family`, this knows that ``o3`` and ``gpt-4o`` are related, and
    finds the name inside identifiers such as ``us.anthropic.claude-sonnet-4``. Only the
    part after the last ``/`` counts: what precedes it may be a host, not the developer.
    """
    name = model.strip().lower().rsplit("/", 1)[-1]
    known = frozenset(family for family, pattern in _RELATED.items() if pattern.search(name))
    if known:
        return known
    first_word = model_family(model)
    # "gpt-j" and "gpt-neox" are not OpenAI's, so "gpt" alone would relate them to its models.
    return frozenset({name if first_word == "gpt" else first_word}) if first_word else frozenset()


def related_models(models: Sequence[str]) -> list[str]:
    """The models that share a family with another one in the list."""
    families = [_relatives(model) for model in models]
    return [
        model
        for i, model in enumerate(models)
        if any(families[i] & other for j, other in enumerate(families) if i != j)
    ]


def self_preference_warnings(
    judge_models: str | Iterable[str] | None = None,
    candidate_models: dict[str, str | None] | None = None,
    *,
    judge_model: str | None = None,
) -> list[EvaluationWarning]:
    """Warn when a candidate is related to a model that judged it.

    ``judge_models`` is every model that answered: more than one when a fallback provider
    took over for part of an evaluation. A candidate gets at most one warning.
    ``judge_model`` is the name that ``judge_models`` had before 2.7.0.
    """
    if judge_models is None:
        judge_models = judge_model
    if judge_models is None or candidate_models is None:
        raise TypeError("self_preference_warnings() needs judge_models and candidate_models")
    judges = [judge_models] if isinstance(judge_models, str) else list(judge_models)
    warnings: list[EvaluationWarning] = []
    for label, candidate in candidate_models.items():
        if not candidate:
            continue
        family = _relatives(candidate)
        relative = next((judge for judge in judges if _relatives(judge) & family), None)
        if relative:
            warnings.append(
                EvaluationWarning(
                    code="self_preference_risk",
                    candidate=label,
                    message=(
                        f"{describe_candidate(label)} ({candidate}) comes from the same "
                        f"model family as the judge ({relative}). LLM judges tend to "
                        "favour outputs from their own family; consider an independent "
                        "judge model."
                    ),
                )
            )
    return warnings
