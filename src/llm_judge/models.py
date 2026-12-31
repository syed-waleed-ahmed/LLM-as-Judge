"""Typed data models for evaluation inputs and results.

Using Pydantic gives us three things for free:

* **Validation** of the LLM's JSON output (scores are finite numbers, the winner
  is a valid enum value, required fields are present).
* **Serialisation** to and from JSON and plain dicts for the API, CLI, and UI.
* **Documentation**: the schema is the single source of truth for what a
  judgment looks like.

Every result carries :data:`RESULT_SCHEMA_VERSION`. Backwards-compatible
(additive) changes bump the minor number; breaking changes bump the major.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Annotated, Any, Literal, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

#: Version of the JSON result schema produced by this library.
RESULT_SCHEMA_VERSION = "1.4"

# Bounds on judge-supplied lists, so a runaway reply can't bloat a result.
MAX_LIST_ITEMS = 25
_MAX_ITEM_CHARS = 500


def _none_to_empty(value: object) -> object:
    return "" if value is None else value


def _clean_items(value: object) -> object:
    """Drop blank and non-text items and cap the rest; ``null`` means no items."""
    if value is None:
        return []
    if isinstance(value, list):
        items = [v.strip() for v in value if isinstance(v, str) and v.strip()]
        return [v[:_MAX_ITEM_CHARS] for v in items[:MAX_LIST_ITEMS]]
    return value


#: Free text from the judge, which may send ``null`` when it has nothing to say.
JudgeText = Annotated[str, BeforeValidator(_none_to_empty)]
#: A list of short statements from the judge.
JudgeTextList = Annotated[list[str], BeforeValidator(_clean_items)]


class Usage(BaseModel):
    """The judge calls behind a result, and the tokens their servers reported.

    Repair retries and both orders of a comparison count. Calls that failed are not in it,
    because a failed call reports no tokens.
    """

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: Calls whose server didn't say how many tokens they took: the totals leave them out.
    calls_without_tokens: int = 0
    #: In the currency of ``JUDGE_PRICES``. None unless every call has a price and its tokens.
    cost: float | None = None

    @classmethod
    def total(cls, parts: Iterable[Usage]) -> Usage:
        """The sum of several results. One result of unknown cost makes the total unknown."""
        parts = [part for part in parts if part.calls]
        costs = [part.cost for part in parts]
        known = [cost for cost in costs if cost is not None]
        return cls(
            calls=sum(part.calls for part in parts),
            prompt_tokens=sum(part.prompt_tokens for part in parts),
            completion_tokens=sum(part.completion_tokens for part in parts),
            calls_without_tokens=sum(part.calls_without_tokens for part in parts),
            cost=round(sum(known), 8) if known and len(known) == len(costs) else None,
        )

    def describe(self) -> str:
        """``"2 judge calls, 1,200 tokens in and 150 out, cost 0.0003"``."""
        text = f"{self.calls:,} judge call{'' if self.calls == 1 else 's'}"
        if self.calls > self.calls_without_tokens:
            text += f", {self.prompt_tokens:,} tokens in and {self.completion_tokens:,} out"
            if self.calls_without_tokens:
                text += f" ({self.calls_without_tokens:,} without a token count)"
        if self.cost is not None:
            text += f", cost {self.cost:.4g}"
        return text


# A single capital letter. Lowercase ones are never touched, so ordinary prose such as
# "a response a reader expects" stays as it is, and neither are "A+", "B-grade" or "U.S.A.".
_LETTER_RE = re.compile(r"(?:(?<![\w.+#/-])|(?<=/))[AB](?![\w+#-]|\.\w)")
_NAMED_RE = re.compile(r"\b(?:outputs?|responses?|candidates?)\s+$", re.IGNORECASE)
# "Output A and B", "A vs. B", "A, B": the second letter means what the first one means.
_JOINED_RE = re.compile(r"\s*(,|&|/|\b(?:and|or|nor|vs\.?|versus)\b)\s*", re.IGNORECASE)
_SENTENCE_START_RE = re.compile(r"(?:^|[.!?:;\n•(\"“‘'])[\s*_-]*$")
_CLAUSE_START_RE = re.compile(r"[,—–]\s*$")
_WORD_BEFORE_RE = re.compile(r"([^\W\d_]+)\s+$")
# Words that make sense before a letter only when it names an output. "vitamin" (B) and
# "plan" (A) are not among them.
_BEFORE_LABEL = frozenset(
    "about above against although and as beat beating because beats behind below between beyond "
    "both but by choose chose defeats edges either exceeds favor favors favour favours for from "
    "given gives if in into like makes matches more neither of on or out outperforms outscores "
    "over pick picked picks prefer preferred prefers puts ranks rates scores since so surpasses "
    "than that though to tops trails unlike versus vs when where whereas while with".split()
)
# Between one of these and a verb a letter is an output, also as the only letter of the text:
# "Both are wrong, but B offers more". "if" and "when" are left out: a variable follows them
# as often.
_OPENS_A_CLAUSE = frozenset("although because but so though whereas while".split())
# Words that open a statement about an output only when a verb follows: "Hence B wins",
# but "an overall B grade".
_LEAD_IN = frozenset(
    "accordingly additionally again arguably certainly clearly consequently conversely evidently "
    "finally furthermore hence here however indeed instead likewise meanwhile moreover "
    "nevertheless nonetheless obviously otherwise overall similarly still then therefore thus "
    "ultimately yet".split()
)
# "the winner is B", "the better one is A". Not "the answer is B", which may be an option of
# the task.
_VERDICT_BEFORE_RE = re.compile(
    r"\b(?:winner|(?:better|best|stronger|strongest|weaker|weakest|worse|worst|superior|preferred)"
    r"(?:\s+(?:one|output|response|candidate))?)\s+(?:is|was|remains)\s+$",
    re.IGNORECASE,
)
# What follows a letter that is the subject of a statement. A past tense counts when a word
# follows that no noun follows: "A provided less detail", but "A detailed answer".
_VERB_AFTER = (
    r"['’]s\b"
    r"|\s+(?:is|was|has|does|had|did|could|might|must|should|would)(?:n['’]t)?\b"
    r"|\s+(?:also|alone|only|can|cannot|may|will|gave|won|lost|made|got|took|wrote|said|kept|chose"
    r"|came|went|fell)\b"
    r"|\s+[a-z]+ed\s+(?:the|an?|to|it|its|this|that|these|those|more|less|fewer|no|not|all|both"
    r"|each|every|some|any|only|in|on|at|with|by|for|from|of|out|up|\d+)(?![\w-])"
    r"|\s+(?!(?:series|lens|news|means)\b)[a-z]+(?<![sui])s\b"
)
_VERB_AFTER_RE = re.compile(_VERB_AFTER)
# At the start of a sentence "A" may be the article, so a verb or the end has to follow.
_AFTER_LABEL_RE = re.compile(r"[,:]|[.!]?\s*$|\s+(?:and|or|vs)\b|" + _VERB_AFTER)
_SWAP = {"A": "B", "B": "A"}


def _stands_alone_for_output(text: str, start: int, end: int) -> bool:
    """Whether a letter without "Output" before it still names one."""
    before = text[max(0, start - 60) : start]
    if _SENTENCE_START_RE.search(before):
        return bool(_AFTER_LABEL_RE.match(text, end))
    if _VERDICT_BEFORE_RE.search(before):
        return True
    word = _WORD_BEFORE_RE.search(before)
    if word and word.group(1).lower() in _LEAD_IN:
        return bool(_VERB_AFTER_RE.match(text, end))
    if word:
        return word.group(1).lower() in _BEFORE_LABEL
    return bool(_CLAUSE_START_RE.search(before))


def _opens_its_own_clause(text: str, start: int, end: int) -> bool:
    word = _WORD_BEFORE_RE.search(text, max(0, start - 60), start)
    if not word or word.group(1).lower() not in _OPENS_A_CLAUSE:
        return False
    return bool(_VERB_AFTER_RE.match(text, end))


def swap_labels(text: str) -> str:
    """Exchange the references to outputs A and B in free text.

    Used when a judgment produced with the outputs in swapped positions is
    mapped back to the canonical orientation: the judge's prose refers to the
    labels it saw, so those references must be swapped along with the scores.
    Later mentions often leave out the word ("Output B is better than A"), so a
    letter on its own counts where it can only mean an output.

    No rule here depends on which of the two letters it looks at. That is why
    applying the function twice returns the original text.
    """
    labels: list[int] = []
    certain = False
    last_end, last_is_label = 0, False
    for letter in _LETTER_RE.finditer(text):
        start, end = letter.span()
        joined = _JOINED_RE.fullmatch(text, last_end, start) if last_end else None
        if _NAMED_RE.search(text, max(0, start - 60), start):
            is_label = certain = True
        elif joined:
            # "plan A fails, B is safer" has its own verb; "options A, B and C" is a list.
            own_clause = joined.group(1) == "," and _VERB_AFTER_RE.match(text, end)
            is_label = last_is_label or bool(own_clause)
        else:
            is_label = _stands_alone_for_output(text, start, end)
            certain = certain or (is_label and _opens_its_own_clause(text, start, end))
        if is_label:
            labels.append(start)
        last_end, last_is_label = end, is_label
    if not certain and len({text[position] for position in labels}) < 2:
        return text  # one letter that nothing marks as an output may be anything
    chars = list(text)
    for position in labels:
        chars[position] = _SWAP[chars[position]]
    return "".join(chars)


def _coerce_winner(value: object) -> object:
    """Accept case and whitespace variants such as ``"Tie"`` or ``" a "``.

    Winners are always recomputed from the scores, so being lenient here costs
    nothing and avoids a needless repair retry.
    """
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.lower() == "tie":
            return "tie"
        if cleaned.upper() in ("A", "B"):
            return cleaned.upper()
    return value


class Winner(str, Enum):  # noqa: UP042 - StrEnum would change str(Winner.A) for users
    """Which output a judge preferred."""

    A = "A"
    B = "B"
    TIE = "tie"

    def swapped(self) -> Winner:
        """Return the winner as if outputs A and B had been swapped."""
        if self is Winner.A:
            return Winner.B
        if self is Winner.B:
            return Winner.A
        return Winner.TIE


def _one_line(value: object) -> object:
    return " ".join(value.split()) if isinstance(value, str) else value


class ScoreLevel(BaseModel):
    """What one score on a criterion's scale means."""

    model_config = ConfigDict(frozen=True)

    score: int
    description: Annotated[str, BeforeValidator(_one_line)] = Field(
        ..., min_length=1, max_length=300
    )


def _without_model_serializer(schema: Mapping[str, Any]) -> dict[str, Any]:
    """The core schema of a model without the model's own serializer, for its JSON schema."""
    copy = dict(schema)
    if copy.get("type") == "model":
        copy.pop("serialization", None)
    elif isinstance(copy.get("schema"), dict):  # a validator of the model, wrapped around it
        copy["schema"] = _without_model_serializer(copy["schema"])
    return copy


class Criterion(BaseModel):
    """A single dimension to evaluate outputs against.

    ``weight`` controls the criterion's share of the overall score. Weights are
    relative: ``[2, 1]`` and ``[4, 2]`` give identical results.

    ``levels`` optionally says what scores mean, as ``{1: "Wrong", 10: "Right and
    complete"}`` or a list of :class:`ScoreLevel`. A few scores are enough.
    Without levels, the criterion and its prompt are what they were before levels
    existed, so old checkpoints and comparisons stay valid.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(..., min_length=1, max_length=1000)
    scale_min: int = Field(default=1, ge=0)
    scale_max: int = Field(default=10, le=100)
    weight: float = Field(default=1.0, gt=0, le=100)
    levels: tuple[ScoreLevel, ...] = Field(default=(), max_length=11)

    @field_validator("levels", mode="before")
    @classmethod
    def _levels_by_score(cls, value: object) -> object:
        if isinstance(value, Mapping):
            return [{"score": score, "description": text} for score, text in value.items()]
        return () if value is None else value

    @model_serializer(mode="wrap")
    def _without_empty_levels(self, serialize: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = serialize(self)
        if not data.get("levels"):
            data.pop("levels", None)
        return data

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        # A serializer of its own makes the schema of what is written "any object", in the
        # OpenAPI document too. This one only leaves an empty ``levels`` out, so the schema
        # of the fields is the true one.
        if handler.mode == "serialization":
            core_schema = cast(CoreSchema, _without_model_serializer(core_schema))
        return handler(core_schema)

    @model_validator(mode="after")
    def _check_scale(self) -> Criterion:
        if self.scale_max <= self.scale_min:
            raise ValueError(
                f"scale_max ({self.scale_max}) must be greater than "
                f"scale_min ({self.scale_min}) for criterion '{self.name}'."
            )
        scores = [level.score for level in self.levels]
        if len(set(scores)) < len(scores):
            raise ValueError(f"A score of criterion '{self.name}' is described twice.")
        if any(not self.scale_min <= score <= self.scale_max for score in scores):
            raise ValueError(
                f"The described scores of criterion '{self.name}' must lie between "
                f"{self.scale_min} and {self.scale_max}."
            )
        return self

    def clamp(self, score: float) -> float:
        """Clamp ``score`` into ``[scale_min, scale_max]``."""
        return max(float(self.scale_min), min(float(self.scale_max), score))

    def normalise(self, score: float) -> float:
        """Map a score on this criterion's scale onto ``[0, 1]``.

        Normalising before aggregating means a criterion scored 0-100 doesn't
        outweigh one scored 1-10 just because its numbers are bigger.
        """
        return (self.clamp(score) - self.scale_min) / (self.scale_max - self.scale_min)


class CriterionScore(BaseModel):
    """The judge's assessment of both outputs on one criterion."""

    criterion: str
    output_a_score: float = Field(allow_inf_nan=False)
    output_b_score: float = Field(allow_inf_nan=False)
    output_a_explanation: JudgeText = ""
    output_b_explanation: JudgeText = ""
    winner: Winner

    @field_validator("winner", mode="before")
    @classmethod
    def _lenient_winner(cls, value: object) -> object:
        return _coerce_winner(value)

    def swapped(self) -> CriterionScore:
        """Return a copy with A/B roles exchanged.

        Used by position-bias mitigation. When the outputs are sent in reversed
        order, the raw response is expressed in terms of the reversed labels, so
        it is swapped back into canonical (A, B) orientation before merging. The
        label references inside the explanations are swapped too.
        """
        return CriterionScore(
            criterion=self.criterion,
            output_a_score=self.output_b_score,
            output_b_score=self.output_a_score,
            output_a_explanation=swap_labels(self.output_b_explanation),
            output_b_explanation=swap_labels(self.output_a_explanation),
            winner=self.winner.swapped(),
        )


class EvaluationWarning(BaseModel):
    """A non-fatal signal that a judgment may be unreliable.

    Warnings never change scores. They tell the caller where a human should
    look, for example a suspected prompt injection or verbosity bias.
    """

    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    criterion: str | None = None
    candidate: str | None = None


class JudgeResult(BaseModel):
    """The complete result of judging a pair of outputs.

    The LLM is asked to produce ``criteria``, ``overall_winner`` and
    ``overall_comment``. Everything else is computed by the library: the
    winners are recomputed from the scores, ``overall_score_a`` and
    ``overall_score_b`` are the weighted means of the normalised scores (0-1),
    and ``warnings`` and ``metadata`` describe how the judgment was made.
    """

    schema_version: str = RESULT_SCHEMA_VERSION
    criteria: list[CriterionScore] = Field(..., min_length=1)
    overall_winner: Winner
    overall_comment: JudgeText = ""
    overall_score_a: float | None = Field(default=None, ge=0, le=1)
    overall_score_b: float | None = Field(default=None, ge=0, le=1)
    warnings: list[EvaluationWarning] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)

    @field_validator("overall_winner", mode="before")
    @classmethod
    def _lenient_winner(cls, value: object) -> object:
        return _coerce_winner(value)

    def score_for(self, output: str) -> float:
        """Return the unweighted mean raw score across criteria for ``"A"`` or ``"B"``.

        Prefer ``overall_score_a`` and ``overall_score_b``, which are weighted
        and scale-normalised, when the criteria use different scales.
        """
        if output not in ("A", "B"):
            raise ValueError("output must be 'A' or 'B'")
        attr = "output_a_score" if output == "A" else "output_b_score"
        return sum(getattr(c, attr) for c in self.criteria) / len(self.criteria)

    def swapped(self) -> JudgeResult:
        """Return a copy with every A/B role (scores, text, winners) exchanged."""
        return self.model_copy(
            update={
                "criteria": [c.swapped() for c in self.criteria],
                "overall_winner": self.overall_winner.swapped(),
                "overall_comment": swap_labels(self.overall_comment),
                "overall_score_a": self.overall_score_b,
                "overall_score_b": self.overall_score_a,
            }
        )


# --- pointwise and reference-based grading ----------------------------------------


class PointwiseScore(BaseModel):
    """The judge's score for a single output on one criterion."""

    criterion: str
    score: float = Field(allow_inf_nan=False)
    explanation: JudgeText = ""


class ReferenceMetrics(BaseModel):
    """LLM-free similarity between an output and its reference.

    ``token_f1`` is the SQuAD-style bag-of-words F1 over lower-cased word tokens
    (single characters in Chinese, Japanese and Thai).
    It measures lexical overlap, not meaning: a correct paraphrase can score
    low. ``semantic_similarity`` is the cosine similarity of the two texts'
    embeddings; it's filled only when an embedding backend is configured
    (``JUDGE_EMBEDDINGS_PROVIDER``). Read both alongside the judge's criteria,
    not instead of them.
    """

    exact_match: bool
    token_f1: float = Field(ge=0, le=1)
    semantic_similarity: float | None = Field(default=None, ge=-1, le=1)
    embedding_model: str | None = None


class PointwiseResult(BaseModel):
    """The result of grading a single output, optionally against a reference."""

    schema_version: str = RESULT_SCHEMA_VERSION
    mode: Literal["pointwise", "reference"] = "pointwise"
    criteria: list[PointwiseScore] = Field(..., min_length=1)
    #: Weighted mean of the scale-normalised criterion scores (0-1).
    overall_score: float | None = Field(default=None, ge=0, le=1)
    #: Actionable suggestions for improving the output.
    feedback: JudgeText = ""
    #: Reference mode: key points from the reference that the output omits.
    missing_information: JudgeTextList = Field(default_factory=list)
    #: Reference mode: claims in the output that the reference contradicts or
    #: doesn't support (hallucination indicators).
    unsupported_claims: JudgeTextList = Field(default_factory=list)
    reference_metrics: ReferenceMetrics | None = None
    warnings: list[EvaluationWarning] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)


# --- multi-candidate ranking ----------------------------------------------------------


class PairwiseMatch(BaseModel):
    """One head-to-head comparison inside a round-robin ranking.

    ``candidate_a`` and ``candidate_b`` keep the order in which the candidates
    were supplied. ``presented_first`` records which one the judge actually saw
    in position A.
    """

    candidate_a: str
    candidate_b: str
    presented_first: str
    winner: str | None = None  # a candidate id, "tie", or None when the match failed
    overall_score_a: float | None = None
    overall_score_b: float | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class RankedCandidate(BaseModel):
    """A candidate's position on the leaderboard."""

    candidate: str
    rank: int = Field(ge=1)
    #: Round robin: (wins + 0.5 * ties) / matches played. Pointwise: overall score.
    score: float = Field(ge=0, le=1)
    #: Mean normalised overall score across the candidate's matches (or its grade).
    mean_overall_score: float | None = Field(default=None, ge=0, le=1)
    wins: int = 0
    losses: int = 0
    ties: int = 0
    model: str | None = None


class RankingResult(BaseModel):
    """The result of ranking two or more candidate outputs."""

    schema_version: str = RESULT_SCHEMA_VERSION
    strategy: Literal["round_robin", "pointwise"]
    criteria: list[str]
    leaderboard: list[RankedCandidate]
    matches: list[PairwiseMatch] = Field(default_factory=list)
    grades: dict[str, PointwiseResult] = Field(default_factory=dict)
    warnings: list[EvaluationWarning] = Field(default_factory=list)
    metadata: dict[str, object] = Field(default_factory=dict)
