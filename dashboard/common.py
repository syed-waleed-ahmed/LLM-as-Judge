"""Shared state, safeguards and components for the Streamlit dashboard.

Two operating modes:

* **Local** (default): full features, runs persist to ``JUDGE_DB_PATH``.
* **Public demo** (``JUDGE_DEMO_MODE=true``, e.g. on Streamlit Community
  Cloud): live judging is capped per visitor session and per day, inputs are
  size-limited, and each visitor's runs live only in their own session, so
  nothing is shared between visitors or persisted.

The judge is either the configured live provider (when it has credentials) or
the offline mock. Every result says which one produced it.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn, TypeVar

import streamlit as st

from llm_judge import (
    CRITERIA_PRESETS,
    REFERENCE_CRITERIA_PRESETS,
    Criterion,
    EvaluationWarning,
    Judge,
    JudgeResult,
    PointwiseResult,
    RankingResult,
    Winner,
    resolve_criterion,
)
from llm_judge.config import Settings
from llm_judge.datasets import DatasetSummary
from llm_judge.exceptions import ConfigurationError, LLMJudgeError, ValidationError
from llm_judge.experiments import ExperimentStore
from llm_judge.human_agreement import HumanAgreementReport, human_agreement_rows
from llm_judge.providers import (
    CallBudget,
    LLMProvider,
    MockProvider,
    QuotaExceededError,
    QuotaProvider,
    build_provider,
    configuration_status,
)

from . import charts

T = TypeVar("T")

#: Longest name a criterion can have (see ``Criterion.name``).
MAX_CRITERION_NAME = 120
MOCK_NOTICE = "Mock judge: a deterministic text heuristic, not an LLM. Use it to explore the UI."
#: Judging settings a visitor may change for their own session (Settings page).
SESSION_SETTINGS = ("temperature", "tie_margin")
#: Where Streamlit writes small text in the primary color.
_ACCENT_TEXT = (
    '[data-testid="stTab"][data-selected]',
    '[data-testid="stTab"][data-hovered]',
    '[data-testid="stSliderThumbValue"]',
)
#: The dark theme's ``linkColor`` in .streamlit/config.toml.
_DARK_LINK_COLOR = "#E79AA6"
#: Marks results saved by this copy of the module. After a reload (dashboard/reload.py) the
#: old ones are instances of classes that no longer exist, so they aren't shown again.
_LOADED = object()


# --- configuration -------------------------------------------------------------------


def _secrets_to_env() -> None:
    """Expose Streamlit secrets (Streamlit Community Cloud) as environment settings."""
    try:
        secrets = {k: st.secrets[k] for k in st.secrets}
    except Exception:  # no secrets.toml: local runs use .env / the environment instead
        return
    for key, value in secrets.items():
        if key.startswith(("JUDGE_", "GROQ_")) and isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


def package_version_mismatch(root: Path) -> tuple[str, str] | None:
    """(installed, source) versions when the imported package isn't this checkout's code.

    A deployment that reuses an old install while the repository updates would
    otherwise fail with an unexplained ImportError on the newest pages.
    """
    from llm_judge import __version__ as installed

    init = root / "src" / "llm_judge" / "__init__.py"
    try:
        match = re.search(r'^__version__ = "([^"]+)"', init.read_text(encoding="utf-8"), re.M)
    except OSError:
        return None
    if match and match.group(1) != installed:
        return installed, match.group(1)
    return None


def app_settings() -> Settings:
    _secrets_to_env()
    return Settings()


def chart_theme() -> charts.Theme:
    try:
        mode = st.context.theme.type
    except Exception:  # pragma: no cover - older Streamlit or bare mode
        mode = None
    return charts.theme_for(mode)


@st.cache_resource(show_spinner=False)
def _shared_provider(name: str, model: str, api_key: str, temperature: float) -> LLMProvider:
    """One live client per (provider, model, API key, temperature) per process.

    ``model`` and ``api_key`` only make the cache entry change with them, so a
    rotated key gets a new client. Streamlit derives the in-memory cache key
    from the arguments itself; nothing here stores or logs the key.
    """
    return build_provider(app_settings().model_copy(update={"temperature": temperature}), name)


@st.cache_resource(show_spinner=False)
def _daily_budget(limit: int) -> CallBudget:
    return CallBudget(limit, name="shared daily demo budget", window_seconds=24 * 3600)


def live_status(settings: Settings) -> tuple[bool, str]:
    """Whether a live (non-mock) judge is available, with an explanation."""
    if settings.provider == "mock":
        return False, "JUDGE_PROVIDER is set to mock."
    return configuration_status(settings.provider, settings)


def _session_budget(settings: Settings) -> CallBudget:
    if "session_budget" not in st.session_state:
        st.session_state.session_budget = CallBudget(
            settings.demo_session_calls, name="per-session demo budget"
        )
    budget: CallBudget = st.session_state.session_budget
    return budget


def demo_budgets(settings: Settings) -> tuple[CallBudget, CallBudget]:
    """This session's live-call budget and the shared daily one (public demo)."""
    return _session_budget(settings), _daily_budget(settings.demo_daily_calls)


def judge_mode() -> str:
    return str(st.session_state.get("judge_mode", "mock"))


def session_settings() -> Settings:
    """The settings with this session's choices from the Settings page applied."""
    settings = app_settings()
    overrides = {
        name: st.session_state[f"set:{name}"]
        for name in SESSION_SETTINGS
        if st.session_state.get(f"set:{name}") is not None
    }
    return settings.model_copy(update=overrides) if overrides else settings


def keep_session_settings() -> None:
    """Keep the Settings page's choices while other pages are open.

    Streamlit drops a widget's value once its page isn't shown, so without this the choices
    would be gone by the time a visitor judges anything. Writing a value back keeps it.
    """
    for name in SESSION_SETTINGS:
        key = f"set:{name}"
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def kept(key: str, default: Any = None) -> str:
    """``key`` for an input whose value should survive a visit to another page.

    Streamlit drops a page's inputs before the next page's code runs. ``keep_inputs`` copies
    them on every run, and this puts them back when the page opens again. The default goes
    in session state too, because Streamlit warns when a widget has both.
    """
    state = st.session_state
    state.setdefault("kept_inputs", set()).add(key)
    # A page that has just opened draws its inputs anew, so they need the value even when
    # session state still has it: a click right after typing can reopen the same page.
    if key not in state or state.get("page_opened"):
        value = state.get("kept_values", {}).get(key, state.get(key, default))
        if value is not None:
            state[key] = value
    return key


def keep_inputs(page: str) -> None:
    """Copy the ``kept`` inputs; call this before ``page`` runs.

    It never writes to the inputs themselves: that would be sent to the browser and replace
    text the visitor is still typing.
    """
    state = st.session_state
    values = state.setdefault("kept_values", {})
    for key in state.get("kept_inputs", ()):
        if key in state:
            values[key] = state[key]
    state.page_opened = state.get("open_page") != page
    state.open_page = page
    if state.page_opened:
        for name in [str(n) for n in state if str(n).startswith("edited:")]:
            state[f"rows:{name.removeprefix('edited:')}"] = state[name]


def forget_inputs() -> None:
    """Drop everything the visitor typed on the pages that aren't open."""
    tables = [n for n in st.session_state if str(n).startswith(("edited:", "rows:"))]
    for name in ("kept_inputs", "kept_values", *tables):
        st.session_state.pop(name, None)


def save_result(key: str, inputs: object, result: object) -> None:
    """Keep a result for this session, with the inputs it was judged from."""
    st.session_state[f"result:{key}"] = (_LOADED, inputs, result)


def saved_result(key: str, inputs: object) -> Any:
    """The saved result for exactly these inputs, or None.

    Every interaction reruns the page. Without this, naming an experiment or moving a
    switch would clear a result that took live calls to produce. A result for other inputs
    stays hidden: a verdict next to text it wasn't given would mislead.
    """
    saved = st.session_state.get(f"result:{key}")
    if saved is None or saved[0] is not _LOADED or saved[1] != inputs:
        return None
    return saved[2]


def forget_results(key: str = "") -> None:
    """Drop the saved result for ``key``, or every saved result."""
    for name in list(st.session_state):
        if str(name) == f"result:{key}" or (not key and str(name).startswith("result:")):
            del st.session_state[name]


def current_judge(*, mitigate: bool | None = None, temperature: float | None = None) -> Judge:
    """The judge for this session, with demo safeguards applied when enabled."""
    # Per-session choices from the Settings page; an explicit argument still wins.
    settings = session_settings()
    if temperature is not None:
        settings = settings.model_copy(update={"temperature": temperature})
    if mitigate is None:
        mitigate = bool(st.session_state.get("mitigate_bias", False))
    provider: LLMProvider
    if judge_mode() == "live":
        provider = _shared_provider(
            settings.provider,
            settings.groq_model,
            settings.groq_api_key or "",
            settings.temperature,
        )
        if settings.demo_mode:
            provider = QuotaProvider(
                provider, [_session_budget(settings), _daily_budget(settings.demo_daily_calls)]
            )
    else:
        provider = MockProvider()
    updates: dict[str, Any] = {"mitigate_position_bias": mitigate}
    if settings.demo_mode:
        updates.update(
            max_input_chars=settings.demo_max_input_chars,
            max_candidates=settings.demo_max_candidates,
            max_criteria=min(settings.max_criteria, 8),
        )
    return Judge(provider=provider, settings=settings.model_copy(update=updates))


def experiment_store() -> ExperimentStore:
    """Session-only store in demo mode; the configured SQLite file otherwise."""
    settings = app_settings()
    if settings.demo_mode:
        if "demo_store" not in st.session_state:
            st.session_state.demo_store = ExperimentStore(":memory:")
        store: ExperimentStore = st.session_state.demo_store
        return store
    return _local_store(settings.db_path)


@st.cache_resource(show_spinner=False)
def _local_store(path: str) -> ExperimentStore:
    return ExperimentStore(path)


def row_limit(default: int = 200) -> int:
    settings = app_settings()
    return settings.demo_max_rows if settings.demo_mode else default


# --- layout --------------------------------------------------------------------------


def render_readable_accents() -> None:
    """Lighten the accents that Streamlit writes in the primary color on the dark theme.

    White button labels need a primary color this dark, and as small text on the dark page
    it's below 4.5:1 (tests/test_theme.py). The link color is its readable neighbour. On the
    light theme the two are the same color.
    """
    if chart_theme() is charts.DARK:
        selectors = ", ".join(f".stApp {accent}" for accent in _ACCENT_TEXT)
        st.html(f"<style>{selectors} {{ color: {_DARK_LINK_COLOR}; }}</style>")


def render_sidebar() -> None:
    keep_session_settings()
    settings = app_settings()
    available, detail = live_status(settings)
    with st.sidebar:
        st.markdown("### Judge")
        options = ["live", "mock"] if available else ["mock"]
        if st.session_state.get("judge_mode") not in options:
            st.session_state.judge_mode = options[0]
        labels = {
            "live": f"Live LLM ({settings.provider})",
            "mock": "Mock (offline, not an LLM)",
        }
        st.radio(
            "Judge",
            options,
            key="judge_mode",
            format_func=labels.__getitem__,
            label_visibility="collapsed",
        )
        if not available:
            st.caption(f"Live judging unavailable: {detail}")
        st.toggle(
            "Mitigate position bias",
            key="mitigate_bias",
            help="Judge pairs in both orders and average. More reliable; twice the calls.",
        )


def render_sidebar_status() -> None:
    """Quota and demo notices, rendered after the page so the counts are current."""
    settings = app_settings()
    with st.sidebar:
        if settings.demo_mode and judge_mode() == "live":
            session = _session_budget(settings)
            daily = _daily_budget(settings.demo_daily_calls)
            st.caption(
                f"Demo quota: {session.remaining}/{session.limit} live judge calls left "
                f"this session; {daily.remaining} left today across all visitors."
            )
        if settings.demo_mode:
            st.caption("Public demo: inputs are capped and nothing you enter is stored.")


def end_page() -> NoReturn:
    """End a page early. ``st.stop()`` ends app.py too, so the sidebar's status goes first."""
    render_sidebar_status()
    st.stop()


#: Characters that mean something to Markdown or to Streamlit's additions to it. A colon next
#: to a word can start or end ":red[...]", ":smile:" or ":material/home:", whose slash needs
#: escaping too; an ampersand counts only in an entity.
_MARKDOWN = re.compile(r"[\\`*_\[\]<$~|]|(?<=\w):|:(?=[\w+-])|(?<=:material)/|&(?=#?\w+;)")
#: Characters that count only at the start of a line: lists, headings, quotes.
_LINE_MARKER = re.compile(r"^(?:(?P<sign>[-+=>#])|(?P<number>\d+)(?=[.)]))")


def plain(text: object) -> str:
    """Text from a judge, a provider or a visitor, escaped so Markdown shows it as written.

    Judges quote the outputs they grade. Rendered as Markdown, such text could draw a page
    heading, an icon, or an image that the visitor's browser fetches from another site.
    """
    lines = []
    for line in str(text).splitlines():
        escaped = _MARKDOWN.sub(r"\\\g<0>", line.strip())
        lines.append(
            _LINE_MARKER.sub(lambda m: f"{m[0]}\\" if m["number"] else f"\\{m[0]}", escaped)
        )
    return "  \n".join(lines)


def show_stop_reason(stop_reason: str | None) -> None:
    """Explain a dataset run that stopped early (e.g. an exhausted demo budget)."""
    if stop_reason:
        st.warning(
            f"{plain(stop_reason)} Pick 'Mock' in the sidebar to keep exploring.",
            icon=":material/hourglass_empty:",
        )


def render_judge_badge(metadata: dict[str, Any]) -> None:
    judge = metadata.get("judge")
    if not isinstance(judge, dict):
        return
    provider, model = judge.get("provider"), judge.get("model")
    if provider == "mock":
        st.badge("Mock judge (not an LLM)", icon=":material/science:", color="yellow")
        st.caption(MOCK_NOTICE)
    else:
        # The theme's red is the readable neighbour of the judge's ink: Streamlit's
        # "primary" badge would put 2.8:1 text on the dark theme (tests/test_theme.py).
        st.badge(f"Judged by {provider}/{model}", icon=":material/gavel:", color="red")
    if metadata.get("instructions"):
        if provider == "mock":
            st.caption("The mock judge ignores instructions; they apply to live judges only.")
        else:
            st.caption("Judged with your instructions.")


def run_safely(action: Callable[[], T]) -> T | None:
    """Run an evaluation, turning library errors into friendly messages."""
    try:
        result = action()
    except QuotaExceededError as exc:
        st.warning(f"{plain(exc)} Pick 'Mock' in the sidebar to keep exploring.")
        return None
    except ConfigurationError as exc:
        st.error(f"Configuration problem: {plain(exc)}")
        return None
    except LLMJudgeError as exc:
        st.error(f"Evaluation failed: {plain(exc)}")
        return None
    st.session_state.evaluations = int(st.session_state.get("evaluations", 0)) + 1
    return result


# --- inputs --------------------------------------------------------------------------


def criteria_picker(
    key: str, *, default: Sequence[str], reference: bool = False
) -> list[Criterion]:
    """Preset multiselect + custom criteria + per-criterion weights."""
    presets = list(REFERENCE_CRITERIA_PRESETS if reference else {}) + list(CRITERIA_PRESETS)
    chosen = st.multiselect("Criteria", presets, key=kept(f"{key}:criteria", list(default)))
    custom_raw = st.text_input(
        "Custom criteria (comma-separated)",
        key=kept(f"{key}:custom"),
        placeholder="e.g. Politeness",
    )
    names = chosen + [c.strip() for c in custom_raw.split(",") if c.strip()]
    bases: dict[str, Criterion] = {}  # by name in any case: "helpfulness" is Helpfulness
    for name in names:
        try:
            base = resolve_criterion(name)
        except ValidationError:
            st.error(
                f"'{plain(name[:40])}...' was left out: a criterion's name can have at most "
                f"{MAX_CRITERION_NAME} characters. Put longer guidance in the judge instructions."
            )
            continue
        bases.setdefault(base.name.casefold(), base)
    criteria = []
    with st.expander("Weights"):
        st.caption("Relative importance in the overall score.")
        for base in bases.values():
            weight = st.slider(
                plain(base.name), 0.5, 5.0, step=0.5, key=kept(f"{key}:w:{base.name}", 1.0)
            )
            criteria.append(Criterion(**{**base.model_dump(), "weight": weight}))
    return criteria


def rows_editor(key: str, default: list[dict[str, str]]) -> list[dict[str, Any]]:
    """An editable table whose rows survive a visit to another page.

    Session state can't hold an editor's own value, so the next visit starts from the edited
    rows. They stay out of the table until then: new data would reset the open editor.
    """
    columns = list(default[0])
    edited: list[dict[str, Any]] = st.data_editor(
        st.session_state.setdefault(f"rows:{key}", default),
        num_rows="dynamic",
        key=key,
        width="stretch",
    )
    # A table without rows would lose its columns, so an emptied one keeps a blank row.
    st.session_state[f"edited:{key}"] = [
        {column: str(row.get(column) or "") for column in columns} for row in edited
    ] or [dict.fromkeys(columns, "")]
    return edited


def candidates_from_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], list[str]]:
    """Candidates by id from an edited table, and the ids that more than one row uses.

    Rows without an output are skipped, and a row without an id gets its row number.
    """
    candidates: dict[str, str] = {}
    repeated: list[str] = []
    for number, row in enumerate(rows, start=1):
        output = str(row.get("output") or "")
        if not output.strip():
            continue
        name = str(row.get("id") or "").strip() or str(number)
        if name in candidates and name not in repeated:
            repeated.append(name)
        candidates[name] = output
    return candidates, repeated


def instructions_input(key: str) -> str | None:
    """Optional free-text guidance for the judge. Returns None when left blank."""
    settings = app_settings()
    limit = min(settings.max_instructions_chars, 1_000 if settings.demo_mode else 20_000)
    with st.expander("Judge instructions (optional)"):
        text = st.text_area(
            "Guidance for the judge",
            key=kept(f"{key}:instructions"),
            height=90,
            max_chars=limit,
            placeholder="e.g. Penalise answers that state facts without a source.",
            help=(
                "Added to the judge's prompt as evaluator guidance. It can change how "
                "outputs are scored, but not the response format."
            ),
        )
    return text.strip() or None


# --- results -------------------------------------------------------------------------


def render_warnings(warnings: Sequence[EvaluationWarning]) -> None:
    """Reliability flags, shown beside the scores (they never change them)."""
    for warning in warnings:
        title = warning.code.replace("_", " ").capitalize()
        st.warning(f"**{title}.** {plain(warning.message)}", icon=":material/flag:")


def _download(label: str, payload: Any, file_name: str, key: str) -> None:
    st.download_button(
        label,
        data=json.dumps(payload, indent=2, ensure_ascii=False),
        file_name=file_name,
        mime="application/json",
        key=key,
        on_click="ignore",  # downloading must not rerun the page and clear the results
        icon=":material/download:",
    )


#: Badge color per criterion winner: the colors of Output A and Output B in the charts.
_WINNER_BADGE = {
    Winner.A: ":blue-badge[A wins]",
    Winner.B: ":orange-badge[B wins]",
    Winner.TIE: ":gray-badge[Tie]",
}


def _order_margins(metadata: dict[str, Any]) -> list[tuple[str, float]]:
    """A minus B in each order, when position-bias mitigation judged both."""
    runs = metadata.get("runs")
    if not isinstance(runs, dict):
        return []
    margins = []
    for order, name in (("original", "In the original order"), ("swapped", "With A and B swapped")):
        run = runs.get(order)
        if not isinstance(run, dict):
            continue
        a, b = run.get("overall_score_a"), run.get("overall_score_b")
        if isinstance(a, int | float) and isinstance(b, int | float):
            margins.append((name, float(a) - float(b)))
    return margins


def render_verdict(result: JudgeResult) -> None:
    """The overall verdict, drawn on a ruling line between the two outputs."""
    verdict = {
        Winner.A: "Output A is preferred overall.",
        Winner.B: "Output B is preferred overall.",
        Winner.TIE: "The judge calls it a tie overall.",
    }[result.overall_winner]
    st.subheader(verdict)
    a, b = result.overall_score_a, result.overall_score_b
    latency = result.metadata.get("latency_seconds")
    if a is None or b is None:
        return
    margin = a - b
    tie = session_settings().tie_margin
    marks = _order_margins(result.metadata)
    st.plotly_chart(
        charts.ruling_line(
            margin,
            band=tie,
            extent=1.0,
            theme=chart_theme(),
            left_label=f"B scored {b:.2f}",
            right_label=f"A scored {a:.2f}",
            band_label=f"Tie within ±{tie:g}",
            value_label={
                Winner.A: f"A by {margin:.2f}",
                Winner.B: f"B by {-margin:.2f}",
                Winner.TIE: f"{abs(margin):.2f} apart",
            }[result.overall_winner],
            marks=marks,
        ),
        key=f"verdict:{id(result)}",
        config=charts.CHART_CONFIG,
    )
    notes = [
        f"Overall scores are weighted means on a 0-1 scale; A minus B is {margin:+.2f}, and "
        f"a difference within {tie:g} counts as a tie."
    ]
    if marks:
        notes.append(
            "The rings are the margin in each order: "
            + " and ".join(f"{value:+.2f} {name[0].lower()}{name[1:]}" for name, value in marks)
            + "."
        )
    if isinstance(latency, int | float):
        notes.append(f"Judged in {latency:g} s.")
    st.caption(" ".join(notes))


def render_pairwise(result: JudgeResult, criteria: Sequence[Criterion], key: str) -> None:
    render_judge_badge(result.metadata)
    render_verdict(result)
    if result.overall_comment:
        st.markdown(plain(result.overall_comment))
    render_warnings(result.warnings)

    st.markdown("#### By criterion")
    scales = {(c.scale_min, c.scale_max) for c in criteria}
    by_name = {c.name: c for c in criteria}
    names = [s.criterion for s in result.criteria]
    if len(scales) == 1:
        a = [s.output_a_score for s in result.criteria]
        b = [s.output_b_score for s in result.criteria]
        scale: tuple[float, float] | None = next(iter(scales))
    else:
        a = [by_name[s.criterion].normalise(s.output_a_score) for s in result.criteria]
        b = [by_name[s.criterion].normalise(s.output_b_score) for s in result.criteria]
        scale = None
    st.plotly_chart(
        charts.criterion_comparison(names, a, b, scale=scale, theme=chart_theme()),
        key=f"{key}:chart",
        config=charts.CHART_CONFIG,
    )
    for score in result.criteria:
        st.markdown(f"**{plain(score.criterion)}** {_WINNER_BADGE[score.winner]}")
        left, right = st.columns(2)
        for column, side, value, why in (
            (left, "A", score.output_a_score, score.output_a_explanation),
            (right, "B", score.output_b_score, score.output_b_explanation),
        ):
            column.markdown(f"**{side} scored {value:g}**  \n{plain(why or 'No explanation.')}")
    _download("Download JSON", result.model_dump(mode="json"), "judgment.json", f"{key}:dl")


def render_pointwise(result: PointwiseResult, key: str, criteria: Sequence[Criterion] = ()) -> None:
    """A graded output. Pass the criteria to show each score against its scale."""
    render_judge_badge(result.metadata)
    title = "Reference grading" if result.mode == "reference" else "Pointwise grading"
    st.subheader(f"{title}: {result.overall_score:.2f} overall")
    tops = {c.name: c.scale_max for c in criteria}
    columns = st.columns(max(1, len(result.criteria)))
    for column, score in zip(columns, result.criteria, strict=True):
        top = tops.get(score.criterion)
        column.metric(
            plain(score.criterion),
            f"{score.score:g} of {top:g}" if top is not None else f"{score.score:g}",
        )
    if result.feedback:
        st.info(plain(result.feedback), icon=":material/lightbulb:")
    if result.mode == "reference":
        left, right = st.columns(2)
        with left:
            st.markdown("**Missing information**")
            for item in result.missing_information or ["None found."]:
                st.markdown(f"- {plain(item)}")
        with right:
            st.markdown("**Unsupported claims (possible hallucinations)**")
            for item in result.unsupported_claims or ["None found."]:
                st.markdown(f"- {plain(item)}")
        if result.reference_metrics:
            m = result.reference_metrics
            semantic = (
                f", semantic similarity {m.semantic_similarity:.3f} ({m.embedding_model})"
                if m.semantic_similarity is not None
                else ""
            )
            st.caption(
                f"Similarity to the reference (no LLM): token F1 {m.token_f1:.3f}, "
                f"exact match {'yes' if m.exact_match else 'no'}{semantic}."
            )
    render_warnings(result.warnings)
    st.markdown("#### By criterion")
    for score in result.criteria:
        st.markdown(
            f"**{plain(score.criterion)}, {score.score:g}**  \n"
            f"{plain(score.explanation or 'No explanation.')}"
        )
    _download("Download JSON", result.model_dump(mode="json"), "grade.json", f"{key}:dl")


def render_ranking(result: RankingResult, key: str) -> None:
    render_judge_badge(result.metadata)
    first = [f"'{plain(r.candidate)}'" for r in result.leaderboard if r.rank == 1]
    if len(first) > 1:
        st.subheader(f"Leaderboard: {', '.join(first[:-1])} and {first[-1]} share first place")
    else:
        st.subheader(f"Leaderboard: {''.join(first) or '-'} ranks first")
    measure = "Win rate" if result.strategy == "round_robin" else "Overall score"
    st.plotly_chart(
        charts.ranked_bars(
            [r.candidate for r in result.leaderboard],
            [r.score for r in result.leaderboard],
            theme=chart_theme(),
            x_title=f"{measure} (0-1)",
        ),
        key=f"{key}:chart",
        config=charts.CHART_CONFIG,
    )
    st.dataframe(
        [
            {
                "rank": r.rank,
                "candidate": r.candidate,
                measure.lower(): r.score,
                "W-L-T": f"{r.wins}-{r.losses}-{r.ties}"
                if result.strategy == "round_robin"
                else "",
                "mean overall score": r.mean_overall_score,
            }
            for r in result.leaderboard
        ],
        hide_index=True,
    )
    render_warnings(result.warnings)
    _download("Download JSON", result.model_dump(mode="json"), "ranking.json", f"{key}:dl")


def render_human_agreement(report: HumanAgreementReport) -> None:
    """How a labelled run compares with its human votes, each number next to its yardstick."""
    st.markdown("#### Agreement with human labels")
    headers = ("Measure", "Result", "95% interval", "Read it against")
    st.dataframe(
        [dict(zip(headers, row, strict=True)) for row in human_agreement_rows(report)],
        hide_index=True,
    )
    for note in report.notes:
        st.caption(note)


def render_summary(summary: DatasetSummary, key: str) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows evaluated", f"{summary.succeeded}/{summary.total}")
    c2.metric("Failed", summary.failed)
    if summary.kind == "pairwise":
        c3.metric("Wins A / B / ties", f"{summary.wins_a} / {summary.wins_b} / {summary.ties}")
    elif summary.mean_overall_score is not None:
        c3.metric("Mean overall score", f"{summary.mean_overall_score:.3f}")
    if summary.mean_token_f1 is not None:
        st.caption(
            f"Mean token F1 against the reference: {summary.mean_token_f1:.3f}. Rows with "
            f"unsupported claims: {summary.rows_with_unsupported_claims}."
        )
    if summary.models:
        pairwise = summary.kind == "pairwise"
        st.markdown("#### By model")
        st.plotly_chart(
            charts.ranked_bars(
                [m.model for m in summary.models],
                [(m.win_rate if pairwise else m.mean_overall_score) or 0.0 for m in summary.models],
                theme=chart_theme(),
                x_title="Win rate (ties count half)" if pairwise else "Mean overall score (0-1)",
                hover_suffix=[f" over {m.rows} row(s)" for m in summary.models],
            ),
            key=f"{key}:models",
            config=charts.CHART_CONFIG,
        )
        st.dataframe([m.model_dump(exclude_none=True) for m in summary.models], hide_index=True)
    if summary.warning_counts:
        counts = ", ".join(f"{k.replace('_', ' ')} x{v}" for k, v in summary.warning_counts.items())
        st.caption(f"Reliability warnings: {counts}")
