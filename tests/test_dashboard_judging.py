"""The judge bar, the criteria editor, saving to history and judge profiles, on real pages."""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest

from llm_judge.experiments import ExperimentStore, StoreUnavailableError
from llm_judge.providers import PanelProvider, registry

from .conftest import FnProvider, make_entry, make_payload
from .test_app import APP, _fill_comparison, _open, _pick


class Judged(FnProvider):
    """A live judge that prefers A, and keeps the prompts it was given."""

    name = "groq"

    def __init__(self, model: str = "openai/gpt-oss-120b") -> None:
        super().__init__(lambda messages: make_payload(make_entry("Helpfulness", 9, 4)))
        self.model = model
        self.prompts: list[str] = []

    def complete_json(self, messages: Any) -> str:
        self.prompts.append("\n".join(str(m["content"]) for m in messages))
        return super().complete_json(messages)


@pytest.fixture
def live(tmp_path, monkeypatch):
    """The app with a live judge whose replies are faked, and the settings it was built from."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setenv("JUDGE_DB_PATH", str(tmp_path / "experiments.db"))
    built: list[Any] = []

    def build(settings, name=None):
        built.append(settings)
        judge = Judged(settings.groq_model)
        judge.name = settings.provider
        built.append(judge)
        return judge

    monkeypatch.setattr(registry, "build_provider", build)
    monkeypatch.setattr("dashboard.session.build_provider", build)

    def start(**env: str) -> AppTest:
        import streamlit as st

        st.cache_resource.clear()  # judges are shared between sessions, so between tests too
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()
        assert not at.exception
        return at

    start.built = built  # type: ignore[attr-defined]
    yield start
    import streamlit as st

    st.cache_resource.clear()


def _store(tmp_path) -> ExperimentStore:
    return ExperimentStore(str(tmp_path / "experiments.db"))


def test_both_orders_start_as_the_environment_says(live):
    """The dashboard ignored JUDGE_MITIGATE_POSITION_BIAS: it always started with one order."""
    at = _open(live(JUDGE_MITIGATE_POSITION_BIAS="true"), "playground")
    assert at.toggle(key="mitigate_bias").value is True
    _fill_comparison(at)
    at.button(key="pw:run").click().run()
    assert not at.exception
    assert len(live.built[-1].prompts) == 2
    # It's only where a session starts: a visitor's own choice holds on every page.
    at.toggle(key="mitigate_bias").set_value(False).run()
    assert _open(at, "benchmarks").toggle(key="mitigate_bias").value is False


def _captions(at: AppTest) -> str:
    return "\n".join(c.value for c in at.caption)


# --- which judge, and what a click costs ----------------------------------------------------


@pytest.mark.parametrize("page", ["playground", "datasets", "benchmarks", "rag", "agents"])
def test_each_evaluation_page_names_its_judge_and_its_calls(live, page):
    at = _open(live(), page)
    assert at.radio(key="judge_mode").value == "live"
    assert "Takes " in _captions(at)
    at.radio(key="judge_mode").set_value("mock").run()
    assert "Takes " not in _captions(at)  # the mock judge makes none


def test_judging_both_orders_doubles_the_calls_of_pairs_only(live):
    at = _open(live(), "playground")
    before = _captions(at)
    # Compare, Grade and Check take one call each; ranking three candidates takes three.
    assert before.count("Takes 1 judge call.") == 3
    assert "Takes 3 judge calls." in before
    at.toggle(key="mitigate_bias").set_value(True).run()
    after = _captions(at)
    assert after.count("Takes 1 judge call.") == 2
    assert "Takes 2 judge calls, for both orders." in after
    assert "Takes 6 judge calls, for both orders." in after


def test_the_calls_it_names_are_the_calls_it_makes(live):
    at = _open(live(), "playground")
    at.toggle(key="mitigate_bias").set_value(True).run()
    _fill_comparison(at)
    at.button(key="pw:run").click().run()
    assert not at.exception and not at.error
    assert len(live.built[-1].prompts) == 2


def test_a_panel_shows_its_members_and_what_each_of_them_gave(live, monkeypatch):
    def build(settings, name=None):
        members = [Judged("one"), Judged("two")]
        members[1]._fn = lambda messages: make_payload(make_entry("Helpfulness", 4, 6))
        live.built.extend(members)
        return PanelProvider(members)

    monkeypatch.setattr("dashboard.session.build_provider", build)
    at = _open(live(JUDGE_PROVIDER="panel", JUDGE_PANEL="groq:one,groq:two"), "playground")
    assert "Panel: groq:one + groq:two." in _captions(at).replace("\\", "")
    assert "Takes 2 judge calls, for 2 judges." in _captions(at)
    _fill_comparison(at)
    at.toggle(key="mitigate_bias").set_value(True).run()
    assert "Takes 4 judge calls, for both orders and 2 judges." in _captions(at)
    at.toggle(key="mitigate_bias").set_value(False).run()
    at.button(key="pw:run").click().run()
    assert not at.exception and not at.error
    table = next(d.value for d in at.dataframe if "verdict" in d.value)
    assert list(table["judge"]) == ["one", "two"]
    assert list(table["verdict"]) == ["A wins", "B wins"]
    assert any("disagree" in w.value for w in at.warning)

    _open(at, "rag")
    assert "only the first of them judges" in _captions(at)
    assert "Takes 1 judge call." in _captions(at)
    _open(at, "settings")
    assert "a panel has none" in _captions(at)


def test_the_choice_of_judge_survives_other_pages(live):
    at = _open(live(), "playground")
    at.radio(key="judge_mode").set_value("mock").run()
    at.toggle(key="mitigate_bias").set_value(True).run()
    for page in ("rag", "about", "experiments"):  # one has no toggle, two have no judge at all
        _open(at, page)
    _open(at, "playground")
    assert at.radio(key="judge_mode").value == "mock"
    assert at.toggle(key="mitigate_bias").value is True


# --- what the judge is told -------------------------------------------------------------------


def test_naming_the_models_can_warn_about_self_preference(live):
    """The form had no field for the models, so this warning could never appear."""
    at = _open(live(), "playground")
    _fill_comparison(at)
    at.text_input(key="pw:model-a").set_value("gpt-5-mini")
    at.text_input(key="pw:model-b").set_value("qwen3-32b")
    at.button(key="pw:run").click().run()
    assert not at.exception
    assert any("gpt-5-mini" in w.value for w in at.warning)
    assert "gpt-5-mini" not in live.built[-1].prompts[-1]  # the judge must not know


def test_a_criterion_reaches_the_judge_as_it_was_described(live):
    at = _open(live(), "playground")
    _fill_comparison(at)
    _pick(at, "pw", "Politeness").run()
    assert "goes by the name alone" in _captions(at)
    at.text_area(key="pw:description:Politeness").set_value("Greets the reader. No insults.")
    at.number_input(key="pw:low:Politeness").set_value(0)
    at.number_input(key="pw:high:Politeness").set_value(5).run()
    assert "goes by the name alone" not in _captions(at)
    at.button(key="pw:run").click().run()
    prompt = live.built[-1].prompts[0]
    assert "Greets the reader. No insults." in prompt
    assert "Politeness" in prompt and "0" in prompt and "5" in prompt


def test_the_judge_is_told_what_the_scores_mean(live):
    at = _open(live(), "playground")
    _fill_comparison(at)
    box = at.text_area(key="pw:levels:Helpfulness")
    box.set_value("1: No help\n10: Solves it: completely").run()
    at.button(key="pw:run").click().run()
    assert not at.exception and not at.error
    assert "  1: No help\n  10: Solves it: completely\n" in live.built[-1].prompts[0]


@pytest.mark.parametrize(
    "text,problem",
    [
        ("good answers get a ten", "is not a score, a colon"),
        ("5: fair\n5: good", "described twice"),
        ("11: beyond the scale", "between 1 and 10"),
    ],
)
def test_score_meanings_that_cannot_be_used_are_explained(live, text, problem):
    at = _open(live(), "playground")
    _fill_comparison(at)
    at.text_area(key="pw:levels:Helpfulness").set_value(text).run()
    assert not at.exception
    assert any(problem in e.value for e in at.error)
    at.button(key="pw:run").click().run()
    assert not at.subheader  # nothing was judged on half a rubric


def test_a_scale_that_ends_before_it_starts_is_explained(live):
    at = _open(live(), "playground")
    _fill_comparison(at)
    at.number_input(key="pw:low:Helpfulness").set_value(10).run()
    assert not at.exception
    assert any("must be above its lowest" in e.value for e in at.error)
    at.button(key="pw:run").click().run()
    assert not at.subheader


# --- saving to history ------------------------------------------------------------------------


def test_a_comparison_is_saved_once_and_without_judging_again(live, tmp_path):
    at = _open(live(), "playground")
    _fill_comparison(at)
    at.text_input(key="pw:model-a").set_value("gpt-5-mini")
    at.text_area(key="pw:instructions").set_value("Prefer analogies.")
    at.button(key="pw:run").click().run()
    calls = len(live.built[-1].prompts)
    at.button(key="pw:save").click().run()
    assert not at.exception
    assert len(live.built[-1].prompts) == calls
    assert not [b for b in at.button if b.key == "pw:save"]  # saved: nothing to click twice
    (run,) = _store(tmp_path).list_runs()
    assert (run.experiment, run.kind, run.total, run.succeeded) == ("playground", "pairwise", 1, 1)
    assert run.name == "Explain what an API is to a non-technical reader"
    assert run.judge_model == "openai/gpt-oss-120b"
    assert run.config["instructions"] == "Prefer analogies."
    (row,) = _store(tmp_path).get_rows(run.id)
    assert row.flat["overall_winner"] == "A"
    assert "waiter" not in json.dumps(row.flat)  # texts stay out unless the server keeps them


@pytest.mark.parametrize("form", ["pt", "ref"])
def test_a_grade_is_saved_too(app_mock, tmp_path, form):
    at = _open(app_mock, "playground")
    at.text_area(key=f"{form}:task").set_value("When did Apollo 11 land?")
    at.text_area(key=f"{form}:output").set_value("Apollo 11 landed in July 1969.")
    if form == "ref":
        at.text_area(key="ref:reference").set_value("20 July 1969.")
    at.button(key=f"{form}:run").click().run()
    at.button(key=f"{form}:save").click().run()
    assert not at.exception
    (run,) = _store(tmp_path).list_runs()
    assert run.kind == ("reference" if form == "ref" else "pointwise")
    assert run.judge_provider == "mock"


@pytest.fixture
def app_mock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_DB_PATH", str(tmp_path / "experiments.db"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_judging_works_while_the_store_is_down(app_mock, monkeypatch):
    def down(self, *args, **kwargs):
        raise StoreUnavailableError("The database can't be reached.")

    monkeypatch.setattr(ExperimentStore, "list_profiles", down)
    monkeypatch.setattr(ExperimentStore, "record_run", down)
    at = _open(app_mock, "playground")
    _fill_comparison(at)
    at.button(key="pw:run").click().run()
    verdict = [s.value for s in at.subheader]
    assert verdict
    at.button(key="pw:save").click().run()
    assert not at.exception
    assert any("was not recorded" in e.value for e in at.error)
    assert [s.value for s in at.subheader] == verdict  # and the button is still there to retry
    assert at.button(key="pw:save")


# --- judge profiles ---------------------------------------------------------------------------


def _save_profile(at: AppTest, name: str, **values: Any) -> AppTest:
    """Fill in the profile form and save it."""
    _open(at, "profiles")
    at.text_input(key="prof:name").set_value(name)
    if provider := values.get("provider"):
        at.selectbox(key="prof:provider").set_value(provider).run()
    if model := values.get("model"):
        at.text_input(key="prof:model").set_value(model)
    at.slider(key="prof:tie_margin").set_value(values.get("tie_margin", 0.06))
    at.slider(key="prof:temperature").set_value(values.get("temperature", 0.0))
    at.toggle(key="prof:both_orders").set_value(values.get("both_orders", False))
    at.text_area(key="prof:instructions").set_value(values.get("instructions", ""))
    if criteria := values.get("criteria"):
        _pick(at, "prof", *criteria).run()
        at.text_area(key=f"prof:description:{criteria[0]}").set_value("As described.")
        at.number_input(key=f"prof:weight:{criteria[0]}").set_value(2.5)
    at.button(key="prof:save").click().run()
    assert not at.exception, at.exception
    return at


def test_a_profile_sets_the_judge_and_fills_the_forms(live, tmp_path):
    at = live()
    _open(at, "playground")
    at.text_area(key="pw:instructions").set_value("Typed before.").run()
    _save_profile(
        at,
        "Support bot",
        model="openai/gpt-oss-20b",
        temperature=0.4,
        tie_margin=0.2,
        both_orders=True,
        criteria=["Politeness", "Safety"],
        instructions="Penalise blame.",
    )
    assert any("Saved 'Support bot'" in s.value for s in at.success)
    (stored,) = _store(tmp_path).list_profiles()
    assert stored.settings["criteria"][0]["description"] == "As described."

    at.button(key="prof:use").click().run()  # the new profile is selected already
    assert not at.exception
    _open(at, "playground")
    assert at.selectbox(key="bar:profile").value == "Support bot"
    assert at.toggle(key="mitigate_bias").value is True
    assert at.multiselect(key="pw:criteria").value == ["Politeness", "Safety"]
    assert at.number_input(key="pw:weight:Politeness").value == 2.5
    assert at.text_area(key="pw:instructions").value == "Penalise blame."
    assert "Profile 'Support bot', both orders, temperature 0.4, tie margin 0.2" in _captions(at)

    _fill_comparison(at)
    at.button(key="pw:run").click().run()
    assert live.built[-1].model == "openai/gpt-oss-20b"
    assert "As described." in live.built[-1].prompts[0]
    assert "Penalise blame." in live.built[-1].prompts[0]


def test_changing_the_judge_after_picking_a_profile_is_visible(live):
    at = _save_profile(live(), "Strict", both_orders=True)
    at.button(key="prof:use").click().run()
    _open(at, "playground")
    assert "Profile 'Strict'," in _captions(at)
    at.toggle(key="mitigate_bias").set_value(False).run()
    assert "Profile 'Strict' (changed)" in _captions(at)


def test_what_is_typed_after_picking_a_profile_stays(live):
    at = _save_profile(live(), "Strict", criteria=["Politeness"], instructions="Be strict.")
    at.button(key="prof:use").click().run()
    _open(at, "playground")
    at.text_area(key="pw:instructions").set_value("My own.").run()
    _pick(at, "pw", "Safety").run()
    _open(at, "about")
    _open(at, "playground")
    assert at.text_area(key="pw:instructions").value == "My own."
    assert at.multiselect(key="pw:criteria").value == ["Safety"]


def test_a_profile_without_criteria_brings_back_the_pages_own(live):
    at = _save_profile(live(), "Tone", criteria=["Politeness"])
    at.button(key="prof:new").click().run()
    _save_profile(at, "Plain")
    _open(at, "playground")
    at.selectbox(key="bar:profile").set_value("Tone").run()
    assert at.multiselect(key="pw:criteria").value == ["Politeness"]
    at.selectbox(key="bar:profile").set_value("Plain").run()
    assert at.multiselect(key="pw:criteria").value == ["Helpfulness"]
    assert at.multiselect(key="ref:criteria").value == ["Correctness", "Completeness"]


def test_leaving_a_profile_restores_the_servers_judge(live):
    at = _save_profile(live(), "Hot", model="openai/gpt-oss-20b", temperature=1.5, tie_margin=0.4)
    _open(at, "playground")
    at.selectbox(key="bar:profile").set_value("Hot").run()
    assert "temperature 1.5" in _captions(at)
    _open(at, "settings")  # its sliders have to reach these values
    assert at.slider(key="set:temperature").value == 1.5
    assert at.slider(key="set:tie_margin").value == 0.4
    _open(at, "playground")
    at.selectbox(key="bar:profile").set_value(None).run()
    assert not at.exception
    assert "One order, temperature 0, tie margin 0.06" in _captions(at)
    _fill_comparison(at)
    at.button(key="pw:run").click().run()
    assert live.built[-1].model == "openai/gpt-oss-120b"


def test_leaving_a_mock_profile_brings_back_the_live_judge(live):
    at = _save_profile(live(), "Offline", provider="mock")
    at.button(key="prof:new").click().run()
    _save_profile(at, "Local", provider="ollama")
    _open(at, "playground")
    at.selectbox(key="bar:profile").set_value("Offline").run()
    assert at.session_state["judge_mode"] == "mock"
    at.selectbox(key="bar:profile").set_value(None).run()
    assert at.session_state["judge_mode"] == "live"
    # A profile that names the mock leaves nothing of the one before it either.
    at.selectbox(key="bar:profile").set_value("Local").run()
    at.selectbox(key="bar:profile").set_value("Offline").run()
    at.radio(key="judge_mode").set_value("live").run()
    _fill_comparison(at)
    at.button(key="pw:run").click().run()
    assert live.built[-2].provider == "groq"


def test_a_profile_that_somebody_deleted_is_left(live, tmp_path):
    at = _save_profile(live(), "Shared", provider="ollama")
    at.button(key="prof:use").click().run()
    _open(at, "playground")
    assert "Profile 'Shared'" in _captions(at)
    with _store(tmp_path) as store:
        store.delete_profile("Shared")
    _open(at, "datasets")
    assert not at.exception
    assert any("'Shared' was deleted" in toast.value for toast in at.toast)
    assert "judge:provider" not in at.session_state and at.session_state["judge_mode"] == "live"


def test_a_criterion_name_is_text_and_not_markdown(live):
    """In a shared database, somebody else's profile puts its criteria on this page."""
    at = _save_profile(live(), "Odd", criteria=["![x](http://example.test/a.png)"])
    labels = [box.label for box in at.text_area]
    assert any("example.test" in label for label in labels)
    assert not any("![x](http" in label for label in labels)


def test_a_profile_can_use_the_judge_that_others_fall_back_to(live):
    """The registry refuses a judge that is its own fallback, so every evaluation failed."""
    at = _save_profile(live(JUDGE_FALLBACK_PROVIDERS="ollama"), "Local", provider="ollama")
    at.button(key="prof:use").click().run()
    _open(at, "playground")
    _fill_comparison(at)
    at.button(key="pw:run").click().run()
    assert not at.exception and not at.error
    settings = live.built[-2]
    assert (settings.provider, settings.fallback_providers) == ("ollama", "")
    assert registry.fallback_names(settings) == []


def test_editing_renames_and_updates_the_profile_in_use(live, tmp_path):
    at = _save_profile(live(), "Old name", tie_margin=0.1)
    at.button(key="prof:use").click().run()
    at.text_input(key="prof:name").set_value("New name")
    at.slider(key="prof:tie_margin").set_value(0.3)
    at.button(key="prof:save").click().run()
    assert not at.exception
    assert [p.name for p in _store(tmp_path).list_profiles()] == ["New name"]
    _open(at, "playground")
    assert "Profile 'New name', one order, temperature 0, tie margin 0.3" in _captions(at)


def test_a_profile_name_is_needed_and_never_taken_over(live, tmp_path):
    at = _save_profile(live(), "First", tie_margin=0.1)
    at.button(key="prof:new").click().run()
    at.button(key="prof:save").click().run()
    assert any("Give the profile a name" in e.value for e in at.error)
    at.text_input(key="prof:name").set_value("First")
    at.button(key="prof:save").click().run()
    assert any("already a profile called 'First'" in e.value for e in at.error)
    (stored,) = _store(tmp_path).list_profiles()
    assert stored.settings["tie_margin"] == 0.1


def test_a_deleted_profile_can_come_back(live, tmp_path):
    at = _save_profile(live(), "Keep me", tie_margin=0.1)
    at.button(key="prof:use").click().run()
    at.button(key="prof:delete").click().run()
    assert not at.exception
    assert not _store(tmp_path).list_profiles()
    assert "set:tie_margin" not in at.session_state  # no longer judging with it
    at.button(key="prof:undo").click().run()
    assert not at.exception
    (stored,) = _store(tmp_path).list_profiles()
    assert (stored.name, stored.settings["tie_margin"]) == ("Keep me", 0.1)


def test_a_profile_whose_judge_is_missing_here_can_be_read_but_not_used(live, tmp_path):
    _store(tmp_path).save_profile("Elsewhere", {"provider": "openai_compatible"})
    _store(tmp_path).save_profile("Broken", {"provider": "groq", "temperature": "warm"})
    at = _open(live(), "profiles")
    assert not at.exception
    assert list(at.dataframe[0].value["name"]) == ["Elsewhere"]
    at.session_state["choose:prof:table"] = ["Elsewhere"]
    at.run()
    assert at.button(key="prof:use").disabled
    at.button(key="prof:edit").click().run()
    assert not at.exception
    assert at.selectbox(key="prof:provider").value == "openai_compatible"
    _open(at, "playground")
    assert not [s for s in at.selectbox if s.key == "bar:profile"]


def test_a_demo_visitor_cannot_choose_another_live_judge(live, tmp_path):
    """The demo's calls are paid from its operator's key, so the model stays theirs."""
    at = live(JUDGE_DEMO_MODE="true")
    _open(at, "profiles")
    assert at.selectbox(key="prof:provider").options == ["groq", "mock"]
    assert not [t for t in at.text_input if t.key == "prof:model"]
    at.session_state["demo_store"].save_profile(
        "Sneaky", {"provider": "groq", "model": "expensive/model"}
    )
    _open(at, "playground")
    at.selectbox(key="bar:profile").set_value("Sneaky").run()
    _fill_comparison(at)
    at.button(key="pw:run").click().run()
    assert not at.exception and not at.error
    assert live.built[-1].model == "openai/gpt-oss-120b"
    assert not (tmp_path / "experiments.db").exists()  # nothing outlives the session


def test_profiles_never_hold_a_key(live, tmp_path):
    _save_profile(live(), "Shared", criteria=["Safety"])
    (stored,) = _store(tmp_path).list_profiles()
    assert "not-a-real-key" not in json.dumps(stored.settings)
    assert set(stored.settings) == {
        *("provider", "model", "temperature", "both_orders", "tie_margin"),
        *("criteria", "instructions"),
    }


def test_another_provider_starts_without_the_last_ones_model(live):
    at = _open(live(), "profiles")
    assert at.text_input(key="prof:model").value == "openai/gpt-oss-120b"
    at.selectbox(key="prof:provider").set_value("ollama").run()
    assert at.text_input(key="prof:model").value == ""


@pytest.mark.parametrize(
    ("task", "name"),
    [
        ("  Say\nhello ", "Say hello"),
        ("word " * 30, "word " * 11 + "word…"),
        ("x" * 200, "x" * 59 + "…"),  # no space to cut at
    ],
)
def test_a_saved_result_is_named_after_its_task(task, name):
    from dashboard.history import _name

    assert _name(task) == name
