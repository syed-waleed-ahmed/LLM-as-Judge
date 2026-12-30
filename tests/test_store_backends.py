"""The experiment store behaves the same on SQLite and PostgreSQL (e.g. Supabase).

PostgreSQL tests run when ``JUDGE_TEST_POSTGRES_URL`` points at a server
(CI starts one as a service container); otherwise they're skipped. They drop and
recreate the store's tables, so point them at a database used only for testing.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import stat
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_judge.config import Settings
from llm_judge.datasets import (
    DatasetRunner,
    PairwiseRecord,
    PointwiseRecord,
    ReferenceRecord,
    RunReport,
)
from llm_judge.exceptions import ProviderError
from llm_judge.experiments import (
    ExperimentError,
    ExperimentStore,
    StoreUnavailableError,
    compare_runs,
    record_dataset_run,
    run_report,
)
from llm_judge.experiments.backends import MIGRATIONS
from llm_judge.experiments.store import SCHEMA_VERSION, is_postgres_url, redact_url
from llm_judge.judge import Judge
from llm_judge.providers import MockProvider

from .conftest import FnProvider, make_pointwise_payload

POSTGRES_URL = os.environ.get("JUDGE_TEST_POSTGRES_URL", "")


def _reset_postgres(url: str) -> None:
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(
            "DROP TABLE IF EXISTS "
            "reviews, judge_profiles, run_rows, runs, experiments, meta CASCADE"
        )


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "sqlite":
        s = ExperimentStore(tmp_path / "runs.db")
    else:
        if not POSTGRES_URL:
            pytest.skip("set JUDGE_TEST_POSTGRES_URL to test the PostgreSQL store")
        _reset_postgres(POSTGRES_URL)
        s = ExperimentStore(POSTGRES_URL)
    yield s
    s.close()
    if request.param == "postgres":
        # Leave the database empty, not in a test's state (for example a future
        # schema version), so the same server is usable after the tests.
        _reset_postgres(POSTGRES_URL)


def _judge(**settings) -> Judge:
    return Judge(MockProvider(), Settings(_env_file=None, provider="mock", **settings))


def _pairs(n: int = 3, prefix: str = "r") -> list[PairwiseRecord]:
    return [
        PairwiseRecord(
            id=f"{prefix}{i}",
            task_description=f"Explain topic {i}",
            output_a=f"A thorough, accurate explanation of topic {i}.",
            output_b="Short.",
            model_a="alpha",
            model_b="beta",
        )
        for i in range(n)
    ]


def _record(store, name, records=None, experiment="exp", **settings):
    judge = _judge(**settings)
    report = DatasetRunner(judge, ["Helpfulness"]).run(records or _pairs())
    return record_dataset_run(store, report, judge, experiment=experiment, name=name)


def test_backend_identity(store):
    assert store.backend in ("sqlite", "postgresql")
    assert str(store.location)


def test_experiments_are_created_once(store):
    first = store.ensure_experiment("exp", "desc")
    again = store.ensure_experiment("exp", "ignored")
    assert first.id == again.id and again.description == "desc"
    assert [e.name for e in store.list_experiments()] == ["exp"]
    with pytest.raises(ExperimentError):
        store.ensure_experiment("   ")


def test_runs_round_trip_with_rows_in_order(store):
    records = _pairs(4)
    run = _record(store, "baseline", records)
    stored = store.require_run(run.id)
    assert stored.name == "baseline" and stored.experiment == "exp"
    assert stored.total == 4 and stored.succeeded == 4 and stored.kind == "pairwise"
    assert stored.criteria == ["Helpfulness"]
    assert stored.config["prompt_version"] and stored.summary["succeeded"] == 4
    rows = store.get_rows(run.id)
    assert [r.row_id for r in rows] == [r.id for r in records]  # insertion order
    assert all(r.ok and isinstance(r.ok, bool) for r in rows)
    assert rows[0].models == {"A": "alpha", "B": "beta"}
    assert rows[0].result and rows[0].result["criteria"]
    assert isinstance(rows[0].overall_score_a, float)


def test_runs_are_found_by_every_filter(store):
    old = _record(store, "Nightly 100% check", experiment="Support bot")
    graded = _record(
        store,
        "tone_v2",
        [PointwiseRecord(id="1", task_description="Say hi", output="Hi there, how are you?")],
        experiment="Tone",
    )
    loose = store.record_run(
        RunReport(kind="pairwise", outcomes=[], total=2),
        judge_provider="groq",
        judge_model="openai/gpt-oss-120b",
        config={},
        name="half done",
        notes="stopped at the quota",
    )
    everything = [loose.id, graded.id, old.id]

    def found(**filters) -> list[str]:
        ids = [r.id for r in store.list_runs(**filters)]
        assert store.count_runs(**filters) == len(ids)
        return ids

    assert found() == found(search="  ") == everything
    assert found(kind="pointwise") == [graded.id]
    assert found(status="interrupted") == [loose.id]
    assert found(judge="groq/openai/gpt-oss-120b") == [loose.id]
    assert store.list_judges() == ["groq/openai/gpt-oss-120b", "mock/mock-heuristic-v1"]
    # Every word, in any case and any field; the wildcards of LIKE are ordinary characters.
    assert found(search="SUPPORT nightly") == [old.id]
    assert found(search="quota gpt-oss") == [loose.id]
    assert found(search="100%") == [old.id] and found(search="e_v") == [graded.id]
    assert found(search="nightly tone") == [] and found(search="\\") == []
    assert found(search=old.id) == [old.id]
    assert found(kind="pairwise", search="support") == [old.id]
    now = datetime.now(UTC)
    assert found(since=now - timedelta(minutes=5)) == everything
    assert found(since=now + timedelta(minutes=5)) == []
    # Without a timezone it is UTC, and another timezone means the same moment.
    assert found(since=(now - timedelta(minutes=5)).replace(tzinfo=None)) == everything
    assert found(since=(now - timedelta(minutes=5)).astimezone(timezone(timedelta(hours=5))))


def test_listing_counts_pagination_and_filters(store):
    ids = [_record(store, f"run {i}").id for i in range(3)]
    other = _record(store, "elsewhere", experiment="other").id
    assert [r.id for r in store.list_runs()] == [other, *reversed(ids)]  # newest first
    assert [r.id for r in store.list_runs(experiment="exp", limit=2)] == [ids[2], ids[1]]
    assert [r.id for r in store.list_runs(experiment="exp", limit=2, offset=2)] == [ids[0]]
    assert store.count_runs() == 4 and store.count_runs(experiment="exp") == 3
    stats = store.statistics()
    assert stats["experiments"] == 2 and stats["runs"] == 4 and stats["rows_evaluated"] == 12
    assert stats["runs_by_kind"] == {"pairwise": 4}
    assert stats["runs_by_status"] == {"completed": 4}
    detail = {e.name: e.runs for e in store.list_experiments()}
    assert detail == {"exp": 3, "other": 1}


def test_an_empty_id_is_no_prefix_of_the_only_run(store):
    """It matched every run, so deleting the run "" deleted the one run of a store."""
    run = _record(store, "one")
    for blank in ("", "  "):
        assert store.get_run(blank) is None
        with pytest.raises(ExperimentError, match="No run"):
            store.delete_run(blank)
    assert store.require_run(run.id).id == run.id


def test_prefix_lookup_escapes_wildcards_and_detects_ambiguity(store):
    run = _record(store, "one")
    assert store.require_run(run.id[:15]).id == run.id
    assert store.get_run(run.id[:8] + "%") is None  # "%" is literal, not a wildcard
    assert store.get_run("_" * len(run.id)) is None
    _record(store, "two")
    with pytest.raises(ExperimentError, match="ambiguous"):
        store.get_run(run.id[:4])
    with pytest.raises(ExperimentError, match="No run"):
        store.require_run("no-such-run")


def test_failed_rows_and_graded_runs(store):
    def reply(messages):
        if "explode" in messages[1]["content"]:
            raise ProviderError("upstream exploded")
        return make_pointwise_payload(("Correctness", 7), ("Completeness", 6), missing=[])

    judge = Judge(FnProvider(reply), Settings(_env_file=None, groq_api_key="k", max_retries=0))
    records = [
        ReferenceRecord(id="ok", task_description="t", output="fine", reference="ref"),
        ReferenceRecord(id="bad", task_description="t", output="explode", reference="ref"),
    ]
    report = DatasetRunner(judge).run(records)
    run = record_dataset_run(store, report, judge, experiment="exp", name="graded")
    assert store.require_run(run.id).status == "completed_with_errors"
    rows = {r.row_id: r for r in store.get_rows(run.id)}
    assert rows["bad"].ok is False and "upstream exploded" in (rows["bad"].error or "")
    assert rows["ok"].overall_score is not None and rows["ok"].result is not None


def test_comparison_and_report_work_on_every_backend(store):
    base = _record(store, "base")
    cand = _record(store, "cand")
    comparison = compare_runs(store, base.id, cand.id)
    assert comparison.matched_rows == 3 and comparison.verdict == "no_significant_change"
    text = run_report(store, cand.id, baseline_id=base.id)
    assert "## Comparison with the baseline" in text


def test_delete_removes_the_run_and_its_rows(store):
    run = _record(store, "doomed")
    keep = _record(store, "kept")
    store.delete_run(run.id)
    assert store.get_run(run.id) is None
    assert store.statistics()["rows_evaluated"] == 3
    assert store.require_run(keep.id)


def test_reopening_keeps_the_data(store, tmp_path):
    run = _record(store, "persisted")
    location = POSTGRES_URL if store.backend == "postgresql" else tmp_path / "runs.db"
    store.close()
    with ExperimentStore(location) as reopened:
        assert reopened.require_run(run.id).name == "persisted"
        assert len(reopened.get_rows(run.id)) == 3


def test_a_file_that_can_only_be_read_is_opened(tmp_path):
    path = tmp_path / "runs.db"
    with ExperimentStore(path) as store:
        run = _record(store, "kept")
    path.chmod(stat.S_IREAD)
    try:
        with ExperimentStore(path) as reopened:
            assert reopened.require_run(run.id).name == "kept"
            assert len(reopened.get_rows(run.id)) == 3
            if not os.access(path, os.W_OK):  # an administrator may write it all the same
                with pytest.raises(StoreUnavailableError, match="readonly"):
                    reopened.ensure_experiment("another")
    finally:
        path.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_a_newer_schema_is_refused(store, tmp_path):
    location = POSTGRES_URL if store.backend == "postgresql" else tmp_path / "runs.db"
    with store._tx() as db:
        db.execute(
            "UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION + 1),)
        )
    store.close()
    with pytest.raises(ExperimentError, match="newer llm-judge"):
        ExperimentStore(location)


# --- upgrading an older database -----------------------------------------------------------


def _as_version_1(store) -> None:
    """Turn a store's database into the one that version 2.6 of the package made."""
    with store._tx() as db:
        for statement in (
            "DROP TABLE reviews",
            "DROP TABLE judge_profiles",
            "ALTER TABLE run_rows DROP COLUMN inputs",
            "UPDATE meta SET value = '1' WHERE key = 'schema_version'",
        ):
            db.execute(statement)


def _reopen(store, tmp_path) -> ExperimentStore:
    store.close()
    return ExperimentStore(POSTGRES_URL if store.backend == "postgresql" else tmp_path / "runs.db")


def test_an_older_database_is_upgraded_with_its_data(store, tmp_path):
    run = _record(store, "old")
    before = (store.require_run(run.id), store.get_rows(run.id))
    _as_version_1(store)
    with _reopen(store, tmp_path) as upgraded:
        assert (upgraded.require_run(run.id), upgraded.get_rows(run.id)) == before
        assert {row.inputs for row in before[1]} == {None}
        # What came with version 2 works on the old run and on new ones.
        upgraded.save_review(run.id, "r0", verdict="A")
        upgraded.save_profile("strict", {"tie_margin": 0.1})
        assert upgraded.get_rows(_record(upgraded, "new", store_inputs=True).id)[0].inputs
        with upgraded._tx() as db:
            assert upgraded._schema_version(db) == SCHEMA_VERSION
    copies = [f for f in tmp_path.iterdir() if ".bak" in f.name]
    if store.backend == "postgresql":
        assert not copies
        return
    # The SQLite file was copied first, as it was.
    assert [c.name for c in copies] == ["runs.db.v1.bak"]
    with contextlib.closing(sqlite3.connect(copies[0])) as old:
        assert old.execute("SELECT value FROM meta").fetchone() == ("1",)
        assert old.execute("SELECT COUNT(*) FROM run_rows").fetchone() == (3,)
        assert not old.execute("SELECT * FROM sqlite_master WHERE name = 'reviews'").fetchall()


def test_a_second_upgrade_makes_a_copy_of_its_own(tmp_path):
    """Somebody went back to the old version and its copy, and recorded more there."""
    path = tmp_path / "runs.db"
    counts = []
    for name in ("first", "second"):
        with ExperimentStore(path) as store:
            _record(store, name)
            _as_version_1(store)
        ExperimentStore(path).close()
    for copy in ("runs.db.v1.bak", "runs.db.v1-2.bak"):
        with contextlib.closing(sqlite3.connect(tmp_path / copy)) as old:
            counts.append(old.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
    assert counts == [1, 2]
    assert not list(tmp_path.glob("*.part"))


def test_the_search_ignores_case_beyond_ascii(store):
    run = _record(store, "ÜBER Alles")
    assert [r.id for r in store.list_runs(search="über alles")] == [run.id]


@pytest.mark.parametrize("day,found", [(datetime.min, 1), (datetime.max, 0)])
def test_the_first_and_last_day_of_the_calendar_are_dates_too(store, day, found):
    _record(store, "run")
    zone = timezone(timedelta(hours=14 if day == datetime.min else -14))
    assert store.count_runs(since=day.replace(tzinfo=zone)) == found


def test_a_new_database_needs_no_copy(tmp_path):
    for _ in range(2):
        ExperimentStore(tmp_path / "runs.db").close()
    ExperimentStore(":memory:").close()
    assert not list(tmp_path.glob("*.bak"))


def test_an_upgrade_that_fails_changes_nothing(store, tmp_path, monkeypatch):
    run = _record(store, "old")
    _as_version_1(store)
    broken = {2: (*MIGRATIONS[2], "INSERT INTO no_such_table VALUES (1)")}
    with monkeypatch.context() as patch:
        patch.setattr("llm_judge.experiments.store.MIGRATIONS", broken)
        with pytest.raises(Exception, match="no_such_table"):
            _reopen(store, tmp_path)
    with _reopen(store, tmp_path) as upgraded:  # from version 1 again, not from halfway
        assert len(upgraded.get_rows(run.id)) == 3
        upgraded.save_profile("p", {})


def test_two_programs_can_upgrade_the_same_database(store, tmp_path):
    run = _record(store, "old")
    _as_version_1(store)
    store.close()
    location = POSTGRES_URL if store.backend == "postgresql" else tmp_path / "runs.db"
    ready = threading.Barrier(4)

    def open_it(_: int) -> int:
        ready.wait()
        with ExperimentStore(location) as opened:
            return len(opened.get_rows(run.id))

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(open_it, range(4))) == [3] * 4


def test_an_upgrade_does_not_start_without_its_copy(tmp_path):
    with ExperimentStore(tmp_path / "runs.db") as store:
        run = _record(store, "old")
        _as_version_1(store)
    with pytest.MonkeyPatch.context() as patch:

        def full(*_args, **_kwargs):
            raise sqlite3.OperationalError("disk is full")

        real = sqlite3.connect
        patch.setattr(
            "llm_judge.experiments.backends.sqlite3.connect",
            lambda path, **kw: full() if str(path).endswith(".part") else real(path, **kw),
        )
        with pytest.raises(ExperimentError, match="Could not back up"):
            ExperimentStore(tmp_path / "runs.db")
    assert [f.name for f in tmp_path.iterdir()] == ["runs.db"]
    with contextlib.closing(sqlite3.connect(tmp_path / "runs.db")) as untouched:
        assert untouched.execute("SELECT value FROM meta").fetchone() == ("1",)
    with ExperimentStore(tmp_path / "runs.db") as store:
        assert store.require_run(run.id)


# --- judged texts, reviews and profiles -------------------------------------------------------


def test_the_judged_texts_are_stored_only_on_request(store):
    without = store.get_rows(_record(store, "default").id)
    assert {row.inputs for row in without} == {None}
    row = store.get_rows(_record(store, "opted in", store_inputs=True).id)[1]
    assert row.inputs == {
        "task_description": "Explain topic 1",
        "output_a": "A thorough, accurate explanation of topic 1.",
        "output_b": "Short.",
    }


def test_reviews_are_stored_per_row_and_reviewer(store):
    run = _record(store, "reviewed")
    store.save_review(run.id[:15], "r0", verdict="B", source="flagged", reasons=["close_call"])
    store.save_review(run.id, "r0", verdict="tie", reviewer=" Sam ", comment=" Both fine. ")
    store.save_review(run.id, "r0", verdict="A", source="random")  # the same person again
    mine, sams = store.list_reviews(run.id)
    assert (mine.verdict, mine.source, mine.reasons, mine.reviewer) == ("A", "random", [], "")
    assert (sams.verdict, sams.reviewer, sams.comment) == ("tie", "Sam", "Both fine.")
    assert len(store.list_reviews()) == 2
    store.delete_review(run.id, "r0", reviewer="Sam")
    assert [r.reviewer for r in store.list_reviews()] == [""]
    store.delete_run(run.id)
    assert store.list_reviews() == []


def test_a_review_has_to_fit_its_row(store):
    run = _record(store, "pairs")
    judge = Judge(
        FnProvider(lambda _: make_pointwise_payload(("Helpfulness", 7))), _judge().settings
    )
    graded_rows = [PointwiseRecord(id="g", task_description="t", output="o")]
    graded = record_dataset_run(
        store, DatasetRunner(judge, ["Helpfulness"]).run(graded_rows), judge, name="graded"
    )
    assert store.save_review(graded.id, "g", score=0.5).score == 0.5
    for run_id, row_id, answer, problem in (
        (run.id, "r0", {"score": 0.5}, "verdict"),
        (graded.id, "g", {"verdict": "A"}, "score"),
        (graded.id, "g", {}, "either"),
        (graded.id, "g", {"score": 7}, "less than or equal to 1"),
        (run.id, "nope", {"verdict": "A"}, "no row 'nope'"),
        ("nope", "r0", {"verdict": "A"}, "No run"),
    ):
        with pytest.raises(ExperimentError, match=problem):
            store.save_review(run_id, row_id, **answer)


def test_profiles_are_saved_replaced_and_deleted(store):
    store.save_profile(" strict ", {"tie_margin": 0.1, "criteria": ["Accuracy"]})
    store.save_profile("lenient", {})
    store.save_profile("strict", {"tie_margin": 0.02})
    lenient, strict = store.list_profiles()
    assert (lenient.name, strict.name) == ("lenient", "strict")
    assert strict.settings == {"tie_margin": 0.02} and strict.updated_at >= strict.created_at
    store.delete_profile("strict")
    assert [p.name for p in store.list_profiles()] == ["lenient"]
    with pytest.raises(ExperimentError, match="non-empty"):
        store.save_profile("  ", {})


# --- connection URLs ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "postgresql://user:secret@db.example.org:5432/app",
            "postgresql://user:***@db.example.org:5432/app",
        ),
        ("postgres://user:p%40ss@host/db", "postgres://user:***@host/db"),
        ("postgresql://user@host/db", "postgresql://user@host/db"),
        ("postgresql://host/db", "postgresql://host/db"),
        ("postgresql://host:5432/db", "postgresql://host:5432/db"),
        # The query can hold passwords too.
        (
            "postgresql://host/db?user=u&password=secret&sslmode=require",
            "postgresql://host/db?user=u&password=***&sslmode=require",
        ),
        (
            "postgresql://u@host/db?sslkey=k&sslpassword=secret",
            "postgresql://u@host/db?sslkey=k&sslpassword=***",
        ),
        # Special characters that should have been percent-encoded.
        ("postgresql://user:p/a?s#s@w@host/db", "postgresql://user:***@host/db"),
        ("postgresql://user:p[ss@host/db", "postgresql://user:***@host/db"),
        # Several hosts, and an IPv6 address.
        ("postgresql://user:pw@h1:5432,h2:5433/db", "postgresql://user:***@h1:5432,h2:5433/db"),
        ("postgresql://user:pw@[::1]:5432/db", "postgresql://user:***@[::1]:5432/db"),
    ],
)
def test_passwords_are_redacted(url, expected):
    assert redact_url(url) == expected


def test_backend_detection():
    assert is_postgres_url("postgresql://h/db") and is_postgres_url("postgres://h/db")
    assert not is_postgres_url(".llm_judge/experiments.db") and not is_postgres_url(":memory:")
    assert not is_postgres_url(Path("postgresql://h/db"))  # a path object is a path


def test_an_unusable_sqlite_location_is_a_library_error(tmp_path):
    not_a_database = tmp_path / "notes.txt"
    not_a_database.write_text("These are notes, not a database. " * 40, encoding="utf-8")
    for location in (not_a_database, tmp_path, not_a_database / "runs.db"):
        with pytest.raises(ExperimentError, match="Could not open the experiment store"):
            ExperimentStore(location)


def test_an_unreachable_server_fails_without_leaking_the_password():
    pytest.importorskip("psycopg")
    url = "postgresql://user:topsecret@127.0.0.1:1/db?connect_timeout=2"
    with pytest.raises(ExperimentError) as info:
        ExperimentStore(url)
    message = str(info.value)
    assert "topsecret" not in message and "***" in message


# --- a database that goes away ------------------------------------------------------------


@pytest.fixture
def fake_psycopg(monkeypatch):
    """A psycopg whose server can drop its connections, so this needs no database."""

    class OperationalError(Exception):
        pass

    class Connection:
        def __init__(self):
            self.dropped = False

        def execute(self, sql, params=()):
            if self.dropped:
                raise OperationalError("the connection is lost")
            server.statements.append(sql)
            rows = [{"value": str(SCHEMA_VERSION), "n": 7}] if sql.startswith("SELECT") else []
            return SimpleNamespace(fetchall=lambda: rows, description=sql.startswith("SELECT"))

        @contextmanager
        def transaction(self):
            self.execute("BEGIN")
            yield

        def close(self):
            self.dropped = True

    def connect(url, **options):
        server.urls.append(url)
        server.options = options
        if server.down:
            raise OperationalError("connection refused")
        server.connections.append(Connection())
        return server.connections[-1]

    server = SimpleNamespace(connections=[], statements=[], options={}, down=False, urls=[])
    module = types.ModuleType("psycopg")
    module.Error = module.OperationalError = OperationalError
    module.InterfaceError = type("InterfaceError", (Exception,), {})
    module.connect = connect
    rows = types.ModuleType("psycopg.rows")
    rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", module)
    monkeypatch.setitem(sys.modules, "psycopg.rows", rows)
    return server


def test_a_connection_that_was_dropped_while_idle_is_replaced(fake_psycopg):
    """Without this, one pause of the database broke every request until a restart."""
    store = ExperimentStore("postgresql://u:secret@db/x")
    assert fake_psycopg.options["connect_timeout"] == 10
    fake_psycopg.connections[-1].dropped = True
    assert store.count_runs() == 7
    assert len(fake_psycopg.connections) == 2


def test_a_connection_lost_halfway_is_reported_and_never_repeated(fake_psycopg):
    store = ExperimentStore("postgresql://u:secret@db/x")
    with pytest.raises(StoreUnavailableError), store._tx() as db:
        db.execute("INSERT INTO first")
        fake_psycopg.connections[-1].dropped = True
        db.execute("INSERT INTO second")
    assert fake_psycopg.statements.count("INSERT INTO first") == 1
    assert store.count_runs() == 7  # and the next request works


def test_a_database_that_is_down_is_unavailable_and_keeps_its_password(fake_psycopg):
    store = ExperimentStore("postgresql://u:secret@db/x?connect_timeout=3")
    assert "connect_timeout" not in fake_psycopg.options  # the URL's own value holds
    fake_psycopg.connections[-1].dropped = True
    fake_psycopg.down = True
    with pytest.raises(StoreUnavailableError) as exc:
        store.count_runs()
    assert "secret" not in str(exc.value)
    fake_psycopg.down = False
    assert store.count_runs() == 7


@pytest.mark.parametrize(
    "location",
    [
        "postgresql+psycopg://user:topsecret@db.example.org:5432/app",
        "postgres+psycopg2://user:topsecret@db.example.org:5432/app",
        '"postgresql://user:topsecret@db.example.org:5432/app"',
        "'postgres://user:topsecret@db.example.org:5432/app'",
        "POSTGRESQL://user:topsecret@db.example.org:5432/app",
        "  postgresql://user:topsecret@db.example.org:5432/app\n",
    ],
)
def test_every_spelling_of_a_postgres_url_reaches_postgres(fake_psycopg, location):
    """Each of these was opened as a SQLite path, with the password in the error."""
    store = ExperimentStore(location)
    assert store.backend == "postgresql" and is_postgres_url(location)
    assert fake_psycopg.urls == ["postgresql://user:topsecret@db.example.org:5432/app"]
    assert store.location == "postgresql://user:***@db.example.org:5432/app"
    assert "topsecret" not in redact_url(location)


@pytest.mark.parametrize(
    "location",
    [
        "mysql://user:topsecret@db.example.org/app",
        "sqlite:///runs.db?key=topsecret",
        "postgres:user:topsecret@db.example.org/app",
        "postgresql+psycopg:user:topsecret@db.example.org/app",
        "host=db.example.org port=5432 dbname=app user=judge password=topsecret",
        "dbname=app password=topsecret",
        "sslmode=require host=db.example.org password='top secret topsecret'",
        "password=topsecret",
        "user:topsecret@db.example.org:5432/app",
    ],
)
def test_a_connection_in_another_form_is_refused_without_its_password(
    tmp_path, monkeypatch, location
):
    """One of them made a database file that had the password in its name."""
    monkeypatch.chdir(tmp_path)
    assert not is_postgres_url(location)
    with pytest.raises(ExperimentError, match="postgresql://") as info:
        ExperimentStore(location)
    assert "topsecret" not in str(info.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("location", ["", "  ", '""', "\n"])
def test_a_blank_location_is_refused(tmp_path, monkeypatch, location):
    """SQLite takes an empty name for a private database that is gone when it closes."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ExperimentError, match="needs a location"):
        ExperimentStore(location)


def test_a_path_is_still_a_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "name@work" / "host=local"
    for location in (folder / "runs.db", str(folder / "other.db"), "runs.db", Path("more.db")):
        with ExperimentStore(location) as store:
            assert store.backend == "sqlite" and store.location == str(location)
    assert (folder / "runs.db").is_file() and (tmp_path / "runs.db").is_file()


def test_a_locked_sqlite_file_is_unavailable(tmp_path):
    path = tmp_path / "runs.db"
    with ExperimentStore(path) as store:
        store._backend._conn.execute("PRAGMA busy_timeout = 1")
        other = sqlite3.connect(path)
        other.execute("BEGIN EXCLUSIVE")
        with pytest.raises(StoreUnavailableError, match="locked"):
            store.count_runs()
        other.rollback()
        other.close()
        assert store.count_runs() == 0


@pytest.mark.skipif(not POSTGRES_URL, reason="needs JUDGE_TEST_POSTGRES_URL")
def test_postgres_recovers_after_the_server_ends_the_session():
    import psycopg

    def end_session(store):
        pid = store._backend.execute("SELECT pg_backend_pid() AS pid")[0]["pid"]
        with psycopg.connect(POSTGRES_URL, autocommit=True) as admin:
            admin.execute("SELECT pg_terminate_backend(%s)", (pid,))

    _reset_postgres(POSTGRES_URL)
    try:
        with ExperimentStore(POSTGRES_URL) as store:
            run = _record(store, "before")
            end_session(store)
            assert store.require_run(run.id).name == "before"
            with pytest.raises(StoreUnavailableError), store._tx() as db:
                db.execute("DELETE FROM run_rows")
                end_session(store)
                db.execute("DELETE FROM runs")
            assert store.count_rows(run.id) == 3  # the half-finished delete was rolled back
    finally:
        _reset_postgres(POSTGRES_URL)


def test_rows_are_read_a_page_at_a_time(store):
    run = _record(store, "paged", _pairs(5))
    assert store.count_rows(run.id) == 5
    assert [r.row_id for r in store.get_rows(run.id, limit=2, offset=1)] == ["r1", "r2"]
    assert [r.row_id for r in store.get_rows(run.id, limit=9, offset=4)] == ["r4"]
    assert len(store.get_rows(run.id)) == 5
