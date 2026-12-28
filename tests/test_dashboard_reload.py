"""The dashboard notices code that changed under a running process."""

from __future__ import annotations

import os
import sys
from types import ModuleType

import streamlit as st

from dashboard.reload import reload_if_stale
from dashboard.session import package_version_mismatch
from llm_judge import __version__


def test_dashboard_detects_a_stale_package_install(tmp_path):
    """A deployment that kept an old llm_judge install now explains itself."""

    init = tmp_path / "src" / "llm_judge" / "__init__.py"
    init.parent.mkdir(parents=True)
    init.write_text(f'__version__ = "{__version__}"\n', encoding="utf-8")
    assert package_version_mismatch(tmp_path) is None
    init.write_text('__version__ = "99.0.0"\n', encoding="utf-8")
    assert package_version_mismatch(tmp_path) == (__version__, "99.0.0")
    assert package_version_mismatch(tmp_path / "missing") is None  # no checkout: no check


def test_dashboard_reloads_a_package_the_process_holds_from_an_older_version(tmp_path, monkeypatch):
    """An update pulled while no session was open reaches the next visitor without a reboot."""

    init = tmp_path / "src" / "llm_judge" / "__init__.py"
    init.parent.mkdir(parents=True)
    init.write_text('__version__ = "2.0.0"\n', encoding="utf-8")

    def hold(version: str, file: object) -> None:
        for name in [n for n in sys.modules if n.partition(".")[0] in {"llm_judge", "dashboard"}]:
            monkeypatch.delitem(sys.modules, name)
        package = ModuleType("llm_judge")
        package.__file__, package.__version__ = str(file), version  # type: ignore[attr-defined]
        for name, module in {
            "llm_judge": package,
            "llm_judge.engine": ModuleType("llm_judge.engine"),
            "dashboard.session": ModuleType("dashboard.session"),
        }.items():
            monkeypatch.setitem(sys.modules, name, module)

    hold("2.0.0", init)
    assert reload_if_stale(tmp_path) is False  # current: nothing to do
    assert "llm_judge.engine" in sys.modules

    hold("1.0.0", tmp_path / "site-packages" / "llm_judge" / "__init__.py")
    assert reload_if_stale(tmp_path) is False  # a regular install needs reinstalling
    assert "llm_judge.engine" in sys.modules

    hold("1.0.0", init)
    assert reload_if_stale(tmp_path) is True
    assert not {"llm_judge", "llm_judge.engine", "dashboard.session"} & set(sys.modules)


def test_dashboard_reloads_changed_code_that_kept_its_version(tmp_path, monkeypatch):
    """A merge without a release must reach the running process too.

    The live demo's Datasets page failed with "cannot import name 'render_human_agreement'
    from 'dashboard.common'": the page was new, and the module in memory was not.
    """

    init = tmp_path / "src" / "llm_judge" / "__init__.py"
    module = tmp_path / "dashboard" / "session.py"
    for file in (init, module):
        file.parent.mkdir(parents=True)
    init.write_text('__version__ = "2.0.0"\n', encoding="utf-8")
    module.write_text("OLD = 1\n", encoding="utf-8")

    def hold() -> None:
        for name in [n for n in sys.modules if n.partition(".")[0] in {"llm_judge", "dashboard"}]:
            monkeypatch.delitem(sys.modules, name)
        package = ModuleType("llm_judge")
        package.__file__, package.__version__ = str(init), "2.0.0"  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "llm_judge", package)
        monkeypatch.setitem(sys.modules, "dashboard.session", ModuleType("dashboard.session"))

    for name in [n for n in sys.modules if n.partition(".")[0] in {"llm_judge", "dashboard"}]:
        monkeypatch.delitem(sys.modules, name)
    assert reload_if_stale(tmp_path) is False  # process start: nothing imported yet

    hold()
    assert reload_if_stale(tmp_path) is False  # unchanged files
    assert "dashboard.session" in sys.modules

    module.write_text("NEW = 1\n", encoding="utf-8")  # same length, so only the time differs
    later = module.stat().st_mtime_ns + 1_000_000_000
    os.utime(module, ns=(later, later))
    assert reload_if_stale(tmp_path) is True
    assert not {"llm_judge", "dashboard.session"} & set(sys.modules)

    hold()
    assert reload_if_stale(tmp_path) is False  # the new code is the current one now

    (module.parent / "extra.py").write_text("", encoding="utf-8")  # an added file counts too
    assert reload_if_stale(tmp_path) is True


def test_nothing_built_with_forgotten_modules_stays_cached(tmp_path, monkeypatch):
    """Streamlit's own file watcher can forget the package before this code looks.

    The cached store then belonged to the old classes, and pages failed with "Can't pickle
    StoredRow: it's not the same object".
    """
    init = tmp_path / "src" / "llm_judge" / "__init__.py"
    init.parent.mkdir(parents=True)
    init.write_text('__version__ = "2.0.0"\n', encoding="utf-8")
    cleared = []
    monkeypatch.setattr(st.cache_resource, "clear", lambda: cleared.append("resource"))
    monkeypatch.setattr(st.cache_data, "clear", lambda: cleared.append("data"))

    package = ModuleType("llm_judge")
    package.__file__, package.__version__ = str(init), "2.0.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llm_judge", package)
    reload_if_stale(tmp_path)
    assert cleared == []  # nothing changed

    monkeypatch.delitem(sys.modules, "llm_judge")
    reload_if_stale(tmp_path)
    assert cleared == ["resource", "data"]
