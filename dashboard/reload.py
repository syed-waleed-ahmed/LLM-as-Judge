"""Load the current code when the running process still holds an older copy of it.

Streamlit forgets changed modules only through the file watchers of open sessions. When
Community Cloud pulls an update while nobody has the app open, no watcher sees it: the
process keeps the old modules in memory, and the next visitor gets the new pages on the
old code until someone reboots the app by hand.
"""

from __future__ import annotations

import importlib
import re
import sys
import threading
from pathlib import Path

import streamlit as st

_PACKAGES = frozenset({"llm_judge", "dashboard"})
_lock = threading.Lock()
#: Per checkout, the source files as they were before the modules in memory were imported.
_sources: dict[Path, frozenset[tuple[str, int, int]]] = {}


def _source_state(root: Path) -> frozenset[tuple[str, int, int]]:
    """Path, modification time and size of every source file. Reads no file contents."""
    state = set()
    for folder in (root / "src" / "llm_judge", root / "dashboard"):
        for file in folder.rglob("*.py"):
            try:
                stat = file.stat()
            except OSError:  # removed while an update is being written
                continue
            state.add((str(file), stat.st_mtime_ns, stat.st_size))
    return frozenset(state)


def _other_version(package: object, init: Path) -> bool:
    source = re.search(r'^__version__ = "([^"]+)"', init.read_text(encoding="utf-8"), re.M)
    return source is not None and source.group(1) != getattr(package, "__version__", None)


def _clear_caches() -> None:
    """Drop cached engines, stores and rows: they are instances of forgotten classes."""
    st.cache_resource.clear()
    st.cache_data.clear()


def reload_if_stale(root: Path) -> bool:
    """Forget modules imported from older files of this checkout; True if it did.

    Call it before importing anything from the package. The first call remembers the
    files, and later calls compare against them, so any merged change counts and not only
    a new version number.

    Only an editable install can be refreshed this way. A regular one lives in
    site-packages and needs reinstalling, which the app's own message explains.
    """
    with _lock:
        # Taken before any import below it, so a change that lands in between is seen next time.
        current = _source_state(root)
        previous = _sources.setdefault(root, current)
        package = sys.modules.get("llm_judge")
        loaded_from = getattr(package, "__file__", None)
        init = root / "src" / "llm_judge" / "__init__.py"
        if loaded_from is None or not init.is_file():
            _sources[root] = current
            # At the start of the process there is nothing to clear. Later, Streamlit's own
            # watcher forgot the modules, and what was built with them has to go as well.
            _clear_caches()
            return False
        if Path(loaded_from).resolve() != init.resolve():
            return False
        if current == previous and not _other_version(package, init):
            return False
        for name in list(sys.modules):
            # This module stays: it remembers which files the process has loaded.
            if name.partition(".")[0] in _PACKAGES and name != __name__:
                del sys.modules[name]
        importlib.invalidate_caches()
        _sources[root] = current
    _clear_caches()
    return True
