"""Load the current code when the running process still holds an older version of it.

Streamlit forgets changed modules only through the file watchers of open sessions. When
Community Cloud pulls an update while nobody has the app open, no watcher sees it: the
process keeps the old ``llm_judge`` in memory, and the next visitor gets the new pages on
the old package until someone reboots the app by hand.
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


def reload_if_stale(root: Path) -> bool:
    """Forget modules imported from an older version of this checkout; True if it did.

    Only an editable install can be refreshed this way. A regular one lives in
    site-packages and needs reinstalling, which the app's own message explains.
    """
    with _lock:
        package = sys.modules.get("llm_judge")
        loaded_from = getattr(package, "__file__", None)
        init = root / "src" / "llm_judge" / "__init__.py"
        if loaded_from is None or not init.is_file():
            return False
        if Path(loaded_from).resolve() != init.resolve():
            return False
        source = re.search(r'^__version__ = "([^"]+)"', init.read_text(encoding="utf-8"), re.M)
        if source is None or source.group(1) == getattr(package, "__version__", None):
            return False
        for name in list(sys.modules):
            if name.partition(".")[0] in _PACKAGES:
                del sys.modules[name]
        importlib.invalidate_caches()
    # Cached engines and stores are instances of the classes just forgotten.
    st.cache_resource.clear()
    st.cache_data.clear()
    return True
