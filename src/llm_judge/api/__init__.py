"""REST API for LLM-as-Judge (FastAPI). Install with ``pip install "llm-as-judge-platform[api]"``.

Start a local server with ``llm-judge serve`` and open http://127.0.0.1:8000/docs.
"""

from __future__ import annotations

try:
    from .app import create_app
except ImportError as exc:  # pragma: no cover - depends on the installed extras
    raise ImportError(
        "The REST API needs FastAPI and Uvicorn: pip install 'llm-as-judge-platform[api]'"
    ) from exc

# ``llm_judge.api.jobs`` is where the queue lived before 2.7.0. Loaded here, it is still there
# for code that imports only this package and then reads ``llm_judge.api.jobs``.
from . import jobs as jobs  # noqa: E402

__all__ = ["create_app"]
