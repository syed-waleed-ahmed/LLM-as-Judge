"""Streamlit dashboard for the LLM-as-Judge platform.

Run with::

    streamlit run app.py

All evaluation logic lives in the :mod:`llm_judge` package. The dashboard is a
thin layer over it, so the UI, CLI, REST API and Python callers behave the same.
Set ``JUDGE_DEMO_MODE=true`` for a public deployment (quotas, input caps,
session-only storage); see docs/project/deployment.md.
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from dashboard.reload import reload_if_stale

ROOT = Path(__file__).resolve().parent
reload_if_stale(ROOT)  # before anything below imports the package

from dashboard.inputs import keep_inputs  # noqa: E402
from dashboard.layout import render_accessible_styles, render_sidebar_status  # noqa: E402
from dashboard.session import (  # noqa: E402
    app_settings,
    keep_judge_choices,
    package_version_mismatch,
)
from dashboard.text import plain  # noqa: E402
from llm_judge.experiments import StoreUnavailableError  # noqa: E402

st.set_page_config(page_title="LLM-as-Judge", page_icon=":material/balance:", layout="wide")

mismatch = package_version_mismatch(ROOT)
if mismatch:
    installed, source = mismatch
    st.error(
        f"The installed llm_judge package ({installed}) doesn't match this app's code "
        f'({source}), so some pages may fail. Reinstall it with `pip install -e ".[ui]"`, '
        "or reboot the app on Streamlit Community Cloud.",
        icon=":material/sync_problem:",
    )

VIEWS = "dashboard/views"
navigation = st.navigation(
    {
        "Home": [
            st.Page(
                f"{VIEWS}/overview.py", title="Overview", icon=":material/dashboard:", default=True
            ),
        ],
        "Evaluate": [
            st.Page(f"{VIEWS}/playground.py", title="Playground", icon=":material/compare:"),
            st.Page(f"{VIEWS}/datasets.py", title="Datasets", icon=":material/table:"),
            st.Page(f"{VIEWS}/benchmarks.py", title="Benchmarks", icon=":material/speed:"),
            st.Page(f"{VIEWS}/rag.py", title="RAG evaluation", icon=":material/library_books:"),
            st.Page(f"{VIEWS}/agents.py", title="Agent evaluation", icon=":material/smart_toy:"),
        ],
        "Analyze": [
            st.Page(f"{VIEWS}/experiments.py", title="Experiments", icon=":material/history:"),
            st.Page(f"{VIEWS}/compare.py", title="Compare runs", icon=":material/compare_arrows:"),
            st.Page(f"{VIEWS}/review.py", title="Review", icon=":material/rate_review:"),
            st.Page(f"{VIEWS}/analytics.py", title="Analytics", icon=":material/insights:"),
            st.Page(f"{VIEWS}/reliability.py", title="Reliability", icon=":material/verified:"),
            # Opened from a run in a table, so it has no link of its own.
            st.Page(f"{VIEWS}/run.py", title="Run", visibility="hidden"),
        ],
        "App": [
            st.Page(f"{VIEWS}/profiles.py", title="Judge profiles", icon=":material/tune:"),
            st.Page(f"{VIEWS}/settings.py", title="Settings", icon=":material/settings:"),
            st.Page(f"{VIEWS}/about.py", title="About", icon=":material/info:"),
        ],
    },
    expanded=True,  # else a note below the navigation can fold its last pages away
)
keep_inputs(navigation.url_path)
keep_judge_choices()
render_accessible_styles()
try:
    navigation.run()
except StoreUnavailableError as exc:
    st.error(
        f"{plain(exc)} Recorded runs can't be shown or saved until it is back. The Playground, "
        "RAG and agent pages still work.",
        icon=":material/cloud_off:",
    )
    st.button("Try again", icon=":material/refresh:")
except Exception:
    # Streamlit shows an error with its traceback, which names the folders of the server.
    # That is for the person who runs the app. The visitor of a demo gets a plain message,
    # and the log gets the traceback.
    if not app_settings().demo_mode:
        raise
    logging.getLogger("llm_judge.dashboard").exception("A page of the demo failed.")
    st.error(
        "This page ran into an error and can't show a result. Try again, or with other input.",
        icon=":material/error:",
    )
render_sidebar_status()  # after the page, so quota counts are current
