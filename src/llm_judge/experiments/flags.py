"""Which stored rows deserve a person's attention, and why."""

from __future__ import annotations

from ..config import Settings
from .store import RunInfo, StoredRow

#: A pairwise margin this close to the tie margin would give another verdict after a small
#: change of the scores: half a point on one criterion with a 0-10 scale moves it by 0.05.
CLOSE_CALL_WIDTH = 0.05
#: The verdict changed with the order of the outputs: the judge contradicted itself.
_FIRST = "position_inconsistent"
CLOSE_CALL = "close_call"
#: Warnings about the set-up of a run. Every row has them, so they single out no row.
_ABOUT_THE_RUN = frozenset({"criterion_needs_reference"})


def run_tie_margin(run: RunInfo) -> float:
    """The tie margin that a run was judged with."""
    default = Settings.model_fields["tie_margin"].default
    return float(run.config.get("settings", {}).get("tie_margin", default))


def row_flags(row: StoredRow, *, tie_margin: float) -> list[str]:
    """Why a judged row is worth a look, the strongest reason first.

    These are the codes of the result's warnings, and ``close_call`` for a pairwise margin
    near the tie margin. A row that failed has none: there is no verdict to doubt. A warning
    about the criteria of the run is none either.
    """
    if not row.ok or row.result is None:
        return []
    codes = [str(w.get("code")) for w in row.result.get("warnings") or []]
    codes = [code for code in codes if code not in _ABOUT_THE_RUN]
    flags = [code for code in dict.fromkeys(codes) if code == _FIRST]
    a, b = row.overall_score_a, row.overall_score_b
    if a is not None and b is not None:
        distance = abs(abs(a - b) - tie_margin)
        if distance <= CLOSE_CALL_WIDTH + 1e-9:
            flags.append(CLOSE_CALL)
    return flags + [code for code in dict.fromkeys(codes) if code != _FIRST]
