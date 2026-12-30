"""Theme-aware Plotly charts for the dashboard.

The colors follow the dashboard theme in ``.streamlit/config.toml``. The two
outputs a judge compares get two inks of equal weight, so neither side looks
favoured; oxblood, the theme's primary color, is kept for the judge's own
marks (the verdict on a ruling line and the band around it). The pairs were
checked with a data-viz palette validator in both modes (lightness band,
chroma floor, colorblind separation, normal-vision separation, contrast
against the page) and every check passes:

* Output A / Output B: ink blue and umber. The smallest colorblind-simulated
  difference is 18.1 in light mode and 19.6 in dark (8 is the target).
* Improvement / regression: blue and red around a neutral zero (19.9 light,
  17.3 dark).

Mark specs follow the same guidance: bars at most about 24px thick with 4px
rounded data ends, hairline solid gridlines, text in text colors (never the
series color), a legend for two or more series, and values at bar tips.
Every chart has a table view or a caption with its numbers next to it in the UI.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Import pandas fully before Plotly can look for it. Plotly finds pandas through
# sys.modules without taking the import lock, and newer Streamlit versions import
# pandas lazily in another thread. If a chart is built during that import, Plotly
# sees a half-initialised module and fails with "partially initialized module
# 'pandas' has no attribute 'Series'". A regular import waits for it to finish.
import pandas  # noqa: F401
import plotly.graph_objects as go


@dataclass(frozen=True)
class Theme:
    text_primary: str
    text_secondary: str
    grid: str
    series_a: str
    series_b: str
    positive: str
    negative: str
    neutral: str
    hover_bg: str
    #: The judge's ink (the theme's primary color): verdict marks on a ruling line.
    ruling: str
    #: The same ink, translucent: the band in which the judge withholds a verdict.
    ruling_band: str


LIGHT = Theme(
    text_primary="#140f11",
    text_secondary="#5a5456",
    grid="#dcdde0",
    series_a="#33679f",
    series_b="#a3622b",
    positive="#33679f",
    negative="#b3261e",
    neutral="#868a91",
    hover_bg="#ffffff",
    ruling="#7a1e2e",
    ruling_band="rgba(122, 30, 46, 0.13)",
)
DARK = Theme(
    text_primary="#ede8e8",
    text_secondary="#b8b0b2",
    grid="#353031",
    series_a="#6b99d3",
    series_b="#c98446",
    positive="#6b99d3",
    negative="#e0675f",
    neutral="#7d7578",
    hover_bg="#242021",
    ruling="#c74c5f",
    ruling_band="rgba(199, 76, 95, 0.24)",
)

_ROW_PX = 34  # with bargap 0.35 this keeps single bars near 22px thick
#: Longer names of criteria, candidates and rows are cut at the axis.
_LABEL_CHARS = 32
# The dashboard serves Public Sans itself (see .streamlit/config.toml), so charts
# use the same face as the text around them.
_FONT = "Public Sans, system-ui, sans-serif"
CHART_CONFIG = {"displayModeBar": False, "responsive": True}


def theme_for(mode: str | None) -> Theme:
    return DARK if mode == "dark" else LIGHT


def _layout(
    fig: go.Figure,
    theme: Theme,
    *,
    height: int,
    x_title: str = "",
    legend: bool,
    labels: Sequence[str] = (),
) -> None:
    axis = {
        "gridcolor": theme.grid,
        "gridwidth": 1,
        "zeroline": False,
        "showline": False,
        "tickfont": {"color": theme.text_secondary},
        "title": {"font": {"color": theme.text_secondary}},
    }
    fig.update_layout(
        height=height,
        # Reserve room for the longest category label: Plotly's automargin underestimates
        # some fonts and clips the first characters otherwise.
        margin={
            "l": 16 + 8 * max((len(_short(x)) for x in labels), default=0),
            "r": 48,
            "t": 36 if legend else 8,
            "b": 40,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": _FONT, "color": theme.text_secondary, "size": 13},
        barcornerradius=4,
        bargap=0.35,
        showlegend=legend,
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1.02,
            "yanchor": "bottom",
            "font": {"color": theme.text_primary},
            "traceorder": "normal",
            # Fixed entry widths: measured widths can clip the last letter when the
            # web font loads after Plotly measures the text.
            "entrywidth": 104,
            "entrywidthmode": "pixels",
        },
        hoverlabel={
            "bgcolor": theme.hover_bg,
            "bordercolor": theme.grid,
            "font": {"color": theme.text_primary, "family": _FONT},
        },
    )
    fig.update_xaxes(**axis, title_text=x_title)
    # The tick suffix keeps category labels clear of the plot edge (and never clipped).
    fig.update_yaxes(**{**axis, "showgrid": False}, automargin=False, ticksuffix="  ")


def _short(label: object) -> str:
    """A label that leaves room for the bars. The full one shows on hovering over its bar."""
    text = str(label)
    return text if len(text) <= _LABEL_CHARS else f"{text[: _LABEL_CHARS - 1].rstrip()}…"


def _categorical_y(fig: go.Figure, labels: Sequence[str]) -> None:
    """Keep category order even for ids like "1", "2" (Plotly would make them numbers)."""
    fig.update_yaxes(type="category")
    if any(_short(label) != label for label in labels):
        fig.update_yaxes(
            tickmode="array", tickvals=list(labels), ticktext=[_short(label) for label in labels]
        )


def criterion_comparison(
    criteria: Sequence[str],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    scale: tuple[float, float] | None,
    theme: Theme,
) -> go.Figure:
    """Grouped horizontal bars: Output A vs Output B on each criterion.

    ``scale`` is the shared score range. Pass ``None`` when criteria use
    different scales; the values must then already be normalised to 0-1.
    """
    names = list(reversed(criteria))  # first criterion at the top
    a, b = list(reversed(scores_a)), list(reversed(scores_b))
    fmt = "%{x:.2f}" if scale is None else "%{x:g}"
    fig = go.Figure()
    # Horizontal groups stack traces bottom-up, so add B first to put A on top of each
    # pair; the legend is reversed to read "Output A, Output B" in the same order.
    for label, values, color in (("Output B", b, theme.series_b), ("Output A", a, theme.series_a)):
        fig.add_bar(
            name=label,
            y=names,
            x=values,
            orientation="h",
            marker={"color": color},
            text=[f"{v:.2f}" if scale is None else f"{v:g}" for v in values],
            textposition="outside",
            textfont={"color": theme.text_primary},
            cliponaxis=False,
            hovertemplate=f"{label}<br>%{{y}}: {fmt}<extra></extra>",
        )
    fig.update_layout(barmode="group", bargroupgap=0.08)
    _layout(
        fig,
        theme,
        height=max(180, int(len(names) * _ROW_PX * 1.7) + 80),
        x_title="Score (share of scale, 0-1)" if scale is None else "Score",
        legend=True,
        labels=names,
    )
    _categorical_y(fig, names)
    fig.update_layout(legend_traceorder="reversed")
    low, high = scale if scale is not None else (0.0, 1.0)
    fig.update_xaxes(range=[low, high + (high - low) * 0.08])
    return fig


def ranked_bars(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    theme: Theme,
    x_title: str,
    value_range: tuple[float, float] = (0.0, 1.0),
    hover_suffix: Sequence[str] | None = None,
) -> go.Figure:
    """Single-series horizontal bars, best at the top (leaderboards, model stats).

    Equal values keep the given order from the top, as in the table under the chart.
    """
    order = sorted(range(len(values)), key=lambda i: (values[i], -i))  # drawn bottom up
    names = [labels[i] for i in order]
    vals = [values[i] for i in order]
    extra = [hover_suffix[i] for i in order] if hover_suffix else [""] * len(order)
    fig = go.Figure(
        go.Bar(
            y=names,
            x=vals,
            orientation="h",
            marker={"color": theme.series_a},
            text=[f"{v:.2f}" for v in vals],
            textposition="outside",
            textfont={"color": theme.text_primary},
            cliponaxis=False,
            customdata=extra,
            hovertemplate="%{y}: %{x:.3f}%{customdata}<extra></extra>",
        )
    )
    _layout(
        fig,
        theme,
        height=max(140, len(names) * _ROW_PX + 70),
        x_title=x_title,
        legend=False,
        labels=names,
    )
    _categorical_y(fig, names)
    low, high = value_range
    fig.update_xaxes(range=[low, high + (high - low) * 0.1])
    return fig


def delta_bars(
    row_ids: Sequence[str], deltas: Sequence[float], *, theme: Theme, limit: int = 30
) -> go.Figure:
    """Per-row change between two runs: improvements and regressions around zero.

    Only the ``limit`` largest absolute changes are drawn (the table holds all).
    """
    pairs = sorted(zip(row_ids, deltas, strict=True), key=lambda p: abs(p[1]), reverse=True)[:limit]
    pairs.sort(key=lambda p: p[1])
    fig = go.Figure()
    groups = (
        ("Improved", [p for p in pairs if p[1] > 0], theme.positive),
        ("Unchanged", [p for p in pairs if p[1] == 0], theme.neutral),
        ("Regressed", [p for p in pairs if p[1] < 0], theme.negative),
    )
    for label, items, color in groups:
        if not items:
            continue
        if label == "Unchanged":  # a zero-length bar is invisible: mark it with a dot
            fig.add_scatter(
                name=label,
                y=[p[0] for p in items],
                x=[0.0] * len(items),
                mode="markers",
                marker={"color": color, "size": 9},
                hovertemplate=f"{label}<br>%{{y}}<extra></extra>",
            )
            continue
        fig.add_bar(
            name=label,
            y=[p[0] for p in items],
            x=[p[1] for p in items],
            orientation="h",
            marker={"color": color},
            hovertemplate=f"{label}<br>%{{y}}: %{{x:+.3f}}<extra></extra>",
        )
    fig.update_layout(barmode="relative")
    _layout(
        fig,
        theme,
        height=max(160, len(pairs) * _ROW_PX + 80),
        x_title="Change in score (candidate - baseline)",
        legend=True,
        labels=[p[0] for p in pairs],
    )
    _categorical_y(fig, [p[0] for p in pairs])
    fig.update_yaxes(categoryorder="array", categoryarray=[p[0] for p in pairs])
    fig.add_vline(x=0, line_width=1, line_color=theme.text_secondary)
    return fig


def score_histogram(values: Sequence[float], *, theme: Theme, x_title: str) -> go.Figure:
    """Distribution of normalised scores (0-1) in ten equal bins."""
    fig = go.Figure(
        go.Histogram(
            x=list(values),
            xbins={"start": 0, "end": 1.0001, "size": 0.1},
            marker={"color": theme.series_a},
            hovertemplate="%{x}: %{y} row(s)<extra></extra>",
        )
    )
    _layout(fig, theme, height=240, x_title=x_title, legend=False)
    fig.update_layout(bargap=0.08)
    # Whole-number row counts only; the x origin label is dropped so the two 0s don't collide.
    counts = [0] * 10
    for v in values:
        counts[min(9, max(0, int(v * 10)))] += 1
    step = max(1, math.ceil(max(counts, default=1) / 4))
    fig.update_xaxes(range=[0, 1], tickvals=[0.2, 0.4, 0.6, 0.8, 1.0])
    fig.update_yaxes(
        title_text="Rows", showgrid=True, dtick=step, tickformat="d", ticksuffix="", automargin=True
    )
    return fig


def _run_axis(fig: go.Figure, count: int) -> None:
    """Runs along the x axis, by their number in the table. Hovering tells the name.

    Names don't fit: the runs of one experiment often share everything but the last word.
    """
    fig.update_xaxes(
        showgrid=False,
        title_text="Run number, as in the table",
        range=[0.5, count + 0.5],
        dtick=max(1, math.ceil(count / 12)),
        tick0=1,
        tickformat="d",
    )


def trend_lines(
    x_labels: Sequence[str],
    series: Sequence[tuple[str, Sequence[float | None]]],
    *,
    theme: Theme,
    y_title: str,
    value_range: tuple[float, float] = (0.0, 1.0),
) -> go.Figure:
    """One or two metrics across runs, in run order, on a single 0-1 axis.

    Colors follow the entity: the first series is Output A's (or the only
    series'), the second Output B's. Missing values leave a gap.
    """
    if not 1 <= len(series) <= 2:
        raise ValueError("trend_lines draws one or two series")
    colors = (theme.series_a, theme.series_b)
    fig = go.Figure()
    for (name, values), color in zip(series, colors, strict=False):
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(x_labels) + 1)),
                y=list(values),
                customdata=list(x_labels),
                name=name,
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"color": color, "size": 8, "line": {"color": theme.hover_bg, "width": 2}},
                connectgaps=False,
                hovertemplate=f"{name}<br>%{{customdata}}: %{{y:.3f}}<extra></extra>",
            )
        )
    _layout(fig, theme, height=280, legend=len(series) > 1)
    _run_axis(fig, len(x_labels))
    low, high = value_range
    fig.update_yaxes(
        range=[low, high],
        showgrid=True,
        title_text=y_title,
        ticksuffix="",
        automargin=True,
    )
    fig.update_layout(margin={"l": 56})
    return fig


def interval_trend(
    x_labels: Sequence[str],
    points: Sequence[tuple[float, float, float]],
    *,
    theme: Theme,
    name: str,
    y_title: str,
    number: str,
    reference: tuple[str, Sequence[float]] | None = None,
    value_range: tuple[float, float] | None = None,
) -> go.Figure:
    """One figure per run with a bar from its low to its high end: ``(value, low, high)``.

    The marks are the judge's own, so they wear its ink. ``reference`` is what each value
    should be read against, as a short neutral line. ``number`` is a d3 format such as ".0%".
    """
    x = list(range(1, len(x_labels) + 1))
    fig = go.Figure()
    if reference is not None:
        label, values = reference
        fig.add_trace(
            go.Scatter(
                x=x,
                y=list(values),
                name=label,
                mode="markers",
                marker={
                    "symbol": "line-ew",
                    "size": 26,
                    "line": {"color": theme.neutral, "width": 2},
                },
                customdata=list(x_labels),
                hovertemplate=f"{label}<br>%{{customdata}}: %{{y:{number}}}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=[value for value, _, _ in points],
            name=name,
            mode="markers",
            cliponaxis=False,
            marker={
                "symbol": "diamond",
                "size": 11,
                "color": theme.ruling,
                "line": {"color": theme.hover_bg, "width": 2},
            },
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [high - value for value, _, high in points],
                "arrayminus": [value - low for value, low, _ in points],
                "color": theme.ruling,
                "thickness": 2,
                "width": 0,
            },
            customdata=[
                [label, low, high] for label, (_, low, high) in zip(x_labels, points, strict=True)
            ],
            hovertemplate=(
                f"{name}<br>%{{customdata[0]}}: %{{y:{number}}} (%{{customdata[1]:{number}}} to "
                f"%{{customdata[2]:{number}}})<extra></extra>"
            ),
        )
    )
    _layout(fig, theme, height=280, legend=reference is not None)
    _run_axis(fig, len(x_labels))
    fig.update_yaxes(
        showgrid=True,
        title_text=y_title,
        tickformat=number,
        ticksuffix="",
        automargin=True,
        range=value_range or [0, 1.1 * max((high for _, _, high in points), default=1) or 1],
    )
    fig.update_layout(margin={"l": 56})
    if reference is not None:
        fig.update_layout(legend={"entrywidth": 220})
    return fig


def margin_histogram(
    values: Sequence[float], *, theme: Theme, x_title: str, tie_margin: float = 0.05
) -> go.Figure:
    """Distribution of pairwise score margins (A minus B, from -1 to 1) in bins of 0.1.

    The bins are centred on 0, 0.1, 0.2 and so on, alike on both sides: a lead of 0.5 is drawn
    at the same distance from the middle whoever has it, and a tie in the middle, where it is
    nobody's. The margin is a polarity, so bins are colored by side: Output A's color where A
    scored higher, on the left as everywhere else, Output B's where B did, neutral around zero.
    """
    counts = [0] * 21
    for v in values:
        # By its size first, so that a value on the edge of two bins goes the same way for
        # both outputs: away from the middle.
        steps = min(10, math.floor(min(1.0, abs(v)) * 10 + 0.5 + 1e-9))
        counts[10 + (steps if v > 0 else -steps)] += 1
    centers = [round((i - 10) / 10, 1) for i in range(21)]

    def color(center: float) -> str:
        if center > tie_margin:
            return theme.series_a
        if center < -tie_margin:
            return theme.series_b
        return theme.neutral

    def label(center: float) -> str:
        if center == 0:
            return "Tied, or within 0.05"
        lead = abs(center)
        side = "A" if center > 0 else "B"
        return f"{side} ahead by {lead - 0.05:.2f} to {min(1.0, lead + 0.05):.2f}"

    fig = go.Figure(
        go.Bar(
            x=centers,
            y=counts,
            width=0.092,
            marker={"color": [color(c) for c in centers]},
            customdata=[label(c) for c in centers],
            hovertemplate="%{customdata}: %{y} row(s)<extra></extra>",
        )
    )
    _layout(fig, theme, height=240, x_title=x_title, legend=False)
    # The tie band, drawn as on the ruling lines, so ties read the same everywhere. It is
    # labelled and edged, so it can't be taken for a bar.
    if tie_margin > 0:
        fig.add_vrect(
            x0=-tie_margin,
            x1=tie_margin,
            fillcolor=theme.ruling_band,
            line={"color": theme.ruling, "width": 1, "dash": "dot"},
            layer="below",
        )
        fig.add_annotation(
            x=0,
            y=1,
            yref="paper",
            yanchor="bottom",
            text=f"Tie band, ±{tie_margin:g}",
            showarrow=False,
            font={"color": theme.text_secondary, "size": 13},
        )
        fig.update_layout(margin={"t": 28})
    step = max(1, math.ceil(max(counts, default=1) / 4))
    fig.update_xaxes(  # half a bin beyond 1, where the bars of a lead of 1 are centred
        range=[1.05, -1.05], tickvals=[1, 0.5, 0, -0.5, -1], ticktext=["1", "0.5", "0", "0.5", "1"]
    )
    fig.update_yaxes(
        title_text="Rows", showgrid=True, dtick=step, tickformat="d", ticksuffix="", automargin=True
    )
    return fig


def nice_extent(*values: float | None, least: float = 0.05) -> float:
    """The smallest round axis half-width that holds every value with some room."""
    largest = max((abs(v) for v in values if v is not None), default=0.0) * 1.15
    for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0):
        if step >= max(largest, least):
            return step
    return math.ceil(largest)


def _signed(value: float) -> str:
    """A compact signed tick label: "-1", "-0.5", "0", "+0.25"."""
    if abs(value) < 1e-12:
        return "0"
    return f"{value:+.3f}".rstrip("0").rstrip(".")


def lead(margin: float) -> str:
    """Who leads a margin of A over B, and by how much: "A by 0.20"."""
    if abs(margin) < 0.005:
        return "0.00 apart"
    return f"{'A' if margin > 0 else 'B'} by {abs(margin):.2f}"


#: Space left and right of the ruling line, in pixels.
_RULING_SIDE = 14


def ruling_line(
    value: float,
    *,
    band: float,
    extent: float,
    theme: Theme,
    left_label: str,
    right_label: str,
    band_label: str,
    value_label: str,
    interval: tuple[float, float] | None = None,
    marks: Sequence[tuple[str, float]] = (),
    a_minus_b: bool = False,
) -> go.Figure:
    """One verdict on a number line, against the band in which no verdict is given.

    The band runs from ``-band`` to ``+band`` around zero: a pairwise margin
    inside the tie margin is a tie, and a mean change smaller than the minimum
    effect is no change. ``interval`` draws a confidence interval around
    ``value``; ``marks`` adds hollow markers with a name each (for example the
    margin in each order when position bias is mitigated). The axis runs from
    ``-extent`` to ``+extent``; anything beyond it is drawn at the edge, and
    ``value_label`` still carries the exact value.

    With ``a_minus_b``, the values are margins of output A over output B, and the line is
    mirrored: A stands on the left, as it does everywhere else, and the ticks count the
    distance from zero to either side.
    """
    if extent <= 0:
        raise ValueError("extent must be positive")
    mark_labels = [f"{name}: {lead(x) if a_minus_b else f'{x:+.3f}'}" for name, x in marks]
    if a_minus_b:
        value = -value
        interval = (-interval[1], -interval[0]) if interval is not None else None
        marks = [(name, -x) for name, x in marks]

    def clamp(x: float) -> float:
        return max(-extent, min(extent, x))

    fig = go.Figure()
    fig.add_shape(  # the line itself
        type="line",
        x0=-extent,
        x1=extent,
        y0=0,
        y1=0,
        line={"color": theme.text_secondary, "width": 1.5},
    )
    if band > 0:
        fig.add_shape(
            type="rect",
            x0=-min(band, extent),
            x1=min(band, extent),
            y0=-0.24,
            y1=0.24,
            fillcolor=theme.ruling_band,
            line_width=0,
            layer="below",
        )
    fig.add_shape(  # zero
        type="line", x0=0, x1=0, y0=-0.24, y1=0.24, line={"color": theme.text_secondary, "width": 1}
    )
    if interval is not None:
        low, high = clamp(interval[0]), clamp(interval[1])
        fig.add_shape(
            type="line", x0=low, x1=high, y0=0, y1=0, line={"color": theme.ruling, "width": 4}
        )
        for end in (low, high):
            fig.add_shape(
                type="line",
                x0=end,
                x1=end,
                y0=-0.16,
                y1=0.16,
                line={"color": theme.ruling, "width": 2},
            )
    fig.add_scatter(
        x=[clamp(value)],
        y=[0],
        mode="markers",
        marker={
            "symbol": "diamond",
            "size": 17,
            "color": theme.ruling,
            "line": {"color": theme.hover_bg, "width": 2},
        },
        cliponaxis=False,  # whole at the ends of the line too
        hovertemplate=f"{value_label}<extra></extra>",
        showlegend=False,
    )
    # Drawn over the verdict, so a mark that coincides with it still shows as a ring.
    for (_, x), mark_label in zip(marks, mark_labels, strict=True):
        fig.add_scatter(
            x=[clamp(x)],
            y=[0],
            mode="markers",
            marker={
                "symbol": "circle-open",
                "size": 14,
                "color": theme.ruling,
                "line": {"width": 2},
            },
            cliponaxis=False,
            hovertemplate=f"{mark_label}<extra></extra>",
            showlegend=False,
        )
    label = {"font": {"color": theme.text_secondary, "size": 13}, "showarrow": False}
    # Centred above its point, the label would leave the chart near an end, so there it moves
    # inwards, step by step, by the part of its half that doesn't fit in the side margin.
    place = clamp(value) / extent
    beyond = max(0.0, len(value_label) * 4.4 - _RULING_SIDE)
    fig.add_annotation(
        x=clamp(value),
        y=0.3,
        text=f"<b>{value_label}</b>",
        xshift=-math.copysign(max(0.0, abs(place) - 0.8) / 0.2 * beyond, place),
        yanchor="bottom",
        font={"color": theme.text_primary, "size": 15},
        showarrow=False,
    )
    fig.add_annotation(x=-extent, y=1.0, text=left_label, xanchor="left", yanchor="top", **label)
    fig.add_annotation(x=extent, y=1.0, text=right_label, xanchor="right", yanchor="top", **label)
    fig.add_annotation(x=0, y=-0.32, text=band_label, yanchor="top", **label)
    ticks = [-extent, -extent / 2, 0.0, extent / 2, extent]
    fig.update_layout(
        height=140,
        margin={"l": _RULING_SIDE, "r": _RULING_SIDE, "t": 4, "b": 24},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": _FONT, "color": theme.text_secondary, "size": 13},
        showlegend=False,
        hoverlabel={
            "bgcolor": theme.hover_bg,
            "bordercolor": theme.grid,
            "font": {"color": theme.text_primary, "family": _FONT},
        },
    )
    fig.update_xaxes(
        range=[-extent * 1.03, extent * 1.03],
        tickvals=ticks,
        ticktext=[f"{abs(t):g}" if a_minus_b else _signed(t) for t in ticks],
        tickfont={"color": theme.text_secondary},
        showgrid=False,
        zeroline=False,
        showline=False,
        fixedrange=True,
    )
    fig.update_yaxes(range=[-0.72, 1.0], visible=False, fixedrange=True)
    return fig
