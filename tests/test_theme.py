"""The dashboard theme: fonts served by the app, readable colors, charts in step with the theme.

The theme lives in ``.streamlit/config.toml`` and the chart colors in
``dashboard/charts.py``. These tests compute WCAG 2 contrast for every color
pair a visitor reads, so a palette change can't quietly drop below the floor.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
THEME = CONFIG["theme"]
MODES = ("light", "dark")


def _luminance(color: str) -> float:
    value = color.lstrip("#")
    channels = [int(value[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _blend(color: str, surface: str, alpha: float) -> str:
    """``color`` drawn at ``alpha`` opacity over ``surface``, as an opaque hex color."""
    top, bottom = color.lstrip("#"), surface.lstrip("#")
    mixed = (
        round(int(top[i : i + 2], 16) * alpha + int(bottom[i : i + 2], 16) * (1 - alpha))
        for i in (0, 2, 4)
    )
    return "#" + "".join(f"{v:02x}" for v in mixed)


def contrast(first: str, second: str) -> float:
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_contrast_matches_known_values():
    assert contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


def test_fonts_are_served_by_the_app():
    assert CONFIG["server"]["enableStaticServing"] is True
    faces = THEME["fontFaces"]
    assert faces, "the theme names its fonts"
    for face in faces:
        url = face["url"]
        assert url.startswith("app/static/"), f"{url} must be served by the app itself"
        assert (ROOT / "static" / url.removeprefix("app/static/")).is_file(), url
    families = {face["family"] for face in faces}
    for key in ("font", "headingFont"):
        assert THEME[key].split(",")[0].strip() in families


def test_font_licenses_ship_with_the_fonts():
    fonts = ROOT / "static" / "fonts"
    assert sorted(p.name for p in fonts.glob("OFL-*.txt")) == [
        "OFL-PublicSans.txt",
        "OFL-ZillaSlab.txt",
    ]


@pytest.mark.parametrize("mode", MODES)
def test_text_and_controls_are_readable(mode):
    colors = THEME[mode]
    sidebar = colors["sidebar"]["backgroundColor"]
    surfaces = (colors["backgroundColor"], colors["secondaryBackgroundColor"], sidebar)
    for surface in surfaces:
        assert contrast(colors["textColor"], surface) >= 7, surface
        assert contrast(colors["linkColor"], surface) >= 4.5, surface
        # Captions are the text color at 60% opacity.
        assert contrast(_blend(colors["textColor"], surface, 0.6), surface) >= 4.5, surface
    # Control borders and the primary color (focus rings, toggles, sliders) on the page.
    for surface in (colors["backgroundColor"], sidebar):
        assert contrast(colors["borderColor"], surface) >= 3, surface
        assert contrast(colors["primaryColor"], surface) >= 3, surface
    # Button and chip labels are white on the primary color.
    assert contrast("#ffffff", colors["primaryColor"]) >= 4.5


HUES = ("blue", "orange", "yellow", "red", "green", "gray")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("hue", HUES)
def test_alert_and_badge_text_is_readable(mode, hue):
    colors = THEME[mode]
    assert contrast(colors[f"{hue}TextColor"], colors[f"{hue}BackgroundColor"]) >= 4.5


@pytest.mark.parametrize("provider", ["mock", "groq"])
def test_the_judge_badge_uses_a_checked_color(provider):
    """Streamlit's own ``primary`` badge has 2.8:1 text on the dark theme."""
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    def script(provider):
        from dashboard.render import render_judge_badge

        render_judge_badge({"judge": {"provider": provider, "model": "some-model"}})

    at = AppTest.from_function(script, kwargs={"provider": provider}, default_timeout=60)
    at.run()
    assert not at.exception
    assert at.markdown[0].value.startswith(tuple(f":{hue}-badge[" for hue in HUES))


@pytest.mark.parametrize("mode", MODES)
def test_the_primary_color_is_never_small_text_below_the_floor(mode, monkeypatch):
    """Streamlit writes the active tab and slider values in the primary color, which is
    only 3.9:1 on the dark page: white button labels keep it from being any lighter."""
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    from dashboard import charts, layout

    monkeypatch.setattr(layout, "chart_theme", lambda: charts.theme_for(mode))

    def script():
        from dashboard.layout import render_accessible_styles

        render_accessible_styles()

    at = AppTest.from_function(script, default_timeout=60)
    at.run()
    assert not at.exception
    styles = "".join(element.proto.body for element in at.get("html"))
    colors = THEME[mode]
    page = colors["backgroundColor"]
    assert '[data-testid="stElementToolbar"]:focus-within' in styles  # for keyboard users
    if contrast(colors["primaryColor"], page) >= 4.5:
        assert " color:" not in styles
    else:
        for part in ("stTab", "stSliderThumbValue", "segmented_control", colors["linkColor"]):
            assert part in styles
        assert contrast(colors["linkColor"], page) >= 4.5


@pytest.mark.parametrize("mode", MODES)
def test_charts_follow_the_theme(mode):
    pytest.importorskip("plotly")
    from dashboard import charts

    chart = charts.theme_for(mode)
    colors = THEME[mode]
    page = colors["backgroundColor"]
    # Winner badges use the theme's blue and orange; the charts draw A and B in the same inks.
    assert chart.series_a.lower() == colors["blueColor"].lower()
    assert chart.series_b.lower() == colors["orangeColor"].lower()
    assert chart.ruling.lower() == colors["primaryColor"].lower()
    for text in (chart.text_primary, chart.text_secondary):
        assert contrast(text, page) >= 4.5
    for mark in (chart.series_a, chart.series_b, chart.negative, chart.neutral, chart.ruling):
        assert contrast(mark, page) >= 3, mark


def test_ruling_line_draws_the_verdict_against_its_band():
    pytest.importorskip("plotly")
    from dashboard import charts

    fig = charts.ruling_line(
        1.4,
        band=0.05,
        extent=1.0,
        theme=charts.LIGHT,
        left_label="B scored 0.10",
        right_label="A scored 0.90",
        band_label="Tie within ±0.05",
        value_label="A by 1.40",
        interval=(-2.0, 0.5),
        marks=[("Original order", 0.3)],
    )
    band = next(s for s in fig.layout.shapes if s.type == "rect")
    assert (band.x0, band.x1) == (-0.05, 0.05)
    interval = next(s for s in fig.layout.shapes if s.type == "line" and s.line.width == 4)
    assert (interval.x0, interval.x1) == (-1.0, 0.5)  # clamped to the axis
    assert [trace.x[0] for trace in fig.data] == [1.0, 0.3]  # the verdict, then the mark
    texts = {a.text for a in fig.layout.annotations}
    assert {"<b>A by 1.40</b>", "B scored 0.10", "A scored 0.90", "Tie within ±0.05"} <= texts
    with pytest.raises(ValueError):
        charts.ruling_line(
            0.0,
            band=0.0,
            extent=0.0,
            theme=charts.LIGHT,
            left_label="",
            right_label="",
            band_label="",
            value_label="",
        )


@pytest.mark.parametrize("width", [330, 700])  # of the chart: on a phone, and on a desktop
def test_a_clear_win_is_drawn_whole_at_either_end_of_the_line(width):
    """The label was centred on its point, so "A by 1.00" lost its first letter at the end."""
    pytest.importorskip("plotly")
    from dashboard import charts

    for margin in [x / 50 for x in range(-50, 51)]:
        fig = charts.ruling_line(
            margin,
            band=0.05,
            extent=1.0,
            theme=charts.LIGHT,
            left_label="",
            right_label="",
            band_label="",
            value_label=charts.lead(margin),
            marks=[("Swapped", margin)],
            a_minus_b=True,
        )
        label = next(a for a in fig.layout.annotations if a.text == f"<b>{charts.lead(margin)}</b>")
        low, high = fig.layout.xaxis.range
        sides = fig.layout.margin
        inner = width - sides.l - sides.r
        center = sides.l + (label.x - low) / (high - low) * inner + (label.xshift or 0)
        half = len(charts.lead(margin)) * 4.2  # a bold character at this size is about 8.4 wide
        assert center - half >= 0 and center + half <= width, margin
        assert abs(margin) > 0.8 or not label.xshift  # right above its point everywhere else
        assert all(trace.cliponaxis is False for trace in fig.data)  # nor is the point cut


def test_output_a_stands_on_the_left_of_every_margin():
    """As in the forms: the verdict line used to put A on the right."""
    pytest.importorskip("plotly")
    from dashboard import charts

    fig = charts.ruling_line(
        0.4,
        band=0.05,
        extent=1.0,
        theme=charts.LIGHT,
        left_label="A scored 0.90",
        right_label="B scored 0.50",
        band_label="",
        value_label=charts.lead(0.4),
        interval=(0.1, 0.7),
        marks=[("Swapped", -0.2)],
        a_minus_b=True,
    )
    assert [trace.x[0] for trace in fig.data] == [-0.4, 0.2]
    assert fig.data[1].hovertemplate.startswith("Swapped: B by 0.20")
    interval = next(s for s in fig.layout.shapes if s.type == "line" and s.line.width == 4)
    assert (interval.x0, interval.x1) == (-0.7, -0.1)
    assert fig.layout.xaxis.ticktext == ("1", "0.5", "0", "0.5", "1")

    histogram = charts.margin_histogram([0.42, 0.44, -0.85], theme=charts.LIGHT, x_title="")
    assert histogram.layout.xaxis.range == (1.05, -1.05)
    [bars] = histogram.data
    counted = {label: n for label, n in zip(bars.customdata, bars.y, strict=True) if n}
    assert counted == {"A ahead by 0.35 to 0.45": 2, "B ahead by 0.85 to 0.95": 1}


def test_the_margin_histogram_treats_both_outputs_alike():
    """The same lead is drawn at the same distance from the middle, whoever has it."""
    pytest.importorskip("plotly")
    from dashboard import charts

    theme = charts.LIGHT

    def drawn(values, tie_margin=0.06):
        figure = charts.margin_histogram(values, theme=theme, x_title="", tie_margin=tie_margin)
        [bars] = figure.data
        found = zip(bars.x, bars.customdata, bars.marker.color, bars.y, strict=True)
        return [(x, label, colour) for x, label, colour, rows in found if rows]

    for margin in (0.1, 0.25, 0.3, 0.5, 0.55 - 0.5, 1.0):
        [(at_a, label_a, colour_a)], [(at_b, label_b, colour_b)] = drawn([margin]), drawn([-margin])
        assert at_a == -at_b > 0, margin
        assert label_a.replace("A ahead", "B ahead") == label_b, margin
        assert (colour_a, colour_b) == (theme.series_a, theme.series_b), margin
    # A tie is nobody's lead, whatever the tie margin of the run.
    for tie_margin in (0.0, 0.06):
        [(at, label, colour)] = drawn([0.0, 0.0], tie_margin)
        assert (at, colour) == (0, theme.neutral) and label.startswith("Tied")


@pytest.mark.parametrize(
    "margin, text", [(0.2, "A by 0.20"), (-0.126, "B by 0.13"), (-0.001, "0.00 apart")]
)
def test_the_lead_is_named_not_signed(margin, text):
    pytest.importorskip("plotly")
    from dashboard import charts

    assert charts.lead(margin) == text


def test_nice_extent_rounds_up_to_a_round_half_width():
    pytest.importorskip("plotly")
    from dashboard import charts

    assert charts.nice_extent(0.01) == 0.05
    assert charts.nice_extent(0.08, None) == 0.1
    assert charts.nice_extent(-0.3, 0.1) == 0.5
    assert charts.nice_extent(1.5) == 2.0
    assert charts.nice_extent() == 0.05
