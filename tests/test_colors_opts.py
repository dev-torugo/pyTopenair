"""1:1 parity tests for colors, opts, quickText, and themes against R openair."""

from __future__ import annotations

import io
import re

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from pytopenair.core.colors import openColors, openColours, openSchemes
from pytopenair.core.opts import (
    breakOpts,
    colorOpts,
    colourOpts,
    cut_plot_breaks,
    quickText,
    refOpts,
    resolve_break_opts,
    resolve_colour_opts,
    resolve_windflow_opts,
    windflowOpts,
)
from pytopenair.core.themes import (
    add_openair_colorbar,
    add_openair_legend,
    add_ref_lines,
    annotate_compass_points,
    apply_openair_style,
    create_facet_figure,
    format_quick_text,
    get_theme_col_na,
    get_theme_cols,
    get_theme_map,
    theme_openair,
    wind_facet_layout,
)
from tests.conftest import r_csv_to_df, run_r


def _r_json_safe(script: str):
    """Run an R script emitting JSON without hitting conftest backslash regex."""
    import json

    helper = r'''
    .safe_json <- function(x) {
      if (is.null(x)) return("null")
      if (is.list(x)) {
        nms <- names(x)
        if (is.null(nms)) {
          return(paste0("[", paste(vapply(x, .safe_json, character(1)), collapse=","), "]"))
        }
        items <- vapply(seq_along(x), function(i) {
          paste0('"', nms[i], '":', .safe_json(x[[i]]))
        }, character(1))
        return(paste0("{", paste(items, collapse=","), "}"))
      }
      if (is.factor(x)) x <- as.character(x)
      if (length(x) == 0L) return("[]")
      if (is.logical(x)) {
        vals <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
      } else if (is.numeric(x)) {
        vals <- ifelse(is.na(x) | is.nan(x), "null", formatC(x, digits = 15, format = "g"))
      } else {
        esc <- gsub('"', '\\"', as.character(x), fixed = TRUE)
        vals <- ifelse(is.na(x), "null", paste0('"', esc, '"'))
      }
      if (length(vals) == 1L) return(vals)
      paste0("[", paste(vals, collapse=","), "]")
    }
    '''
    return json.loads(run_r(f"{helper}\n{script}"))


# ---------------------------------------------------------------------------
# test-openColours.R ports
# ---------------------------------------------------------------------------


def test_open_colours_lengths_and_defaults():
    assert len(openColours("jet", 5)) == 5
    assert len(openColours("default", 10)) == 10
    assert len(openColours("viridis", 1)) == 1
    assert len(openColours("Blues", 7)) == 7

    assert len(openColours("jet")) == 100
    assert len(openColours("default")) == 100
    assert len(openColours("viridis")) == 100
    assert len(openColours("Blues")) == 100

    assert len(openColours("okabeito")) == 9
    assert len(openColours("daqi")) == 10
    assert len(openColours("daqi.bands")) == 4
    assert len(openColours("tol")) == 7
    assert len(openColours("tableau")) == 10


def test_open_colours_hex_format_and_alpha():
    cols = openColours("jet", 5)
    assert all(isinstance(c, str) and len(c) == 9 and re.match(r"^#[0-9A-Fa-f]{8}$", c) for c in cols)
    assert all(c[-2:] == "FF" for c in openColours("jet", 5, alpha=1))
    assert all(c[-2:] == "00" for c in openColours("jet", 5, alpha=0))
    assert all(c[-2:] == "80" for c in openColours("jet", 5, alpha=0.5))

    for scheme in ("jet", "default", "Blues", "okabeito", "hue", "greyscale"):
        assert all(c[-2:] == "00" for c in openColours(scheme, 5, alpha=0))


def test_open_colours_direction_begin_end_and_aliases():
    for scheme in ("jet", "default", "Blues", "hue", "greyscale"):
        fwd = openColours(scheme, 10)
        bwd = openColours(scheme, 10, direction=-1)
        assert fwd == bwd[::-1]

    full_v = openColours("viridis", 100)
    assert full_v != openColours("viridis", 100, begin=0.25, end=0.75)
    assert openColours("viridis", 100, begin=0, end=1) == full_v

    assert openColours("Blues", 100) != openColours("Blues", 100, begin=0.2, end=0.8)
    assert openColours("hue", 10) != openColours("hue", 10, begin=0.2, end=0.8)
    assert openColours("greyscale", 10) != openColours("greyscale", 10, begin=0.2, end=0.8)

    assert openColours("brewer1", 5) == openColours("Set1", 5)
    assert openColours("cbPalette", 5) == openColours("okabeito", 5)
    assert openColours("tol", 5) == openColours("tol.bright", 5)
    assert openColors("jet", 5) == openColours("jet", 5)


def test_open_colours_user_supplied_and_errors():
    cols = openColours(["red", "blue"], 10)
    assert len(cols) == 10
    assert all(re.match(r"^#[0-9A-Fa-f]{8}$", c) for c in cols)
    assert cols == openColours(["red", "blue"], 10, direction=-1)[::-1]
    assert all(c[-2:] == "00" for c in openColours(["red", "blue"], 5, alpha=0))

    with pytest.raises(ValueError, match="Too many"):
        openColours("daqi.bands", 5)
    with pytest.raises(ValueError, match="Too many"):
        openColours("gaf.focus", 3)
    with pytest.raises(ValueError):
        openColours("not_a_scheme", 5)
    with pytest.raises(ValueError):
        openColours(["jet", "red"], 5)


def test_open_colours_greyscale_and_brewer_special_cases():
    cols = openColours("greyscale", 10)
    for c in cols:
        r, g, b = int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
        assert 0 < r < 255 and 0 < g < 255 and 0 < b < 255

    assert len(openColours("Blues", 50)) == 50
    set1 = ["#E41A1CFF", "#377EB8FF"]
    assert openColours("Set1", n=2) == set1
    assert openColours("Set1", n=1) == set1[:1]
    assert openColours("Set1", n=2, direction=-1) == set1[::-1]
    assert openColours("Greys", n=1, direction=-1) == ["#000000FF"]

    for n in (2, 5, 15):
        assert openColours("Set1", n=n, lightness=0.2) != openColours("Set1", n=n)
        assert openColours("Blues", n=n, saturation=0.1) != openColours("Blues", n=n)


def test_open_schemes_table_and_filtering():
    out = openSchemes()
    assert list(out.columns) == ["palette", "type", "max_n"]
    assert out["type"].isin(["sequential", "diverging", "qualitative"]).all()
    assert out["palette"].is_unique

    seq = openSchemes("seq")
    assert (seq["type"] == "sequential").all()
    assert seq["max_n"].isna().all()
    assert {"viridis", "default", "jet"}.issubset(set(seq["palette"]))

    div = openSchemes("div")
    assert (div["type"] == "diverging").all()
    assert div["max_n"].isna().all()
    assert {"vik", "berlin"}.issubset(set(div["palette"]))

    qual = openSchemes("qual")
    assert (qual["type"] == "qualitative").all()
    assert qual["max_n"].notna().all() and (qual["max_n"] > 0).all()
    assert float(qual.loc[qual["palette"] == "okabeito", "max_n"].iloc[0]) == 9.0
    assert float(qual.loc[qual["palette"] == "tol.highcontrast", "max_n"].iloc[0]) == 3.0
    assert float(qual.loc[qual["palette"] == "daqi", "max_n"].iloc[0]) == 10.0

    seq_div = openSchemes(["seq", "div"])
    assert len(seq_div) == len(seq) + len(div)
    pd.testing.assert_frame_equal(openSchemes(["seq", "div", "qual"]), out)

    assert len(openSchemes("seq", n=50)) == len(seq)
    assert len(openSchemes("div", n=50)) == len(div)
    assert len(openSchemes("qual", n=1)) == len(qual)
    assert "tol.highcontrast" in set(openSchemes("qual", n=3)["palette"])
    assert "tol.highcontrast" not in set(openSchemes("qual", n=4)["palette"])
    assert (openSchemes("qual", n=8)["max_n"] >= 8).all()

    with pytest.raises(ValueError):
        openSchemes("bad")
    with pytest.raises(ValueError):
        openSchemes(["seq", "bad"])


# ---------------------------------------------------------------------------
# Live R parity for openColours & openSchemes
# ---------------------------------------------------------------------------


def test_all_104_schemes_exact_hex_parity_with_r():
    r_schemes = r_csv_to_df(
        """
        s <- openSchemes()
        write.csv(s, stdout(), row.names = FALSE)
        """
    )
    py_schemes = openSchemes()
    assert list(py_schemes["palette"]) == list(r_schemes["palette"])
    assert list(py_schemes["type"]) == list(r_schemes["type"])
    np.testing.assert_allclose(py_schemes["max_n"].to_numpy(), r_schemes["max_n"].to_numpy(), equal_nan=True)

    r_out = run_r(
        """
        s <- openSchemes()
        for (i in seq_len(nrow(s))) {
          p <- s$palette[i]
          n <- if (is.na(s$max_n[i])) 12L else min(as.integer(s$max_n[i]), 5L)
          cat(p, "|", paste(openColours(p, n), collapse=","), "\\n", sep="")
        }
        """
    )
    for line in r_out.strip().splitlines():
        pal, hex_csv = line.split("|")
        expected = hex_csv.split(",")
        actual = openColours(pal, len(expected))
        assert actual == expected, f"Hex mismatch for scheme {pal!r}"


def test_open_colours_modifiers_exact_r_parity():
    r_cases = _r_json_safe(
        """
        cases <- list(
          default_100 = openColours("default", 100),
          jet_10 = openColours("jet", 10, alpha = 0.5, begin = 0.2, end = 0.8, direction = -1),
          blues_15 = openColours("Blues", 15, begin = 0.2, end = 0.8),
          blues_5 = openColours("Blues", 5, begin = 0.2, end = 0.8),
          blues_1 = openColours("Blues", 1),
          hue_12 = openColours("hue", 12, begin = 0.1, end = 0.9),
          grey_7 = openColours("greyscale", 7, lightness = 0.3, saturation = 0.7),
          set1_light = openColours("Set1", 5, lightness = 0.2),
          set1_sat = openColours("Set1", 5, saturation = 0.9),
          user_r_names = openColours(c("red", "yellow", "green", "blue", "grey50"), 8, alpha = 0.75)
        )
        cat(.safe_json(cases))
        """
    )
    assert openColours("default", 100) == r_cases["default_100"]
    assert openColours("jet", 10, alpha=0.5, begin=0.2, end=0.8, direction=-1) == r_cases["jet_10"]
    assert openColours("Blues", 15, begin=0.2, end=0.8) == r_cases["blues_15"]
    assert openColours("Blues", 5, begin=0.2, end=0.8) == r_cases["blues_5"]
    assert openColours("Blues", 1) == [r_cases["blues_1"]]
    assert openColours("hue", 12, begin=0.1, end=0.9) == r_cases["hue_12"]
    assert openColours("greyscale", 7, lightness=0.3, saturation=0.7) == r_cases["grey_7"]
    assert openColours("Set1", 5, lightness=0.2) == r_cases["set1_light"]
    assert openColours("Set1", 5, saturation=0.9) == r_cases["set1_sat"]
    assert openColours(["red", "yellow", "green", "blue", "grey50"], 8, alpha=0.75) == r_cases["user_r_names"]


# ---------------------------------------------------------------------------
# Option builders & quickText parity
# ---------------------------------------------------------------------------


def test_colour_opts_parity():
    r_opts = _r_json_safe(
        """
        cat(.safe_json(list(
          def = colourOpts(),
          custom = colorOpts("viridis", alpha = 0.5, begin = 0.1, end = 0.9, direction = -1, saturation = 0.4, lightness = 0.6),
          res_str = openair:::resolve_colour_opts("jet", n = 5),
          res_opt = openair:::resolve_colour_opts(colourOpts("viridis", alpha = 0.5), n = 5)
        )))
        """
    )
    assert colourOpts() == r_opts["def"]
    assert colorOpts(
        "viridis", alpha=0.5, begin=0.1, end=0.9, direction=-1, saturation=0.4, lightness=0.6
    ) == r_opts["custom"]
    assert resolve_colour_opts("jet", n=5) == r_opts["res_str"]
    assert resolve_colour_opts(colourOpts("viridis", alpha=0.5), n=5) == r_opts["res_opt"]

    with pytest.raises(TypeError):
        resolve_colour_opts(123)  # type: ignore[arg-type]


def test_break_opts_and_cutting_parity():
    r_res = _r_json_safe(
        """
        x <- c(1.2, 3.4, 5.6, 8.9, 12.3, 18.7, 22.1, 35.0, 41.2, 50.5)
        cat(.safe_json(list(
          def = breakOpts(),
          num = as.character(openair:::cut_plot_breaks(x, openair:::resolve_break_opts(4, list()))),
          intv = as.character(openair:::cut_plot_breaks(x, breakOpts(4, method = "interval", include.lowest = TRUE, right = TRUE))),
          wid = as.character(openair:::cut_plot_breaks(x, breakOpts(10, method = "width", include.lowest = TRUE, right = TRUE))),
          pret = as.character(openair:::cut_plot_breaks(x, breakOpts(4, method = "pretty", include.lowest = TRUE, right = TRUE))),
          maxb = as.character(openair:::cut_plot_breaks(x, breakOpts(c(0, 10, 20, 30, 40, 60), max.bins = 3, include.lowest = TRUE, right = TRUE))),
          wd = as.character(openair:::cut_plot_breaks(c(0, 45, 90, 180, 270, 355), breakOpts(8, method = "wd")))
        )))
        """
    )
    assert breakOpts() == {
        "breaks": None,
        "labels": None,
        "method": "number",
        "max_bins": None,
        "include_lowest": None,
        "right": None,
        "dig_lab": None,
    }
    assert r_res["def"]["method"] == "number"

    x = [1.2, 3.4, 5.6, 8.9, 12.3, 18.7, 22.1, 35.0, 41.2, 50.5]
    assert list(cut_plot_breaks(x, resolve_break_opts(4)).astype(str)) == r_res["num"]
    assert list(cut_plot_breaks(x, breakOpts(4, method="interval", include_lowest=True, right=True)).astype(str)) == r_res["intv"]
    assert list(cut_plot_breaks(x, breakOpts(10, method="width", include_lowest=True, right=True)).astype(str)) == r_res["wid"]
    assert list(cut_plot_breaks(x, breakOpts(4, method="pretty", include_lowest=True, right=True)).astype(str)) == r_res["pret"]
    assert (
        list(cut_plot_breaks(x, breakOpts([0, 10, 20, 30, 40, 60], max_bins=3, include_lowest=True, right=True)).astype(str))
        == r_res["maxb"]
    )
    assert list(cut_plot_breaks([0, 45, 90, 180, 270, 355], breakOpts(8, method="wd")).astype(str)) == r_res["wd"]


def test_ref_opts_and_windflow_opts_parity():
    r_res = _r_json_safe(
        """
        cat(.safe_json(list(
          ref_line = refOpts(50, color = "red", label = "Limit"),
          ref_band = refOpts(c(10, 20), method = "band"),
          wf_def = windflowOpts()[c("limits", "range", "arrow.angle", "arrow.ends", "arrow.type", "lineend", "alpha", "colour", "linetype", "linewidth", "windflow")],
          wf_col = windflowOpts(color = "white", alpha = 0.8)[c("colour", "alpha")]
        )))
        """
    )
    rl_py = refOpts(50, color="red", label="Limit")
    assert rl_py == r_res["ref_line"]
    rb_py = refOpts([10, 20], method="band")
    assert rb_py == r_res["ref_band"]

    wf_py = windflowOpts()
    assert wf_py["range"] is None
    assert wf_py["limits"] == [None, None]
    assert wf_py["colour"] == "black"
    assert wf_py["linewidth"] == 0.5
    assert wf_py["arrow_angle"] == 15
    assert wf_py["windflow"] is True
    assert windflowOpts(color="white", alpha=0.8)["colour"] == r_res["wf_col"]["colour"]

    with pytest.warns(UserWarning, match="Lattice-style"):
        res_wf = resolve_windflow_opts({"col": "blue", "lwd": 1.2, "lty": 2, "scale": 2.0}, range=(0.1, 1.0))
    assert res_wf["colour"] == "blue"
    assert res_wf["linewidth"] == 1.2
    assert res_wf["linetype"] == 2
    assert res_wf["range"] == [0.2, 2.0]


def test_quick_text_formatting_and_matplotlib_rendering():
    assert quickText("no2 [ug/m3]", auto_text=False) == "no2 [ug/m3]"
    assert quickText("no2") == r"NO$_2$"
    assert quickText("nox") == r"NO$_x$"
    assert quickText("no trend") == "NO trend"
    assert quickText("ozone") == r"O$_3$"
    assert quickText("pm25") == r"PM$_{2.5}$"
    assert quickText("pm10") == r"PM$_{10}$"
    assert quickText("pmcoarse") == r"PM$_{\mathrm{coarse}}$"
    assert quickText("ug/m3") == r"$\mu$g m$^{-3}$"
    assert quickText("m/s") == r"m s$^{-1}$"
    assert quickText("degreesC") == r"$^\circ$C"
    assert quickText(["no2", "o3"]) == [r"NO$_2$", r"O$_3$"]
    assert format_quick_text("so2 [ug/m3]") == r"SO$_2$ [$\mu$g m$^{-3}$]"

    # Ensure Matplotlib Agg canvas parses all mathtext strings without error
    fig, axes, _ = create_facet_figure(["no2", "pm25"], theme="default")
    axes["no2"].set_xlabel(quickText("ws [m/s]"))
    axes["no2"].set_ylabel(quickText("no2 [ug/m3]"))
    axes["pm25"].set_title(quickText("pm25 (umol/m2/s)"))
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.tell() > 0


# ---------------------------------------------------------------------------
# Themes, faceting, ref lines, and legends/colorbars
# ---------------------------------------------------------------------------


def test_themes_and_faceting_layouts():
    for tname in ("default", "dark", "modern", "soft", "print"):
        for coord in ("cartesian", "radial", "sf"):
            cfg = theme_openair(tname, coord=coord)
            assert cfg.name == tname
            assert cfg.coord == coord
        assert isinstance(get_theme_map(tname), dict)

    assert get_theme_col_na("grey90", "dark") == "black"
    assert get_theme_col_na("grey90", "default") == "grey90"
    assert get_theme_cols("jet", "modern", "seq") == "viridis"
    assert get_theme_cols("jet", "default", "seq") == "jet"

    nrow4, ncol4, map4 = wind_facet_layout(resolution=4)
    assert (nrow4, ncol4) == (3, 3) and map4["N"] == (0, 1)
    nrow8, ncol8, map8 = wind_facet_layout(resolution=8)
    assert (nrow8, ncol8) == (3, 3) and map8["NW"] == (0, 0) and map8["SE"] == (2, 2)
    nrow16, ncol16, map16 = wind_facet_layout(resolution=16)
    assert (nrow16, ncol16) == (5, 5) and map16["N"] == (0, 2) and map16["S"] == (4, 2)

    with pytest.raises(ValueError, match="Missing"):
        wind_facet_layout([None], resolution=8)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="not recognised"):
        wind_facet_layout(["BAD"], resolution=8)


def test_plotting_helpers_integration():
    fig, axes_map, _ = create_facet_figure(
        ["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
        wd_layout=True,
        wd_res=8,
        coord="radial",
        theme="dark",
    )
    assert isinstance(fig, matplotlib.figure.Figure)
    assert len(axes_map) == 8
    annotate_compass_points(axes_map["N"], theme="dark", points=8)

    fig2, ax_map2, _ = create_facet_figure(["panel1"], theme="modern", key_position="bottom")
    ax = ax_map2["panel1"]
    sc = ax.scatter([1, 2, 3], [10, 20, 30], c=[1, 2, 3])
    arts = add_ref_lines(ax, refOpts([15, 25], method="band", colour="grey50", label="Band"), which="y")
    arts += add_ref_lines(ax, refOpts(2, colour="red", linetype="dashed", label="Mid"), which="x")
    assert len(arts) >= 2
    cb = add_openair_colorbar(fig2, sc, axes=ax, key_position="bottom", title="no2", theme="modern")
    assert cb is not None
    leg = add_openair_legend(fig2, sc.legend_elements()[0], ["a", "b", "c"], ax=ax, key_position="right", reverse=True)
    assert leg is not None
    apply_openair_style(fig2, ax, theme="modern", title="no2", subtitle="sub", caption="cap")

    buf = io.BytesIO()
    fig2.savefig(buf, format="png")
    assert buf.tell() > 0
