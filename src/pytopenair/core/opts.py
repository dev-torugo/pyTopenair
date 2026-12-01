"""1:1 Python port of R ``openair`` option helpers and ``quickText``."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd

from pytopenair.core.colors import openColors, openColours
from pytopenair.core.utilities import round_any


def colourOpts(
    scheme: str | Sequence[str] = "default",
    alpha: float = 1.0,
    begin: float = 0.0,
    end: float = 1.0,
    direction: int = 1,
    saturation: float = 0.5,
    lightness: float = 0.5,
) -> dict[str, Any]:
    """Define ``cols`` options for ``openair`` plots."""
    return {
        "scheme": scheme,
        "alpha": alpha,
        "begin": begin,
        "end": end,
        "direction": direction,
        "saturation": saturation,
        "lightness": lightness,
    }


colorOpts = colourOpts


def resolve_colour_opts(x: str | Sequence[str] | dict[str, Any], n: int | None = None, **kwargs: Any) -> list[str]:
    """Resolve a colour scheme string/sequence or ``colourOpts`` dict into hex codes."""
    if isinstance(x, str) or (isinstance(x, (list, tuple)) and all(isinstance(v, str) for v in x)):
        return openColors(scheme=x, n=n, **kwargs)

    if not isinstance(x, dict):
        raise TypeError("The `cols` argument must be either a string/sequence of strings or a dict (`colourOpts`).")

    defaults = colourOpts(**kwargs)
    return openColours(
        scheme=x["scheme"] if x.get("scheme") is not None else defaults["scheme"],
        n=n,
        alpha=x["alpha"] if x.get("alpha") is not None else defaults["alpha"],
        begin=x["begin"] if x.get("begin") is not None else defaults["begin"],
        end=x["end"] if x.get("end") is not None else defaults["end"],
        direction=x["direction"] if x.get("direction") is not None else defaults["direction"],
        lightness=x["lightness"] if x.get("lightness") is not None else defaults["lightness"],
        saturation=x["saturation"] if x.get("saturation") is not None else defaults["saturation"],
    )


_BREAK_METHODS = ("number", "interval", "width", "pretty", "wd")


def breakOpts(
    breaks: int | float | Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    method: str = "number",
    max_bins: int | None = None,
    include_lowest: bool | None = None,
    right: bool | None = None,
    dig_lab: int | None = None,
) -> dict[str, Any]:
    """Define ``breaks`` options for ``openair`` plots."""
    if method not in _BREAK_METHODS:
        raise ValueError(f"`method` must be one of {_BREAK_METHODS}, got {method!r}.")
    return {
        "breaks": breaks,
        "labels": list(labels) if labels is not None else None,
        "method": method,
        "max_bins": max_bins,
        "include_lowest": include_lowest,
        "right": right,
        "dig_lab": dig_lab,
    }


def resolve_break_opts(
    x: int | float | Sequence[float] | dict[str, Any] | None,
    extra_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Standardise ``breaks`` into a ``breakOpts`` dict."""
    if x is None:
        return breakOpts(breaks=None)

    extra = extra_args or {}
    default_opts = breakOpts(**kwargs)

    if isinstance(x, (int, float, np.number)) or (
        isinstance(x, (list, tuple, np.ndarray, pd.Series)) and not isinstance(x, dict)
    ):
        return breakOpts(
            breaks=list(x) if isinstance(x, (list, tuple, np.ndarray, pd.Series)) else x,
            labels=extra.get("labels"),
            method=default_opts["method"] or "number",
            max_bins=default_opts["max_bins"],
            include_lowest=True if default_opts["include_lowest"] is None else default_opts["include_lowest"],
            right=True if default_opts["right"] is None else default_opts["right"],
            dig_lab=default_opts["dig_lab"],
        )

    if not isinstance(x, dict):
        raise TypeError("The `breaks` argument must be a number, numeric sequence, or dict (`breakOpts`).")

    def _pick(*vals: Any) -> Any:
        for v in vals:
            if v is not None:
                return v
        return None

    return breakOpts(
        breaks=_pick(x.get("breaks"), default_opts["breaks"]),
        labels=_pick(x.get("labels"), extra.get("labels"), default_opts["labels"]),
        method=_pick(x.get("method"), default_opts["method"]),
        max_bins=_pick(x.get("max_bins"), default_opts["max_bins"]),
        include_lowest=_pick(x.get("include_lowest"), default_opts["include_lowest"], True),
        right=_pick(x.get("right"), default_opts["right"], True),
        dig_lab=_pick(x.get("dig_lab"), extra.get("dig_lab"), default_opts["dig_lab"]),
    )


def round_safely(x: Sequence[float] | np.ndarray, n: int = 10, n_min: int = 0) -> np.ndarray:
    """Round values to as few decimal places as possible while keeping unique values distinct."""
    arr = np.asarray(x, dtype=np.float64).copy()
    while n >= n_min:
        new_arr = np.round(arr, n)
        if len(np.unique(new_arr)) != len(np.unique(arr)):
            break
        arr = new_arr
        n -= 1
    return arr


def _r_pretty(x_min: float, x_max: float, n: int = 5) -> np.ndarray:
    """Exact port of R ``base::pretty(c(x_min, x_max), n = n)``."""
    lo, hi = float(x_min), float(x_max)
    if lo > hi:
        lo, hi = hi, lo
    n_int = max(0, int(n))
    min_n = n_int // 3
    shrink_sml = 0.75
    h = 1.5
    h5 = 0.5 + 1.5 * h
    rounding_eps = 1e-10

    dx = hi - lo
    if dx == 0.0 and hi == 0.0:
        cell = 1.0
        i_small = True
    else:
        cell = max(abs(lo), abs(hi))
        u_bound = 1.0 + (1.0 / (1.0 + h5) if h5 >= 1.5 * h + 0.5 else 1.5 / (1.0 + h))
        i_small = dx < cell * u_bound * max(1, n_int) * float(np.finfo(float).eps) * 3.0

    if i_small:
        if cell > 10.0:
            cell = 9.0 + cell / 10.0
        cell *= shrink_sml
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx
        if n_int > 1:
            cell /= n_int

    tiny = float(np.finfo(float).tiny)
    if cell < 20.0 * tiny:
        cell = 20.0 * tiny

    base = 10.0 ** math.floor(math.log10(cell))
    unit = base
    u2 = 2.0 * base
    if u2 - cell <= h * (cell - unit):
        unit = u2
        u5 = 5.0 * base
        if u5 - cell <= h5 * (cell - unit):
            unit = u5
            u10 = 10.0 * base
            if u10 - cell <= h * (cell - unit):
                unit = u10

    ns = math.floor(lo / unit + rounding_eps)
    nu = math.ceil(hi / unit - rounding_eps)
    while ns * unit > lo + rounding_eps * unit:
        ns -= 1
    while nu * unit < hi - rounding_eps * unit:
        nu += 1

    k = int(0.5 + nu - ns)
    if k < min_n:
        diff_k = min_n - k
        if lo >= 0.0:
            nu += diff_k // 2
            ns -= diff_k // 2 + (diff_k % 2)
        else:
            ns -= diff_k // 2
            nu += diff_k // 2 + (diff_k % 2)
        ndiv = min_n
    else:
        ndiv = k

    s = np.linspace(ns * unit, nu * unit, ndiv + 1)
    if ndiv:
        delta = (nu * unit - ns * unit) / ndiv
        s = np.where(np.abs(s) < 1e-14 * delta, 0.0, s)
    return s


_WD_LABELS: dict[int, list[str]] = {
    4: ["E", "S", "W", "N"],
    8: ["NE", "E", "SE", "S", "SW", "W", "NW", "N"],
    16: ["NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW", "N"],
    32: [
        "NbE", "NNE", "NEbN", "NE", "NEbE", "ENE", "EbN", "E",
        "EbS", "ESE", "SEbE", "SE", "SEbS", "SSE", "SbE", "S",
        "SbW", "SSW", "SWbS", "SW", "SWbW", "WSW", "WbS", "W",
        "WbN", "WNW", "NWbW", "NW", "NWbN", "NNW", "NbW", "N",
    ],
}


def cut_vec_wd(x: Sequence[float] | pd.Series | np.ndarray, drop: str = "none", bins: int = 8) -> pd.Categorical:
    """Cut wind direction angles into compass sectors (``4``, ``8``, ``16``, or ``32``)."""
    bins_int = int(bins)
    if bins_int not in _WD_LABELS:
        raise ValueError(f"`bins` must be one of (4, 8, 16, 32), got {bins!r}.")
    bin_width = 360.0 / bins_int
    half = bin_width / 2.0
    breaks = np.arange(half, 360.0 + half + 1e-9, bin_width)
    labels = _WD_LABELS[bins_int]
    levels = ["N"] + [lbl for lbl in labels if lbl != "N"]

    s = pd.Series(x, dtype="float64")
    cut_vals = pd.cut(s, bins=breaks, labels=labels, right=True, include_lowest=False).astype(object)
    # Values in [0, half] or > 360 - half (excluding actual NaN) map to "N"
    mask_valid = s.notna()
    cut_vals[mask_valid & cut_vals.isna()] = "N"

    if drop == "empty":
        present = set(cut_vals[mask_valid].tolist())
        levels = [lv for lv in levels if lv in present]

    return pd.Categorical(cut_vals, categories=levels, ordered=True)


def get_labels_from_breaks(
    breaks: Sequence[float] | np.ndarray,
    labels: Sequence[str] | None = None,
    sep: str = " - ",
    dig_lab: int | None = None,
) -> list[str]:
    """Format interval labels from numeric breakpoints."""
    if labels is not None and not any(pd.isna(labels)):
        return list(labels)

    def _fmt(v: float) -> str:
        if float(v).is_integer():
            return str(int(v))
        # Format without scientific notation and trim trailing zeros
        decimals = max(0, int(dig_lab)) if dig_lab is not None else 10
        txt = f"{float(v):.{max(decimals, 10)}f}".rstrip("0").rstrip(".")
        return "0" if txt == "-0" else txt

    arr = list(breaks)
    return [f"{_fmt(a)}{sep}{_fmt(b)}" for a, b in zip(arr[:-1], arr[1:])]


def cut_plot_breaks(x: Sequence[float] | pd.Series | np.ndarray, opts: dict[str, Any]) -> Any:
    """Discretise a numeric vector according to ``breakOpts``."""
    breaks = opts.get("breaks")
    if breaks is None:
        return x

    method = opts.get("method", "number")
    labels = opts.get("labels")

    if method == "wd":
        return cut_vec_wd(x, drop="none", bins=int(breaks))

    arr = np.asarray(x, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    x_min, x_max = float(np.min(valid)), float(np.max(valid))

    if isinstance(breaks, (int, float, np.number)) or (
        isinstance(breaks, (list, tuple, np.ndarray)) and len(breaks) == 1
    ):
        b_val = float(breaks[0]) if isinstance(breaks, (list, tuple, np.ndarray)) else float(breaks)
        if method == "number":
            brks = np.quantile(valid, np.linspace(0.0, 1.0, int(b_val) + 1))
        elif method == "interval":
            brks = np.linspace(x_min, x_max, int(b_val) + 1)
        elif method == "width":
            lo = float(round_any(x_min, b_val, np.floor))
            hi = float(round_any(x_max, b_val, np.ceil))
            brks = np.arange(lo, hi + 1e-12 * b_val, b_val)
            brks[0] = x_min
            brks[-1] = x_max
        elif method == "pretty":
            brks = _r_pretty(x_min, x_max, n=int(b_val))
        else:
            brks = np.array([b_val], dtype=np.float64)
    else:
        brks = np.asarray(breaks, dtype=np.float64)

    max_bins = opts.get("max_bins")
    n_bins = len(brks) - 1
    if max_bins is not None and n_bins > max_bins:
        brks = np.unique(np.concatenate([brks[: int(max_bins)], [np.max(brks)]]))

    dig_lab = opts.get("dig_lab")
    brks = round_safely(brks, n=10, n_min=0 if dig_lab is None else int(dig_lab))

    if np.max(brks) < x_max:
        brks[-1] = math.ceil(x_max)
    if np.min(brks) > x_min:
        brks[0] = math.floor(x_min)

    brks = np.sort(np.unique(brks))
    lbls = get_labels_from_breaks(brks, labels, sep=" to ", dig_lab=dig_lab)
    include_lowest = True if opts.get("include_lowest") is None else bool(opts["include_lowest"])
    right = True if opts.get("right") is None else bool(opts["right"])

    return pd.cut(arr, bins=brks, labels=lbls, include_lowest=include_lowest, right=right)


def refOpts(
    intercept: Any,
    alpha: float | Sequence[float] | None = None,
    colour: str | Sequence[str] | None = None,
    linetype: int | str | Sequence[int | str] = 1,
    linewidth: float | Sequence[float] | None = None,
    label: str | Sequence[str] | None = None,
    label_size: float | Sequence[float] = 10,
    label_colour: str | Sequence[str] | None = None,
    color: str | Sequence[str] | None = None,
    label_color: str | Sequence[str] | None = None,
    method: str = "line",
) -> dict[str, Any]:
    """Define ``ref_x`` or ``ref_y`` options for ``openair`` plots."""
    if method not in ("line", "band"):
        raise ValueError(f"`method` must be 'line' or 'band', got {method!r}.")

    if method == "band":
        if alpha is None:
            alpha = 0.1
        if linewidth is None:
            linewidth = 0
    else:
        if alpha is None:
            alpha = 1
        if linewidth is None:
            linewidth = 0.6

    resolved_colour = colour if colour is not None else (color if color is not None else "black")
    resolved_label_colour = (
        label_colour
        if label_colour is not None
        else (label_color if label_color is not None else resolved_colour)
    )

    return {
        "intercept": intercept,
        "alpha": alpha,
        "colour": resolved_colour,
        "linetype": linetype,
        "linewidth": linewidth,
        "label": label,
        "label_size": label_size,
        "label_colour": resolved_label_colour,
        "method": method,
    }


def windflowOpts(
    limits: Sequence[float | None] = (None, None),
    range: Sequence[float] | None = None,
    arrow_angle: float = 15,
    arrow_length: float = 0.5,
    arrow_ends: str = "last",
    arrow_type: str = "closed",
    lineend: str = "butt",
    alpha: float = 1,
    colour: str | None = None,
    linetype: int | str = 1,
    linewidth: float = 0.5,
    color: str | None = None,
    windflow: bool = True,
) -> dict[str, Any]:
    """Define ``windflow`` options for ``openair`` plots."""
    resolved_colour = colour if colour is not None else (color if color is not None else "black")
    return {
        "limits": list(limits),
        "range": list(range) if range is not None else None,
        "arrow_angle": arrow_angle,
        "arrow_length": arrow_length,
        "arrow_ends": arrow_ends,
        "arrow_type": arrow_type,
        "lineend": lineend,
        "alpha": alpha,
        "colour": resolved_colour,
        "linetype": linetype,
        "linewidth": linewidth,
        "windflow": windflow,
    }


def resolve_windflow_opts(x: bool | dict[str, Any] | None, **kwargs: Any) -> dict[str, Any]:
    """Resolve ``windflow`` argument (bool, None, or ``windflowOpts`` dict)."""
    if x is None:
        return windflowOpts(windflow=False, **kwargs)

    if isinstance(x, bool):
        return windflowOpts(windflow=x, **kwargs)

    if not isinstance(x, dict):
        raise TypeError("The `windflow` argument must be True, False, None, or a dict (`windflowOpts`).")

    lattice_args = [k for k in ("col", "lty", "lwd", "scale") if k in x]
    if lattice_args:
        warnings.warn(
            f"Lattice-style windflow arguments {lattice_args} translated to ggplot2/matplotlib equivalents.",
            UserWarning,
            stacklevel=2,
        )

    default_opts = windflowOpts(**kwargs)
    default_range = default_opts["range"]
    if "scale" in x and default_range is not None:
        default_range = [v * float(x["scale"]) for v in default_range]

    def _pick(*vals: Any) -> Any:
        for v in vals:
            if v is not None:
                return v
        return None

    return windflowOpts(
        limits=_pick(x.get("limits"), default_opts["limits"]),
        range=_pick(x.get("range"), default_range, [0.1, 1.0]),
        arrow_angle=_pick(x.get("arrow_angle"), x.get("arrow.angle"), default_opts["arrow_angle"]),
        arrow_length=_pick(x.get("arrow_length"), x.get("arrow.length"), default_opts["arrow_length"]),
        arrow_ends=_pick(x.get("arrow_ends"), x.get("arrow.ends"), default_opts["arrow_ends"]),
        arrow_type=_pick(x.get("arrow_type"), x.get("arrow.type"), default_opts["arrow_type"]),
        lineend=_pick(x.get("lineend"), default_opts["lineend"]),
        alpha=_pick(x.get("alpha"), default_opts["alpha"]),
        colour=_pick(x.get("colour"), x.get("color"), x.get("col"), default_opts["colour"]),
        linetype=_pick(x.get("linetype"), x.get("lty"), default_opts["linetype"]),
        linewidth=_pick(x.get("linewidth"), x.get("lwd"), default_opts["linewidth"]),
        windflow=_pick(x.get("windflow"), default_opts["windflow"]),
    )


# Ordered regex replacements matching R's quickText.R lookup table
_QUICKTEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"NO2|no2"), r"NO$_2$"),
    (re.compile(r"\bno\b"), "NO"),
    (re.compile(r"\b(?:NOX|nox|NOx)\b"), r"NO$_x$"),
    (re.compile(r"NH3|nh3"), r"NH$_3$"),
    (re.compile(r"co "), "CO "),
    (re.compile(r"co,"), "CO,"),
    (re.compile(r"nmhc"), "NMHC"),
    (re.compile(r"\b(?:ws|WS)\b"), "wind spd."),
    (re.compile(r"\b(?:wd|WD)\b"), "wind dir."),
    (re.compile(r"air_temp"), "temperature"),
    (re.compile(r"rh "), "relative humidity "),
    (re.compile(r"PM10|pm10"), r"PM$_{10}$"),
    (re.compile(r"pm1|PM1"), r"PM$_1$"),
    (re.compile(r"PM4|pm4"), r"PM$_4$"),
    (re.compile(r"PMtot|pmtot"), r"PM$_{\mathrm{total}}$"),
    (re.compile(r"pmcoarse|PMcoarse"), r"PM$_{\mathrm{coarse}}$"),
    (re.compile(r"pmc|PMc"), r"PM$_{\mathrm{coarse}}$"),
    (re.compile(r"pmfine|PMfine"), r"PM$_{\mathrm{fine}}$"),
    (re.compile(r"pmf|PMf"), r"PM$_{\mathrm{fine}}$"),
    (re.compile(r"PM2\.5|pm2\.5|pm25|PM25"), r"PM$_{2.5}$"),
    (re.compile(r"O3|o3|ozone"), r"O$_3$"),
    (re.compile(r"CO2|co2"), r"CO$_2$"),
    (re.compile(r"SO2|so2"), r"SO$_2$"),
    (re.compile(r"H2S|h2s"), r"H$_2$S"),
    (re.compile(r"CH4|ch4"), r"CH$_4$"),
    (re.compile(r"dgrC|degreeC|deg\. C|degreesC"), r"$^\circ$C"),
    (re.compile(r"degrees"), r"$^\circ$"),
    (re.compile(r"Delta|delta"), r"$\Delta$"),
    (re.compile(r"ug/m3|ug\.m-3|ug m-3|ugm-3"), r"$\mu$g m$^{-3}$"),
    (re.compile(r"mg/m3|mg\.m-3|mg m-3|mgm-3"), r"mg m$^{-3}$"),
    (re.compile(r"ng/m3|ng\.m-3|ng m-3|ngm-3"), r"ng m$^{-3}$"),
    (re.compile(r"m/s2"), r"m s$^{-2}$"),
    (re.compile(r"m/s|m\.s-1|m s-1"), r"m s$^{-1}$"),
    (re.compile(r"km2"), r"km$^2$"),
    (re.compile(r"g/km"), r"g km$^{-1}$"),
    (re.compile(r"g/s"), r"g s$^{-1}$"),
    (re.compile(r"kW/t"), r"kW t$^{-1}$"),
    (re.compile(r"g/hour|g/hr"), r"g hour$^{-1}$"),
    (re.compile(r"g/m3"), r"g m$^{-3}$"),
    (re.compile(r"g/kg"), r"g kg$^{-1}$"),
    (re.compile(r"cm-3"), r"cm$^{-3}$"),
    (re.compile(r"km/hr/s|km/hour/s|km/h/s"), r"km hr$^{-1}$ s$^{-1}$"),
    (re.compile(r"km/hr|km/h|km/hour"), r"km hr$^{-1}$"),
    (re.compile(r"r2|R2"), r"R$^2$"),
    (re.compile(r"tau "), r"$\tau$ "),
    (re.compile(r"umol/m2/s"), r"$\mu$mol m$^{-2}$ s$^{-1}$"),
    (re.compile(r"umol/m2"), r"$\mu$mol m$^{-2}$"),
)


def _format_one_quicktext(text: str) -> str:
    ans = str(text)
    for pattern, repl in _QUICKTEXT_RULES:
        ans = pattern.sub(lambda _, r=repl: r, ans)
    return ans


def quickText(text: str | Sequence[str] | None, auto_text: bool = True, **kwargs: Any) -> Any:
    """Automatically format chemical species, units, and labels for Matplotlib rendering."""
    if text is None or not auto_text:
        return text
    if isinstance(text, str):
        return _format_one_quicktext(text)
    return [_format_one_quicktext(t) if isinstance(t, str) else t for t in text]


def label_openair(x: str | Sequence[str] | None, parse: bool = True, auto_text: bool = True) -> Any:
    """Vectorised ``quickText`` helper."""
    return quickText(x, auto_text=auto_text, parse=parse)


__all__ = [
    "colourOpts",
    "colorOpts",
    "resolve_colour_opts",
    "breakOpts",
    "resolve_break_opts",
    "cut_plot_breaks",
    "get_labels_from_breaks",
    "round_safely",
    "cut_vec_wd",
    "refOpts",
    "windflowOpts",
    "resolve_windflow_opts",
    "quickText",
    "label_openair",
]
