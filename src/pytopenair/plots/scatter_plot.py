"""Port of ``openair/R/scatterPlot.R`` — flexible scatter, hexbin, level, and density plots."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence
import warnings

import matplotlib as mpl
from matplotlib.colors import ListedColormap, LogNorm, Normalize
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from statsmodels.nonparametric.smoothers_lowess import lowess

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import _r_pretty, quickText, resolve_colour_opts, resolve_windflow_opts
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    add_openair_colorbar,
    add_openair_legend,
    add_ref_lines,
    create_facet_figure,
    get_theme_cols,
    resolve_linetype,
)
from pytopenair.core.utilities import (
    check_key_position,
    check_numeric,
    check_prep,
    check_type,
    date_types,
    map_type,
    normalise_type,
    round_any,
)
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.time_average import timeAverage


class _Missing:
    def __init__(self, default: Any) -> None:
        self.default = default

    def __repr__(self) -> str:
        return repr(self.default)


_R_SHAPES: list[str] = ["o", "^", "s", "D", "v", "P", "X", "*", "<", ">", "p", "h"]


def _r_shape_to_mpl(shape: Any) -> str:
    if isinstance(shape, str):
        return shape
    mapping = {
        1: "o",
        2: "^",
        3: "+",
        4: "x",
        5: "D",
        6: "v",
        15: "s",
        16: "o",
        17: "^",
        18: "D",
        19: "o",
        20: ".",
    }
    return mapping.get(int(shape), "o")


def _check_key_header(key_title: Any, extra: dict[str, Any]) -> Any:
    kh = extra.pop("key_header", extra.pop("key.header", None))
    kf = extra.pop("key_footer", extra.pop("key.footer", None))
    if kh is not None or kf is not None:
        warnings.warn(
            "`key.header` and `key.footer` are deprecated. Use `key_title` instead.",
            UserWarning,
            stacklevel=3,
        )
        parts = [str(p) for p in (kh, kf) if p is not None]
        return "\n".join(parts)
    return key_title


def _is_date_series(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if len(s) > 0:
        non_na = s.dropna()
        if len(non_na) > 0 and hasattr(non_na.iloc[0], "year") and hasattr(non_na.iloc[0], "month"):
            return True
    return False


def _axis_type_for_series(s: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if _is_date_series(s):
        return "date"
    return "numeric"


def _apply_date_axis(ax: mpl.axes.Axes, date_breaks: Any = None, date_format: str | None = None) -> None:
    if date_breaks is not None:
        if isinstance(date_breaks, (int, np.integer)):
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=max(2, int(date_breaks))))
        elif isinstance(date_breaks, str):
            m = re.match(r"^\s*(\d+)?\s*([a-zA-Z]+)\s*$", date_breaks)
            if m:
                n = int(m.group(1)) if m.group(1) else 1
                unit = m.group(2).lower().rstrip("s")
                if unit == "week":
                    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7 * n))
                elif unit == "day":
                    ax.xaxis.set_major_locator(mdates.DayLocator(interval=n))
                elif unit == "month":
                    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=n))
                elif unit == "year":
                    ax.xaxis.set_major_locator(mdates.YearLocator(base=n))
                elif unit == "hour":
                    ax.xaxis.set_major_locator(mdates.HourLocator(interval=n))
    if date_format is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))


def _fit_lm_group(df: pd.DataFrame, x_col: str, y_col: str) -> dict[str, Any] | None:
    sub = df[[x_col, y_col]].dropna()
    n = len(sub)
    if n < 3:
        return None
    xv = sub[x_col].to_numpy(dtype=np.float64)
    yv = sub[y_col].to_numpy(dtype=np.float64)
    if np.std(xv) == 0:
        return None
    res = stats.linregress(xv, yv)
    return {
        "intercept": float(res.intercept),
        "intercept.se": float(res.intercept_stderr),
        "slope": float(res.slope),
        "slope.se": float(res.stderr),
        "r.squared": float(res.rvalue ** 2),
        "n": int(n),
    }


def _compute_lm_table(
    mydata: pd.DataFrame,
    x: str,
    y: str,
    group_var: str | None,
    panel_cols: list[str] | None,
) -> pd.DataFrame | None:
    by_cols = list(panel_cols or []) + ([group_var] if group_var else [])
    if not by_cols:
        fit = _fit_lm_group(mydata, x, y)
        if fit is None:
            return None
        fit["g_idx"] = 1
        return pd.DataFrame([fit])

    rows: list[dict[str, Any]] = []
    panel_only = [c for c in (panel_cols or []) if c != group_var]
    group_order_map: dict[Any, dict[Any, int]] = {}
    if group_var:
        if panel_only:
            for pk, pgrp in mydata.groupby(panel_only, observed=True, sort=True):
                uniq = list(dict.fromkeys(pgrp[group_var].tolist()))
                group_order_map[pk] = {v: i + 1 for i, v in enumerate(uniq)}
        else:
            uniq = list(dict.fromkeys(mydata[group_var].tolist()))
            group_order_map[None] = {v: i + 1 for i, v in enumerate(uniq)}

    for keys, grp in mydata.groupby(by_cols, observed=True, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        fit = _fit_lm_group(grp, x, y)
        if fit is None:
            continue
        row: dict[str, Any] = {}
        for col, val in zip(by_cols, keys):
            row[col] = val
        if group_var:
            if panel_only:
                pk = tuple(row[c] for c in panel_only)
                if len(panel_only) == 1:
                    pk = pk[0]
                row["g_idx"] = group_order_map.get(pk, {}).get(row[group_var], 1)
            else:
                row["g_idx"] = group_order_map.get(None, {}).get(row[group_var], 1)
        else:
            row["g_idx"] = 1
        row.update(fit)
        rows.append(row)

    if not rows:
        return None
    return pd.DataFrame(rows)


def _draw_lm_line_and_ci(
    ax: mpl.axes.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color: str,
    fill_color: str,
    ci: bool,
) -> None:
    sub = df[[x_col, y_col]].dropna()
    if len(sub) < 3:
        return
    xv = sub[x_col].to_numpy(dtype=np.float64)
    yv = sub[y_col].to_numpy(dtype=np.float64)
    if np.std(xv) == 0:
        return
    res = stats.linregress(xv, yv)
    x_grid = np.linspace(float(np.min(xv)), float(np.max(xv)), 100)
    y_hat = res.intercept + res.slope * x_grid
    ax.plot(x_grid, y_hat, color=color, linestyle="--", linewidth=1.2, zorder=4)
    if ci and len(xv) > 2:
        y_pred = res.intercept + res.slope * xv
        s_err = math.sqrt(np.sum((yv - y_pred) ** 2) / (len(xv) - 2))
        x_mean = float(np.mean(xv))
        sxx = float(np.sum((xv - x_mean) ** 2))
        t_val = float(stats.t.ppf(0.975, len(xv) - 2))
        se_line = s_err * np.sqrt(1.0 / len(xv) + (x_grid - x_mean) ** 2 / max(sxx, 1e-12))
        ax.fill_between(x_grid, y_hat - t_val * se_line, y_hat + t_val * se_line, color=fill_color, alpha=0.25, zorder=3)


def _draw_smooth_line(
    ax: mpl.axes.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color: str = "#333333",
    ci: bool = False,
    frac: float = 0.65,
    linewidth: float = 1.2,
) -> None:
    sub = df[[x_col, y_col]].dropna()
    if len(sub) < 4:
        return
    xv = sub[x_col].to_numpy(dtype=np.float64)
    yv = sub[y_col].to_numpy(dtype=np.float64)
    smoothed = lowess(yv, xv, frac=frac, return_sorted=True)
    xs, ys = smoothed[:, 0], smoothed[:, 1]
    ax.plot(xs, ys, color=color, linewidth=linewidth, zorder=4)
    if ci and len(sub) > 6:
        interp_y = np.interp(xv, xs, ys)
        resid_sd = float(np.std(yv - interp_y, ddof=1))
        band = 1.96 * resid_sd / math.sqrt(max(1.0, len(sub) / 10.0))
        ax.fill_between(xs, ys - band, ys + band, color="grey", alpha=0.2, zorder=3)


def _add_mod_lines(ax: mpl.axes.Axes) -> None:
    xlim = ax.get_xlim()
    x_min, x_max = min(xlim), max(xlim)
    xs = np.linspace(x_min, x_max, 100)
    ax.plot(xs, xs, color="black", linestyle="-", linewidth=0.9, zorder=3)
    ax.plot(xs, 2.0 * xs, color="black", linestyle=(0, (5, 2)), linewidth=0.9, zorder=3)
    ax.plot(xs, 0.5 * xs, color="black", linestyle=(0, (5, 2)), linewidth=0.9, zorder=3)


def _bkde2d(xv: np.ndarray, yv: np.ndarray, nbin: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D binned Gaussian KDE matching ``KernSmooth::bkde2D`` defaults."""
    qx = np.quantile(xv, [0.05, 0.95])
    qy = np.quantile(yv, [0.05, 0.95])
    bx = float((qx[1] - qx[0]) / 25.0)
    by = float((qy[1] - qy[0]) / 25.0)
    if bx <= 0:
        bx = 1.0
    if by <= 0:
        by = 1.0

    xmin, xmax = float(np.min(xv)), float(np.max(xv))
    ymin, ymax = float(np.min(yv)), float(np.max(yv))
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax = ymin + 1.0

    x1 = np.linspace(xmin, xmax, nbin)
    x2 = np.linspace(ymin, ymax, nbin)
    dx = x1[1] - x1[0]
    dy = x2[1] - x2[0]

    hist, _, _ = np.histogram2d(
        xv,
        yv,
        bins=[
            np.linspace(xmin - 0.5 * dx, xmax + 0.5 * dx, nbin + 1),
            np.linspace(ymin - 0.5 * dy, ymax + 0.5 * dy, nbin + 1),
        ],
    )
    sigma_x = bx / dx
    sigma_y = by / dy
    fhat = gaussian_filter(hist / (len(xv) * dx * dy), sigma=(sigma_x, sigma_y), mode="constant")
    return x1, x2, fhat


def _get_panel_setup(
    df: pd.DataFrame,
    type_cols: list[str] | None,
    extra_args: dict[str, Any],
    theme: str | ThemeConfig,
    key_position: str,
    auto_text: bool,
) -> tuple[mpl.figure.Figure, dict[Any, mpl.axes.Axes], ThemeConfig, list[tuple[Any, ...]], list[str]]:
    if not type_cols:
        panel_keys: list[tuple[Any, ...]] = [("default",)]
        panel_labels = ["default"]
        fig, axes_map, cfg = create_facet_figure(
            panels=None,
            coord="cartesian",
            theme=theme,
            key_position=key_position,
            extra_args=extra_args,
            auto_text=auto_text,
        )
        return fig, axes_map, cfg, panel_keys, panel_labels

    if len(type_cols) == 1:
        t0 = type_cols[0]
        vals = (
            list(df[t0].cat.categories)
            if isinstance(df[t0].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(df[t0].dropna().tolist()))
        )
        panel_keys = [(v,) for v in vals]
        panel_labels = [str(v) for v in vals]
        nrow = extra_args.get("nrow")
        ncol = extra_args.get("ncol")
    else:
        t0, t1 = type_cols[0], type_cols[1]
        v0 = (
            list(df[t0].cat.categories)
            if isinstance(df[t0].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(df[t0].dropna().tolist()))
        )
        v1 = (
            list(df[t1].cat.categories)
            if isinstance(df[t1].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(df[t1].dropna().tolist()))
        )
        panel_keys = [(a, b) for a in v0 for b in v1]
        panel_labels = [f"{a} | {b}" for a, b in panel_keys]
        nrow = extra_args.get("nrow", len(v0))
        ncol = extra_args.get("ncol", len(v1))

    fig, axes_map, cfg = create_facet_figure(
        panels=panel_labels,
        nrow=nrow,
        ncol=ncol,
        wd_layout=(type_cols == ["wd"]),
        wd_res=int(extra_args.get("wd_res", extra_args.get("wd.res", 8))),
        coord="cartesian",
        theme=theme,
        key_position=key_position,
        sharex=True,
        sharey=True,
        extra_args=extra_args,
        auto_text=auto_text,
    )
    return fig, axes_map, cfg, panel_keys, panel_labels


def _filter_panel_df(df: pd.DataFrame, type_cols: list[str] | None, key_tuple: tuple[Any, ...]) -> pd.DataFrame:
    if not type_cols:
        return df
    if len(type_cols) == 1:
        return df[df[type_cols[0]] == key_tuple[0]]
    return df[(df[type_cols[0]] == key_tuple[0]) & (df[type_cols[1]] == key_tuple[1])]


def _scatter_scatter(
    mydata: pd.DataFrame,
    x: str,
    y: str,
    z: str | None,
    group: list[str] | None,
    type_cols: list[str] | None,
    cols: Any,
    theme: str | ThemeConfig,
    plot_type: str,
    smooth: bool,
    spline: bool,
    linear: bool,
    ci: bool,
    mod_line: bool,
    windflow: dict[str, Any],
    log_x: bool,
    log_y: bool,
    ref_x: Any,
    ref_y: Any,
    key_position: str,
    key_title: Any,
    key_columns: int | None,
    limits: Sequence[float] | None,
    trans: bool | str,
    auto_text: bool,
    extra_args: dict[str, Any],
    cut_kwargs: dict[str, Any],
) -> tuple[mpl.figure.Figure, pd.DataFrame, pd.DataFrame | None]:
    has_z = z is not None
    group_col = group[0] if group else None
    has_group = group_col is not None

    df = cutData(mydata, type=type_cols, **cut_kwargs)
    if has_group and group_col is not None:
        df = cutData(df, type=group_col, **cut_kwargs)

    if has_z:
        n_groups = 1
        group_levels: list[Any] = ["all"]
        if cols == "hue":
            cols = "default"
    elif has_group and group_col is not None:
        if isinstance(df[group_col].dtype, pd.CategoricalDtype):
            group_levels = list(df[group_col].cat.categories)
        else:
            group_levels = list(dict.fromkeys(df[group_col].dropna().tolist()))
        n_groups = max(1, len(group_levels))
    else:
        n_groups = 1
        group_levels = ["all"]

    my_colors = resolve_colour_opts(cols, n=n_groups)
    pt_size = float(extra_args.get("size", 1.0)) * 22.0
    pt_alpha = extra_args.get("alpha", 1.0)
    pt_alpha = 1.0 if pt_alpha is None or (isinstance(pt_alpha, float) and math.isnan(pt_alpha)) else float(pt_alpha)
    ln_width = float(extra_args.get("linewidth", 1.0))
    ln_style = resolve_linetype(extra_args.get("linetype", 1))
    user_shape = extra_args.get("shape")

    eff_key_pos = "none" if (n_groups == 1 and not has_z) else key_position
    fig, axes_map, cfg, panel_keys, panel_labels = _get_panel_setup(
        df, type_cols, extra_args, theme, eff_key_pos, auto_text
    )

    mappable = None
    if has_z and z is not None:
        pal = resolve_colour_opts(cols, n=200)
        cmap = ListedColormap(pal)
        zv = df[z].to_numpy(dtype=np.float64)
        fin = zv[np.isfinite(zv)]
        vmin, vmax = (float(limits[0]), float(limits[1])) if limits is not None else (
            (float(np.min(fin)), float(np.max(fin))) if len(fin) else (0.0, 1.0)
        )
        if vmin == vmax:
            vmax = vmin + 1.0
        norm = LogNorm(vmin=max(vmin, 1e-9), vmax=max(vmax, 1e-8), clip=True) if (trans is True or trans == "log10") else Normalize(vmin=vmin, vmax=vmax, clip=True)
        mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])

    lm_table = _compute_lm_table(df, x, y, group_col if has_group else None, type_cols) if linear else None

    is_date_x = _is_date_series(df[x])
    x_axis_type = _axis_type_for_series(df[x])
    y_axis_type = _axis_type_for_series(df[y])

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        sub = _filter_panel_df(df, type_cols, key_tuple)
        sub_xy = sub.dropna(subset=[x, y])

        if has_z and z is not None and mappable is not None:
            sub_z = sub_xy.dropna(subset=[z])
            xv, yv, zv = sub_z[x], sub_z[y], sub_z[z].to_numpy(dtype=np.float64)
            marker = _r_shape_to_mpl(user_shape if user_shape is not None else 16)
            if plot_type in ("p", "b", "s", "S", "spline"):
                ax.scatter(xv, yv, c=zv, cmap=mappable.cmap, norm=mappable.norm, s=pt_size, alpha=pt_alpha, marker=marker, zorder=3)
            if plot_type in ("l", "b"):
                ax.plot(xv, yv, color=my_colors[0], linewidth=ln_width, linestyle=ln_style, alpha=pt_alpha, zorder=2)
        elif has_group and group_col is not None:
            for g_i, glvl in enumerate(group_levels):
                gsub = sub_xy[sub_xy[group_col] == glvl]
                if gsub.empty:
                    continue
                gcol = my_colors[g_i % len(my_colors)]
                if user_shape is not None:
                    sh_seq = [user_shape] if not isinstance(user_shape, (list, tuple)) else list(user_shape)
                    gshape = _r_shape_to_mpl(sh_seq[g_i % len(sh_seq)])
                else:
                    gshape = _R_SHAPES[g_i % len(_R_SHAPES)]
                if plot_type in ("p", "b", "s", "S", "spline"):
                    ax.scatter(gsub[x], gsub[y], color=gcol, s=pt_size, alpha=pt_alpha, marker=gshape, zorder=3)
                if plot_type in ("l", "b"):
                    ax.plot(gsub[x], gsub[y], color=gcol, linewidth=ln_width, linestyle=ln_style, alpha=pt_alpha, zorder=2)
                if linear:
                    _draw_lm_line_and_ci(ax, gsub, x, y, color=gcol, fill_color=gcol, ci=ci)
        else:
            marker = _r_shape_to_mpl(user_shape if user_shape is not None else 16)
            if plot_type in ("p", "b", "s", "S", "spline"):
                ax.scatter(sub_xy[x], sub_xy[y], color=my_colors[0], s=pt_size, alpha=pt_alpha, marker=marker, zorder=3)
            if plot_type in ("l", "b"):
                ax.plot(sub_xy[x], sub_xy[y], color=my_colors[0], linewidth=ln_width, linestyle=ln_style, alpha=pt_alpha, zorder=2)

        if smooth:
            _draw_smooth_line(ax, sub_xy, x, y, color="#333333", ci=ci)
        if spline or plot_type in ("s", "S", "spline"):
            _draw_smooth_line(ax, sub_xy, x, y, color="#333333", ci=False, linewidth=ln_width)

        if linear and not has_group:
            _draw_lm_line_and_ci(ax, sub_xy, x, y, color="black", fill_color="grey", ci=ci)

        if linear and lm_table is not None:
            sub_lm = _filter_panel_df(lm_table, type_cols, key_tuple)
            for _, lrow in sub_lm.iterrows():
                g_idx = int(lrow.get("g_idx", 1))
                sign_s = "+" if lrow["intercept"] >= 0 else ""
                txt = f"{y}={lrow['slope']:.2f}[{x}]{sign_s}{lrow['intercept']:.2f} R²={lrow['r.squared']:.2f}"
                txt_col = "black"
                if has_group and group_col is not None and lrow[group_col] in group_levels:
                    txt_col = my_colors[group_levels.index(lrow[group_col]) % len(my_colors)]
                ax.text(
                    0.025,
                    0.96 - (g_idx - 1) * 0.06,
                    txt,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color=txt_col,
                    zorder=5,
                )

        if mod_line:
            _add_mod_lines(ax)

        if windflow["windflow"] and "ws" in sub_xy.columns and "wd" in sub_xy.columns:
            wf_sub = sub_xy.dropna(subset=["ws", "wd"])
            wf_sub = wf_sub[wf_sub["ws"] > 0]
            if not wf_sub.empty:
                max_ws = float(wf_sub["ws"].max()) or 1.0
                xr = ax.get_xlim()
                yr = ax.get_ylim()
                scale_x = (xr[1] - xr[0]) * 0.04
                scale_y = (yr[1] - yr[0]) * 0.04
                ang = np.deg2rad(-wf_sub["wd"].to_numpy(dtype=np.float64) - 90.0)
                lens = wf_sub["ws"].to_numpy(dtype=np.float64) / max_ws
                for x0, y0, lval, a in zip(wf_sub[x], wf_sub[y], lens, ang):
                    dx, dy = lval * scale_x * math.cos(a), lval * scale_y * math.sin(a)
                    ax.add_patch(
                        FancyArrowPatch(
                            (x0, y0),
                            (x0 + dx, y0 + dy),
                            arrowstyle="-|>,head_length=3,head_width=2",
                            color=_r_color_to_mpl(windflow.get("colour", "black")),
                            linewidth=float(windflow.get("linewidth", 0.5)),
                            zorder=4,
                        )
                    )

        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x", axis_type=x_axis_type)
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y", axis_type=y_axis_type)

        if log_x:
            ax.set_xscale("log")
        elif is_date_x:
            _apply_date_axis(
                ax,
                date_breaks=extra_args.get("date_breaks", extra_args.get("date.breaks")),
                date_format=extra_args.get("date_format", extra_args.get("date.format")),
            )
        if log_y:
            ax.set_yscale("log")

        if extra_args.get("xlim") is not None:
            ax.set_xlim(extra_args["xlim"])
        if extra_args.get("ylim") is not None:
            ax.set_ylim(extra_args["ylim"])

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", x), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", y), auto_text=auto_text)
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            fig.supylabel(ylab)

    if has_z and mappable is not None:
        add_openair_colorbar(
            fig, mappable, axes=ax_list, key_position=key_position, title=key_title, theme=theme, auto_text=auto_text
        )
    elif has_group and n_groups >= 1:
        handles = []
        for g_i, _ in enumerate(group_levels):
            gcol = my_colors[g_i % len(my_colors)]
            if user_shape is not None:
                sh_seq = [user_shape] if not isinstance(user_shape, (list, tuple)) else list(user_shape)
                gshape = _r_shape_to_mpl(sh_seq[g_i % len(sh_seq)])
            else:
                gshape = _R_SHAPES[g_i % len(_R_SHAPES)]
            handles.append(Line2D([0], [0], color=gcol, marker=gshape, linestyle="-" if plot_type in ("l", "b") else "None", markersize=6))
        add_openair_legend(
            fig,
            handles,
            [str(lv) for lv in group_levels],
            key_position=key_position,
            title=key_title,
            ncol=key_columns,
            theme=theme,
            auto_text=auto_text,
            loc={
                "right": "outside center right",
                "left": "outside center left",
                "top": "outside upper center",
                "bottom": "outside lower center",
            }.get(key_position, "outside center right"),
        )

    fit_out = None
    if lm_table is not None:
        drop_c = [c for c in ("g_idx",) if c in lm_table.columns]
        fit_out = lm_table.drop(columns=drop_c).reset_index(drop=True)

    return fig, df.reset_index(drop=True), fit_out


def _scatter_hexbin(
    mydata: pd.DataFrame,
    x: str,
    y: str,
    type_cols: list[str] | None,
    cols: Any,
    theme: str | ThemeConfig,
    border: Any,
    linear: bool,
    ci: bool,
    mod_line: bool,
    log_x: bool,
    log_y: bool,
    ref_x: Any,
    ref_y: Any,
    key_position: str,
    key_title: Any,
    trans: bool | str,
    auto_text: bool,
    extra_args: dict[str, Any],
    cut_kwargs: dict[str, Any],
) -> tuple[mpl.figure.Figure, pd.DataFrame, pd.DataFrame | None]:
    df = cutData(mydata, type=type_cols, **cut_kwargs)
    if cols == "hue":
        cols = "default"
    pal = resolve_colour_opts(cols, n=200)
    cmap = ListedColormap(pal)

    fig, axes_map, cfg, panel_keys, panel_labels = _get_panel_setup(
        df, type_cols, extra_args, theme, key_position, auto_text
    )

    bins = int(extra_args.get("bins", 30))
    edge_col = "none" if (border is None or (isinstance(border, float) and math.isnan(border))) else _r_color_to_mpl(border)
    lm_table = _compute_lm_table(df, x, y, None, type_cols) if linear else None

    use_log_bins = trans is True or trans == "log10" or trans is False
    hb_mappable = None
    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        sub = _filter_panel_df(df, type_cols, key_tuple).dropna(subset=[x, y])
        if not sub.empty:
            hb = ax.hexbin(
                sub[x].to_numpy(dtype=np.float64),
                sub[y].to_numpy(dtype=np.float64),
                gridsize=bins,
                mincnt=1,
                cmap=cmap,
                edgecolors=edge_col,
                bins="log" if use_log_bins else None,
                xscale="log" if log_x else "linear",
                yscale="log" if log_y else "linear",
                zorder=2,
            )
            hb_mappable = hb
        if linear:
            _draw_lm_line_and_ci(ax, sub, x, y, color="black", fill_color="grey", ci=ci)
        if mod_line:
            _add_mod_lines(ax)
        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x")
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y")
        if extra_args.get("xlim") is not None:
            ax.set_xlim(extra_args["xlim"])
        if extra_args.get("ylim") is not None:
            ax.set_ylim(extra_args["ylim"])

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", x), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", y), auto_text=auto_text)
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            fig.supylabel(ylab)

    if hb_mappable is not None:
        add_openair_colorbar(
            fig, hb_mappable, axes=ax_list, key_position=key_position, title=key_title, theme=theme, auto_text=auto_text
        )

    fit_out = None
    if lm_table is not None:
        drop_c = [c for c in ("g_idx",) if c in lm_table.columns]
        fit_out = lm_table.drop(columns=drop_c).reset_index(drop=True)

    return fig, df.reset_index(drop=True), fit_out


def _smooth_level_grid(df: pd.DataFrame, z: str, k: int, dist: float) -> pd.DataFrame:
    sub = df[["xgrid", "ygrid", z]].dropna()
    if len(sub) < 4:
        return sub
    res = 201
    gx = sub["xgrid"].to_numpy(dtype=np.float64)
    gy = sub["ygrid"].to_numpy(dtype=np.float64)
    gz = sub[z].to_numpy(dtype=np.float64)

    xseq = np.linspace(float(np.min(gx)), float(np.max(gx)), res)
    yseq = np.linspace(float(np.min(gy)), float(np.max(gy)), res)
    xx, yy = np.meshgrid(xseq, yseq, indexing="ij")
    pts_grid = np.column_stack([xx.ravel(), yy.ravel()])

    # Fit smooth TPS surface in unit-scaled coordinates
    x_span = max(float(np.max(gx) - np.min(gx)), 1e-12)
    y_span = max(float(np.max(gy) - np.min(gy)), 1e-12)
    pts_norm = np.column_stack([(gx - np.min(gx)) / x_span, (gy - np.min(gy)) / y_span])
    grid_norm = np.column_stack([(pts_grid[:, 0] - np.min(gx)) / x_span, (pts_grid[:, 1] - np.min(gy)) / y_span])

    rbf = RBFInterpolator(pts_norm, gz, kernel="thin_plate_spline", smoothing=max(0.1, float(len(sub)) / max(1, k)))
    z_pred = rbf(grid_norm)

    tree = cKDTree(pts_norm)
    dists, _ = tree.query(grid_norm)
    z_pred[dists > dist] = np.nan

    return pd.DataFrame({"xgrid": pts_grid[:, 0], "ygrid": pts_grid[:, 1], z: z_pred})


def _scatter_level(
    mydata: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    type_cols: list[str] | None,
    cols: Any,
    theme: str | ThemeConfig,
    statistic: str,
    smooth: bool,
    mod_line: bool,
    x_inc: float | None,
    y_inc: float | None,
    limits: Sequence[float] | None,
    log_x: bool,
    log_y: bool,
    ref_x: Any,
    ref_y: Any,
    key_position: str,
    key_title: Any,
    trans: bool | str,
    k: int | None,
    dist: float,
    auto_text: bool,
    extra_args: dict[str, Any],
    cut_kwargs: dict[str, Any],
) -> tuple[mpl.figure.Figure, pd.DataFrame]:
    df = cutData(mydata, type=type_cols, **cut_kwargs)

    def _pretty_gap(arr: pd.Series) -> float:
        vals = arr.dropna().to_numpy(dtype=np.float64)
        p = _r_pretty(float(np.min(vals)), float(np.max(vals)), n=100)
        return float(p[1] - p[0]) if len(p) >= 2 else 1.0

    if x_inc is None:
        x_inc = _pretty_gap(df[x])
    if y_inc is None:
        y_inc = _pretty_gap(df[y])

    df = df.copy()
    df["xgrid"] = round_any(df[x].to_numpy(dtype=np.float64), float(x_inc))
    df["ygrid"] = round_any(df[y].to_numpy(dtype=np.float64), float(y_inc))

    agg_cols = ["xgrid", "ygrid"] + (type_cols or [])
    if len(df[["xgrid", "ygrid"]].drop_duplicates()) != len(df):
        if statistic == "frequency":
            df = df.groupby(agg_cols, observed=True, as_index=False)[z].count()
        elif statistic == "median":
            df = df.groupby(agg_cols, observed=True, as_index=False)[z].median()
        else:
            df = df.groupby(agg_cols, observed=True, as_index=False)[z].mean()

    if smooth:
        k_val = 10 if k is None else int(k)
        df = map_type(df, type_cols, lambda sub: _smooth_level_grid(sub, z=z, k=k_val, dist=dist), row_bind=True)

    if cols == "hue":
        cols = "default"
    pal = resolve_colour_opts(cols, n=200)
    cmap = ListedColormap(pal).with_extremes(bad=(0.0, 0.0, 0.0, 0.0))

    z_vals = df[z].to_numpy(dtype=np.float64)
    fin = z_vals[np.isfinite(z_vals)]
    if limits is not None:
        vmin, vmax = float(limits[0]), float(limits[1])
        df[z] = np.clip(df[z], vmin, vmax)
    elif len(fin):
        vmin, vmax = float(np.min(fin)), float(np.max(fin))
    else:
        vmin, vmax = 0.0, 1.0
    if vmin == vmax:
        vmax = vmin + 1.0
    norm = LogNorm(vmin=max(vmin, 1e-9), vmax=max(vmax, 1e-8), clip=True) if (trans is True or trans == "log10") else Normalize(vmin=vmin, vmax=vmax, clip=True)
    mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])

    fig, axes_map, cfg, panel_keys, panel_labels = _get_panel_setup(
        df, type_cols, extra_args, theme, key_position, auto_text
    )

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        sub = _filter_panel_df(df, type_cols, key_tuple)
        piv = sub.pivot_table(index="ygrid", columns="xgrid", values=z, aggfunc="mean")
        if not piv.empty:
            xs = piv.columns.to_numpy(dtype=np.float64)
            ys = piv.index.to_numpy(dtype=np.float64)
            dx = float(np.min(np.diff(np.sort(xs)))) if len(xs) > 1 else float(x_inc)
            dy = float(np.min(np.diff(np.sort(ys)))) if len(ys) > 1 else float(y_inc)
            ax.imshow(
                piv.to_numpy(dtype=np.float64),
                origin="lower",
                extent=(float(xs.min() - 0.5 * dx), float(xs.max() + 0.5 * dx), float(ys.min() - 0.5 * dy), float(ys.max() + 0.5 * dy)),
                aspect="auto",
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
                zorder=2,
            )
        if mod_line:
            _add_mod_lines(ax)
        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x")
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y")
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        if extra_args.get("xlim") is not None:
            ax.set_xlim(extra_args["xlim"])
        if extra_args.get("ylim") is not None:
            ax.set_ylim(extra_args["ylim"])

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", x), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", y), auto_text=auto_text)
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            fig.supylabel(ylab)

    add_openair_colorbar(
        fig, mappable, axes=ax_list, key_position=key_position, title=key_title, theme=theme, auto_text=auto_text
    )

    return fig, df.reset_index(drop=True)


def _scatter_density(
    mydata: pd.DataFrame,
    x: str,
    y: str,
    type_cols: list[str] | None,
    cols: Any,
    theme: str | ThemeConfig,
    mod_line: bool,
    log_x: bool,
    log_y: bool,
    ref_x: Any,
    ref_y: Any,
    key_position: str,
    key_title: Any,
    trans: bool | str,
    auto_text: bool,
    extra_args: dict[str, Any],
    cut_kwargs: dict[str, Any],
) -> tuple[mpl.figure.Figure, pd.DataFrame]:
    df = cutData(mydata, type=type_cols, **cut_kwargs)
    if cols == "hue":
        cols = "default"

    def _kde_df(sub: pd.DataFrame) -> pd.DataFrame:
        xy = sub[[x, y]].dropna()
        xv = xy[x].to_numpy(dtype=np.float64)
        yv = xy[y].to_numpy(dtype=np.float64)
        mask = np.isfinite(xv) & np.isfinite(yv)
        xv, yv = xv[mask], yv[mask]
        x1, x2, fhat = _bkde2d(xv, yv, nbin=256)
        z_mat = fhat * len(xv)
        z_max = float(np.max(z_mat)) if z_mat.size else 0.0
        z_mat = np.where(z_mat < z_max * 0.001, np.nan, z_mat)
        gx, gy = np.meshgrid(x1, x2, indexing="ij")
        return pd.DataFrame({"x": gx.ravel(), "y": gy.ravel(), "z": z_mat.ravel()})

    grid_data = map_type(df, type_cols, _kde_df, row_bind=True)
    pal = resolve_colour_opts(cols, n=200)
    cmap = ListedColormap(pal).with_extremes(bad=(0.0, 0.0, 0.0, 0.0))

    zv = grid_data["z"].to_numpy(dtype=np.float64)
    fin = zv[np.isfinite(zv)]
    vmin, vmax = (float(np.min(fin)), float(np.max(fin))) if len(fin) else (0.0, 1.0)
    if vmin == vmax:
        vmax = vmin + 1.0
    norm = LogNorm(vmin=max(vmin, 1e-9), vmax=max(vmax, 1e-8), clip=True) if (trans is True or trans == "log10") else Normalize(vmin=vmin, vmax=vmax, clip=True)
    mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])

    fig, axes_map, cfg, panel_keys, panel_labels = _get_panel_setup(
        grid_data, type_cols, extra_args, theme, key_position, auto_text
    )

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        sub = _filter_panel_df(grid_data, type_cols, key_tuple)
        x1 = np.sort(sub["x"].unique())
        x2 = np.sort(sub["y"].unique())
        z_img = sub["z"].to_numpy(dtype=np.float64).reshape((len(x1), len(x2))).T
        ax.imshow(
            z_img,
            origin="lower",
            extent=(float(x1[0]), float(x1[-1]), float(x2[0]), float(x2[-1])),
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="bilinear",
            zorder=2,
        )
        if mod_line:
            _add_mod_lines(ax)
        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x")
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y")
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        if extra_args.get("xlim") is not None:
            ax.set_xlim(extra_args["xlim"])
        if extra_args.get("ylim") is not None:
            ax.set_ylim(extra_args["ylim"])

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", x), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", y), auto_text=auto_text)
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            fig.supylabel(ylab)

    add_openair_colorbar(
        fig, mappable, axes=ax_list, key_position=key_position, title=key_title, theme=theme, auto_text=auto_text
    )

    return fig, grid_data.reset_index(drop=True)


def scatterPlot(
    mydata: pd.DataFrame,
    x: str = "nox",
    y: str = "no2",
    z: str | None = None,
    method: str = "scatter",
    group: str | Sequence[str] | None = None,
    avg_time: str = "default",
    data_thresh: float = 0.0,
    statistic: str = "mean",
    percentile: float | None = None,
    type: str | Sequence[str] | None = None,
    smooth: bool = False,
    spline: bool = False,
    linear: bool = False,
    ci: bool = True,
    mod_line: bool = False,
    cols: str | Sequence[str] | dict[str, Any] = _Missing("hue"),  # type: ignore[assignment]
    theme: str | ThemeConfig = "default",
    plot_type: str = "p",
    key_title: str | None = _Missing(None),  # type: ignore[assignment]
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    log_x: bool = False,
    log_y: bool = False,
    x_inc: float | None = None,
    y_inc: float | None = None,
    limits: Sequence[float] | None = None,
    trans: bool | str = False,
    windflow: bool | dict[str, Any] | None = None,
    ref_x: Any = None,
    ref_y: Any = None,
    k: int | None = None,
    dist: float = 0.02,
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::scatterPlot`` — scatter, hexbin, level, and 2D density plots."""
    del key_rows  # accepted for R signature compatibility
    extra_args = dict(kwargs)

    type_cols = normalise_type(type)
    check_type(type_cols, max_types=2)

    if isinstance(group, float) and math.isnan(group):
        group_cols = None
    else:
        group_cols = normalise_type(group)

    if isinstance(z, float) and math.isnan(z):
        z = None

    key_position = check_key_position(key_position, key)

    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "seq")

    missing_kt = isinstance(key_title, _Missing)
    kt_val: Any = group_cols[0] if (missing_kt and group_cols) else (None if missing_kt else key_title)
    kt_val = _check_key_header(kt_val, extra_args)

    if method not in ("scatter", "hexbin", "level", "density"):
        raise ValueError(f"`method` must be one of ('scatter', 'hexbin', 'level', 'density'), got {method!r}.")
    if plot_type not in ("p", "l", "b", "s", "S", "spline"):
        raise ValueError(f"`plot_type` must be one of ('p', 'l', 'b', 's', 'S', 'spline'), got {plot_type!r}.")
    if z is None and method == "level":
        raise ValueError("Need to specify `z` when using `method = 'level'`.")
    if group_cols and type_cols and any(g in type_cols for g in group_cols):
        raise ValueError("Can't have `group` also in `type`.")

    wf_opts = resolve_windflow_opts(windflow)
    cut_kwargs = {
        k_name: extra_args[k_name]
        for k_name in (
            "hemisphere", "n_levels", "wd_res", "start_day", "start_season", "local_tz", "latitude", "longitude", "drop"
        )
        if k_name in extra_args
    }

    # Prepare data
    df = mydata.copy()
    types_all = (type_cols or []) + (group_cols or [])
    if avg_time != "default":
        df = cutData(df, type=types_all or None, **cut_kwargs)
        df = timeAverage(
            df,
            avg_time=avg_time,
            data_thresh=data_thresh,
            statistic=statistic,
            type=types_all or None,
            percentile=percentile,
        )

    req_vars: list[str] = [x, y]
    if any(t in date_types for t in (type_cols or [])) or avg_time != "default":
        req_vars.append("date")
    if group_cols:
        if any(g in date_types for g in group_cols) or avg_time != "default" or any(t in date_types for t in (type_cols or [])):
            req_vars.append("date")
        for g in group_cols:
            if g not in date_types:
                req_vars.append(g)
    if wf_opts["windflow"]:
        req_vars.extend(["wd", "ws"])
    if z is not None:
        req_vars.append(z)
    req_vars = list(dict.fromkeys(req_vars))

    cand_num = [x, y] + ([z] if z is not None else []) + (["wd", "ws"] if wf_opts["windflow"] else [])
    numeric_vars = [v for v in cand_num if v in df.columns and not _is_date_series(df[v])]

    df = check_prep(df, req_vars, type_arg=type_cols, remove_calms=True, require_data=True)
    df = check_numeric(df, numeric_vars)

    if log_x:
        df = df[df[x].notna() & (df[x] > 0)].copy()
    if log_y:
        df = df[df[y].notna() & (df[y] > 0)].copy()

    if missing_kt:
        if method == "scatter":
            kt_val = z if z is not None else (group_cols[0] if group_cols else None)
        elif method == "hexbin":
            kt_val = "count"
        elif method == "level":
            kt_val = z
        else:
            kt_val = "intensity"

    fit_out: pd.DataFrame | None = None
    if method == "scatter":
        fig, out_df, fit_out = _scatter_scatter(
            df, x, y, z, group_cols, type_cols, cols_val, theme, plot_type,
            smooth, spline, linear, ci, mod_line, wf_opts, log_x, log_y,
            ref_x, ref_y, key_position, kt_val, key_columns, limits, trans,
            auto_text, extra_args, cut_kwargs,
        )
    elif method == "hexbin":
        fig, out_df, fit_out = _scatter_hexbin(
            df, x, y, type_cols, cols_val, theme, extra_args.get("border"),
            linear, ci, mod_line, log_x, log_y, ref_x, ref_y, key_position,
            kt_val, trans, auto_text, extra_args, cut_kwargs,
        )
    elif method == "level":
        fig, out_df = _scatter_level(
            df, x, y, z or "", type_cols, cols_val, theme, statistic, smooth,
            mod_line, x_inc, y_inc, limits, log_x, log_y, ref_x, ref_y,
            key_position, kt_val, trans, k, dist, auto_text, extra_args, cut_kwargs,
        )
    else:
        fig, out_df = _scatter_density(
            df, x, y, type_cols, cols_val, theme, mod_line, log_x, log_y,
            ref_x, ref_y, key_position, kt_val, trans, auto_text, extra_args, cut_kwargs,
        )

    if plot:
        fig.canvas.draw()

    return OpenairResult(plot=fig, data=out_df, call="scatterPlot", fit=fit_out if linear else None)
