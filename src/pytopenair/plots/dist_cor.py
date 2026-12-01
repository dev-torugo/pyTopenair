"""Port of ``openair/R/distPlot.R`` and ``openair/R/corPlot.R``."""

from __future__ import annotations

import math
from typing import Any, Sequence
import warnings

import matplotlib as mpl
from matplotlib.collections import PatchCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import cut_plot_breaks, quickText, resolve_break_opts, resolve_colour_opts
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    add_openair_colorbar,
    add_openair_legend,
    add_ref_lines,
    apply_openair_style,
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
    normalise_type,
)
from pytopenair.utils.cut_data import cutData


class _Missing:
    def __init__(self, default: Any) -> None:
        self.default = default

    def __repr__(self) -> str:
        return repr(self.default)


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


def distPlot(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    method: str = "histogram",
    binwidth: float | None = None,
    bins: int = 30,
    position: str | None = None,
    log: bool = False,
    group: str | Sequence[str] | None = None,
    type: str | Sequence[str] | None = None,
    cols: str | Sequence[str] | dict[str, Any] = _Missing("hue"),  # type: ignore[assignment]
    theme: str | ThemeConfig = "default",
    key_title: str | None = _Missing(None),  # type: ignore[assignment]
    key_position: str = "top",
    key_columns: int | None = None,
    key_rows: int | None = None,
    ref_x: Any = None,
    ref_y: Any = None,
    auto_text: bool = True,
    plot: bool = True,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::distPlot`` — histogram, freqpoly, density, and ECDF plots."""
    del key_rows  # accepted for R signature compatibility
    extra_args = dict(kwargs)

    type_list = normalise_type(type)
    group_list = normalise_type(group)
    key_position = check_key_position(key_position, key=None)

    if method not in ("histogram", "freqpoly", "density", "ecdf"):
        raise ValueError(f"`method` must be one of ('histogram', 'freqpoly', 'density', 'ecdf'), got {method!r}.")
    if position is not None and position not in ("identity", "stack", "fill", "dodge"):
        raise ValueError(f"`position` must be one of ('identity', 'stack', 'fill', 'dodge'), got {position!r}.")

    pol_list = [pollutant] if isinstance(pollutant, str) else list(pollutant)
    if len(pol_list) > 1 and type_list is not None and len(type_list) > 1:
        raise ValueError("In `distPlot`, cannot have more than one `pollutant` and two `type`s.")

    if method == "ecdf":
        position = "identity"
    if method == "density" and (position or "identity") == "dodge":
        position = "identity"

    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "qual")

    missing_kt = isinstance(key_title, _Missing)
    kt_val: Any = (group_list[0] if group_list else None) if missing_kt else key_title
    kt_val = _check_key_header(kt_val, extra_args)

    pos_eff = position or ("stack" if method == "histogram" else "identity")
    if method == "ecdf":
        default_ylab = "ECDF"
    elif pos_eff == "fill":
        default_ylab = "Proportion"
    elif method == "density" and pos_eff == "identity":
        default_ylab = "Density"
    else:
        default_ylab = "Count"
    default_xlab = ", ".join(pol_list)

    linetype = resolve_linetype(extra_args.get("linetype", 1))
    linewidth = float(extra_args.get("linewidth", 0.5))
    alpha_val = float(extra_args.get("alpha", 0.25))
    border_col = _r_color_to_mpl(extra_args.get("border")) if "border" in extra_args else None

    # Build variable list for check_prep
    req_vars: list[str] = list(pol_list)
    if any(t in date_types for t in ((type_list or []) + (group_list or []))):
        req_vars.append("date")
    if type_list:
        req_vars.extend([t for t in type_list if t not in date_types])
    if group_list:
        req_vars.extend([g for g in group_list if g not in date_types])
    req_vars = list(dict.fromkeys(req_vars))

    all_cond = (type_list or []) + (group_list or [])
    df = check_prep(mydata, req_vars, type_arg=all_cond or None, require_data=True)
    df = check_numeric(df, pol_list)

    id_vars = [c for c in df.columns if c not in pol_list]
    df_long = df.melt(id_vars=id_vars, value_vars=pol_list, var_name="pollutant", value_name="x")
    df_long["pollutant"] = pd.Categorical(df_long["pollutant"], categories=pol_list, ordered=False)

    orig_type_raw = list(type_list) if type_list else []
    if len(pol_list) > 1:
        type_list = ["pollutant"] + (type_list or [])
    check_type(type_list, max_types=2)

    type_cols: list[str] | None = None
    if type_list:
        type_cols = ["type"] if len(type_list) == 1 else ["type_y", "type_x"]

    if not group_list:
        group_arg = "pollutant"
        if missing_kt:
            kt_val = None
    else:
        group_arg = group_list[0]

    cut_kwargs = {
        k: extra_args[k]
        for k in (
            "hemisphere", "n_levels", "wd_res", "start_day", "start_season", "local_tz", "latitude", "longitude", "drop"
        )
        if k in extra_args
    }
    if type_list:
        df_long = cutData(df_long, type=type_list, names=type_cols, **cut_kwargs)
    df_long = cutData(df_long, type=group_arg, names="group", **cut_kwargs)
    if "pollutant" in df_long.columns:
        df_long = df_long.drop(columns=["pollutant"])

    group_levels = (
        list(df_long["group"].cat.categories)
        if isinstance(df_long["group"].dtype, pd.CategoricalDtype)
        else list(dict.fromkeys(df_long["group"].dropna().tolist()))
    )
    n_groups = max(1, len(group_levels))
    pal = resolve_colour_opts(cols_val, n=n_groups)
    grp_colors = {lv: pal[i % len(pal)] for i, lv in enumerate(group_levels)}

    eff_key_pos = "none" if n_groups <= 1 else key_position
    if not type_cols:
        panel_keys: list[tuple[Any, ...]] = [("default",)]
        panel_labels = ["default"]
        fig, axes_map, cfg = create_facet_figure(
            panels=None,
            coord="cartesian",
            theme=theme,
            key_position=eff_key_pos,
            extra_args=extra_args,
            auto_text=auto_text,
        )
    elif len(type_cols) == 1:
        t0 = type_cols[0]
        vals = (
            list(df_long[t0].cat.categories)
            if isinstance(df_long[t0].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(df_long[t0].dropna().tolist()))
        )
        panel_keys = [(v,) for v in vals]
        panel_labels = [str(v) for v in vals]
        fig, axes_map, cfg = create_facet_figure(
            panels=panel_labels,
            nrow=extra_args.get("nrow"),
            ncol=extra_args.get("ncol"),
            wd_layout=(orig_type_raw == ["wd"]),
            wd_res=int(extra_args.get("wd_res", extra_args.get("wd.res", 8))),
            coord="cartesian",
            theme=theme,
            key_position=eff_key_pos,
            sharex=True,
            sharey=True,
            extra_args=extra_args,
            auto_text=auto_text,
        )
    else:
        t0, t1 = type_cols[0], type_cols[1]
        v0 = (
            list(df_long[t0].cat.categories)
            if isinstance(df_long[t0].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(df_long[t0].dropna().tolist()))
        )
        v1 = (
            list(df_long[t1].cat.categories)
            if isinstance(df_long[t1].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(df_long[t1].dropna().tolist()))
        )
        panel_keys = [(a, b) for a in v0 for b in v1]
        panel_labels = [f"{a} | {b}" for a, b in panel_keys]
        fig, axes_map, cfg = create_facet_figure(
            panels=panel_labels,
            nrow=extra_args.get("nrow", len(v0)),
            ncol=extra_args.get("ncol", len(v1)),
            coord="cartesian",
            theme=theme,
            key_position=eff_key_pos,
            sharex=True,
            sharey=True,
            extra_args=extra_args,
            auto_text=auto_text,
        )

    # Common bin edges across panels for histogram / freqpoly
    all_x = df_long["x"].dropna().to_numpy(dtype=np.float64)
    if log:
        all_x = all_x[all_x > 0]
    if len(all_x) == 0:
        raise ValueError("No valid data to plot.")

    if log:
        lo_x, hi_x = math.log10(float(np.min(all_x))), math.log10(float(np.max(all_x)))
        if binwidth is not None:
            edges = 10.0 ** np.arange(lo_x, hi_x + float(binwidth), float(binwidth))
        else:
            edges = 10.0 ** np.linspace(lo_x, hi_x, int(bins) + 1)
    else:
        lo_x, hi_x = float(np.min(all_x)), float(np.max(all_x))
        if lo_x == hi_x:
            lo_x -= 0.5
            hi_x += 0.5
        if binwidth is not None:
            edges = np.arange(lo_x, hi_x + float(binwidth) * 1.0001, float(binwidth))
        else:
            edges = np.linspace(lo_x, hi_x, int(bins) + 1)

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        if not type_cols:
            sub = df_long
        elif len(type_cols) == 1:
            sub = df_long[df_long[type_cols[0]] == key_tuple[0]]
        else:
            sub = df_long[(df_long[type_cols[0]] == key_tuple[0]) & (df_long[type_cols[1]] == key_tuple[1])]

        if method == "histogram":
            counts_by_grp: list[np.ndarray] = []
            valid_lvls: list[Any] = []
            for glvl in group_levels:
                vals = sub.loc[sub["group"] == glvl, "x"].dropna().to_numpy(dtype=np.float64)
                if log:
                    vals = vals[vals > 0]
                cnt, _ = np.histogram(vals, bins=edges)
                counts_by_grp.append(cnt.astype(np.float64))
                valid_lvls.append(glvl)

            widths = np.diff(edges)
            lefts = edges[:-1]
            if pos_eff == "fill":
                totals = np.sum(counts_by_grp, axis=0)
                totals = np.where(totals == 0, 1.0, totals)
                counts_by_grp = [c / totals for c in counts_by_grp]

            if pos_eff in ("stack", "fill"):
                bottom = np.zeros_like(lefts, dtype=np.float64)
                for glvl, cnt in zip(valid_lvls, counts_by_grp):
                    col = grp_colors[glvl]
                    ec = border_col if border_col is not None else col
                    ax.bar(
                        lefts, cnt, width=widths, align="edge", bottom=bottom,
                        color=mpl.colors.to_rgba(col, alpha_val), edgecolor=ec,
                        linewidth=linewidth, linestyle=linetype, zorder=2,
                    )
                    bottom += cnt
            elif pos_eff == "dodge":
                k_g = max(1, len(valid_lvls))
                sub_w = widths / k_g
                for gi, (glvl, cnt) in enumerate(zip(valid_lvls, counts_by_grp)):
                    col = grp_colors[glvl]
                    ec = border_col if border_col is not None else col
                    ax.bar(
                        lefts + gi * sub_w, cnt, width=sub_w, align="edge",
                        color=mpl.colors.to_rgba(col, alpha_val), edgecolor=ec,
                        linewidth=linewidth, linestyle=linetype, zorder=2,
                    )
            else:
                for glvl, cnt in zip(valid_lvls, counts_by_grp):
                    col = grp_colors[glvl]
                    ec = border_col if border_col is not None else col
                    ax.bar(
                        lefts, cnt, width=widths, align="edge",
                        color=mpl.colors.to_rgba(col, alpha_val), edgecolor=ec,
                        linewidth=linewidth, linestyle=linetype, zorder=2,
                    )

        elif method == "freqpoly":
            centers = 0.5 * (edges[:-1] + edges[1:])
            counts_by_grp = []
            for glvl in group_levels:
                vals = sub.loc[sub["group"] == glvl, "x"].dropna().to_numpy(dtype=np.float64)
                if log:
                    vals = vals[vals > 0]
                cnt, _ = np.histogram(vals, bins=edges)
                counts_by_grp.append(cnt.astype(np.float64))
            if pos_eff == "fill":
                totals = np.sum(counts_by_grp, axis=0)
                totals = np.where(totals == 0, 1.0, totals)
                counts_by_grp = [c / totals for c in counts_by_grp]
            elif pos_eff == "stack":
                for i in range(1, len(counts_by_grp)):
                    counts_by_grp[i] = counts_by_grp[i] + counts_by_grp[i - 1]
            for glvl, cnt in zip(group_levels, counts_by_grp):
                ax.plot(centers, cnt, color=grp_colors[glvl], linewidth=linewidth, linestyle=linetype, zorder=3)

        elif method == "density":
            grid = np.geomspace(edges[0], edges[-1], 256) if log else np.linspace(edges[0], edges[-1], 256)
            dens_list: list[np.ndarray] = []
            for glvl in group_levels:
                vals = sub.loc[sub["group"] == glvl, "x"].dropna().to_numpy(dtype=np.float64)
                if log:
                    vals = vals[vals > 0]
                if len(vals) >= 2 and np.std(vals) > 0:
                    kde_x = np.log10(vals) if log else vals
                    eval_x = np.log10(grid) if log else grid
                    kde = stats.gaussian_kde(kde_x)
                    dens = kde(eval_x)
                else:
                    dens = np.zeros_like(grid)
                dens_list.append(dens)

            if pos_eff == "fill":
                totals = np.sum(dens_list, axis=0)
                totals = np.where(totals == 0, 1.0, totals)
                dens_list = [d / totals for d in dens_list]

            if pos_eff in ("stack", "fill"):
                bottom = np.zeros_like(grid)
                for glvl, dens in zip(group_levels, dens_list):
                    col = grp_colors[glvl]
                    ec = border_col if border_col is not None else col
                    ax.fill_between(grid, bottom, bottom + dens, facecolor=mpl.colors.to_rgba(col, alpha_val), edgecolor=ec, linewidth=linewidth, linestyle=linetype, zorder=2)
                    bottom += dens
            else:
                for glvl, dens in zip(group_levels, dens_list):
                    col = grp_colors[glvl]
                    ec = border_col if border_col is not None else col
                    ax.fill_between(grid, 0.0, dens, facecolor=mpl.colors.to_rgba(col, alpha_val), edgecolor=ec, linewidth=linewidth, linestyle=linetype, zorder=2)

        elif method == "ecdf":
            for glvl in group_levels:
                vals = sub.loc[sub["group"] == glvl, "x"].dropna().to_numpy(dtype=np.float64)
                if log:
                    vals = vals[vals > 0]
                if len(vals) == 0:
                    continue
                xs = np.sort(vals)
                ys = np.arange(1, len(xs) + 1, dtype=np.float64) / float(len(xs))
                ax.step(xs, ys, where="post", color=grp_colors[glvl], linewidth=linewidth, linestyle=linetype, zorder=3)

        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x")
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y")

        if log:
            ax.set_xscale("log")
        if extra_args.get("xlim") is not None:
            ax.set_xlim(extra_args["xlim"])
        if extra_args.get("ylim") is not None:
            ax.set_ylim(extra_args["ylim"])
        else:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(0.0, ymax * (1.0 if pos_eff == "fill" else 1.05))

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", default_xlab), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", default_ylab), auto_text=auto_text)
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            fig.supylabel(ylab)

    if n_groups > 1:
        if method in ("histogram", "density"):
            handles = [
                Patch(facecolor=mpl.colors.to_rgba(grp_colors[lv], alpha_val), edgecolor=border_col or grp_colors[lv])
                for lv in group_levels
            ]
        else:
            handles = [
                Line2D([0], [0], color=grp_colors[lv], linewidth=linewidth, linestyle=linetype)
                for lv in group_levels
            ]
        add_openair_legend(
            fig,
            handles,
            [str(lv) for lv in group_levels],
            key_position=key_position,
            title=kt_val,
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

    if plot:
        fig.canvas.draw()

    return OpenairResult(plot=fig, data=df_long.reset_index(drop=True), call="distPlot")


def _ellipse_coords(r: float, npoints: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Port of ``ellipse::ellipse(r)`` scaled to ``[-0.5, 0.5]`` for a unit tile."""
    r_clamped = min(max(float(r), -1.0), 1.0)
    d = math.acos(r_clamped)
    t = math.sqrt(float(stats.chi2.ppf(0.95, 2)))
    a = np.linspace(0.0, 2.0 * math.pi, npoints)
    xe = t * np.cos(a + d / 2.0)
    ye = t * np.cos(a - d / 2.0)
    # Rescale from [-2.5, 2.5] to [-0.5, 0.5]
    xe_s = -0.5 + (xe - (-2.5)) / 5.0
    ye_s = -0.5 + (ye - (-2.5)) / 5.0
    return xe_s, ye_s


def _corr_pair(xv: np.ndarray, yv: np.ndarray, method: str) -> tuple[float, float]:
    mask = np.isfinite(xv) & np.isfinite(yv)
    x_clean, y_clean = xv[mask], yv[mask]
    if len(x_clean) < 3 or np.std(x_clean) == 0 or np.std(y_clean) == 0:
        return np.nan, np.nan
    if np.array_equal(x_clean, y_clean):
        return 1.0, 0.0
    if method == "pearson":
        r, p = stats.pearsonr(x_clean, y_clean)
    elif method == "spearman":
        r, p = stats.spearmanr(x_clean, y_clean)
    else:
        r, p = stats.kendalltau(x_clean, y_clean)
    return float(r), float(p)


def corPlot(
    mydata: pd.DataFrame,
    pollutants: str | Sequence[str] | None = None,
    type: str | Sequence[str] | None = None,
    cluster: bool = True,
    method: str = "pearson",
    use: str = "pairwise.complete.obs",
    annotate: str = "cor",
    dendrogram: bool = False,
    triangle: str = "both",
    diagonal: bool = True,
    breaks: int | float | Sequence[float] | dict[str, Any] | None = None,
    trans: bool | str = False,
    cols: str | Sequence[str] | dict[str, Any] = _Missing("default"),  # type: ignore[assignment]
    theme: str | ThemeConfig = "default",
    r_thresh: float = 0.8,
    text_col: Sequence[str] = ("black", "black"),
    key_title: str | None = _Missing(None),  # type: ignore[assignment]
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::corPlot`` — clustered correlation matrix plot with ellipses."""
    del key_rows, use  # accepted for R signature compatibility
    extra_args = dict(kwargs)

    type_cols = normalise_type(type)
    check_type(type_cols, max_types=1)

    key_position = check_key_position(key_position, key)

    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "seq")

    missing_kt = isinstance(key_title, _Missing)
    kt_val: Any = None if missing_kt else key_title
    kt_val = _check_key_header(kt_val, extra_args)

    if "lower" in extra_args:
        if extra_args.pop("lower"):
            warnings.warn("`lower` is deprecated; using `triangle='lower'`.", UserWarning, stacklevel=2)
            triangle = "lower"
        else:
            warnings.warn("`lower` is deprecated; use `triangle` directly.", UserWarning, stacklevel=2)

    if triangle not in ("both", "upper", "lower"):
        raise ValueError(f"`triangle` must be 'both', 'upper', or 'lower', got {triangle!r}.")
    if annotate not in ("cor", "signif", "stars", "none"):
        raise ValueError(f"`annotate` must be 'cor', 'signif', 'stars', or 'none', got {annotate!r}.")
    if method not in ("pearson", "spearman", "kendall"):
        raise ValueError(f"`method` must be 'pearson', 'spearman', or 'kendall', got {method!r}.")

    break_opts = resolve_break_opts(breaks, extra_args)

    if not cluster or type_cols is not None:
        dendrogram = False

    df = mydata.copy()
    if pollutants is None or pollutants == "all" or (isinstance(pollutants, (list, tuple)) and "all" in pollutants):
        pol_cols = list(df.columns)
    else:
        pol_cols = [pollutants] if isinstance(pollutants, str) else list(pollutants)
        df = check_numeric(df, pol_cols)

    if "date" in df.columns and "date" not in pol_cols:
        pol_cols = ["date"] + pol_cols

    df = check_prep(df, pol_cols, type_arg=type_cols)
    cut_kwargs = {
        k: extra_args[k]
        for k in (
            "hemisphere", "n_levels", "wd_res", "start_day", "start_season", "local_tz", "latitude", "longitude", "drop"
        )
        if k in extra_args
    }
    df = cutData(df, type=type_cols, **cut_kwargs)

    # Identify valid numeric variables (not constant / all-NA)
    exclude = set(type_cols or []) | {"date"}
    num_cols = [
        c
        for c in df.columns
        if c not in exclude
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and df[c].nunique(dropna=True) > 1
    ]
    if len(num_cols) < 2:
        raise ValueError("Need at least two valid numeric fields to compare.")

    # Compute correlation matrices per panel
    panel_records: list[dict[str, Any]] = []
    hc_first: dict[str, Any] | None = None

    groups_iter: list[tuple[Any, pd.DataFrame]]
    if not type_cols:
        groups_iter = [(None, df)]
    else:
        t0 = type_cols[0]
        groups_iter = list(df.groupby(t0, observed=True, sort=True))

    for gkey, gsub in groups_iter:
        valid_vars = [c for c in num_cols if gsub[c].nunique(dropna=True) > 1]
        if len(valid_vars) < 2:
            continue

        if cluster:
            cmat = gsub[valid_vars].corr(method=method).to_numpy(dtype=np.float64)
            cmat = np.nan_to_num(cmat, nan=0.0)
            dist_mat = np.clip(1.0 - cmat, 0.0, 2.0)
            np.fill_diagonal(dist_mat, 0.0)
            dist_mat = 0.5 * (dist_mat + dist_mat.T)
            Z = hierarchy.linkage(squareform(dist_mat, checks=False), method="complete")
            order = hierarchy.leaves_list(Z)
            var_order = [valid_vars[i] for i in order]
            hc_obj = {"linkage": Z, "labels": valid_vars, "order": order.tolist()}
            if hc_first is None:
                hc_first = hc_obj
        else:
            var_order = list(valid_vars)
            hc_obj = None

        rows_list: list[dict[str, Any]] = []
        for xi, xv_name in enumerate(var_order):
            x_arr = gsub[xv_name].to_numpy(dtype=np.float64)
            for yi, yv_name in enumerate(var_order):
                y_arr = gsub[yv_name].to_numpy(dtype=np.float64)
                cor_v, p_v = _corr_pair(x_arr, y_arr, method=method)
                if math.isnan(p_v):
                    psig, pstars = "", ""
                else:
                    psig = "X" if p_v < 0.05 else ""
                    if p_v < 0.001:
                        pstars = "\u2736\u2736\u2736"
                    elif p_v < 0.01:
                        pstars = "\u2736\u2736"
                    elif p_v < 0.05:
                        pstars = "\u2736"
                    else:
                        pstars = ""
                rec: dict[str, Any] = {
                    "row": xv_name,
                    "col": yv_name,
                    "cor": cor_v,
                    "pval": p_v,
                    "psig": psig,
                    "pstars": pstars,
                    "_xi": xi + 1,
                    "_yi": yi + 1,
                }
                if type_cols:
                    rec[type_cols[0]] = gkey
                rows_list.append(rec)

        panel_df = pd.DataFrame(rows_list)
        if triangle == "upper":
            panel_df = panel_df[panel_df["_xi"] <= panel_df["_yi"]]
        elif triangle == "lower":
            panel_df = panel_df[panel_df["_xi"] >= panel_df["_yi"]]
        if not diagonal:
            panel_df = panel_df[panel_df["_xi"] != panel_df["_yi"]]

        panel_records.append({"key": gkey, "df": panel_df, "var_order": var_order, "hc": hc_obj})

    if not panel_records:
        raise ValueError("No valid numeric pairs available for correlation.")

    plotdata = pd.concat([r["df"] for r in panel_records], ignore_index=True)

    categorical = break_opts["breaks"] is not None
    if categorical:
        cor_cat = cut_plot_breaks(plotdata["cor"], break_opts)
        cats_lvl = list(cor_cat.cat.categories)
        pal = resolve_colour_opts(cols_val, n=max(1, len(cats_lvl)))
        cat_to_color = {lv: pal[i] for i, lv in enumerate(cats_lvl)}
        mappable = None
    else:
        cor_cat = None
        pal = resolve_colour_opts(cols_val, n=100)
        cmap = ListedColormap(pal)
        norm = Normalize(vmin=-1.0, vmax=1.0, clip=True)
        mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])

    border_col = _r_color_to_mpl(extra_args.get("border", "none"))
    text_cols_mpl = [_r_color_to_mpl(c) for c in text_col]

    def _draw_cor_panel(ax: mpl.axes.Axes, sub: pd.DataFrame, var_order: list[str]) -> None:
        patches: list[Polygon] = []
        facecolors: list[Any] = []
        sub_cat = cut_plot_breaks(sub["cor"], break_opts) if categorical else None

        for idx, (_, row) in enumerate(sub.iterrows()):
            r_val = row["cor"]
            if pd.isna(r_val):
                continue
            r_draw = 0.999 if abs(float(r_val) - 1.0) < 1e-9 else float(r_val)
            xe, ye = _ellipse_coords(r_draw)
            verts = np.column_stack([xe + row["_xi"], ye + row["_yi"]])
            patches.append(Polygon(verts, closed=True))
            if categorical and sub_cat is not None:
                fc = cat_to_color.get(sub_cat.iloc[idx], "#FFFFFF")
            else:
                fc = mappable.to_rgba(float(r_val))  # type: ignore[union-attr]
            facecolors.append(fc)

        pc = PatchCollection(patches, facecolors=facecolors, edgecolors=border_col, linewidths=0.4, zorder=2)
        ax.add_collection(pc)

        if annotate != "none":
            for _, row in sub.iterrows():
                r_val = row["cor"]
                if pd.isna(r_val):
                    continue
                r_draw = 0.999 if abs(float(r_val) - 1.0) < 1e-9 else float(r_val)
                if annotate == "cor":
                    lbl = str(int(round(r_draw * 100)))
                elif annotate == "signif":
                    lbl = str(row["psig"])
                else:
                    lbl = str(row["pstars"])
                t_col = text_cols_mpl[0] if r_draw < 0 else text_cols_mpl[1]
                f_wt = "bold" if abs(r_draw) >= r_thresh else "normal"
                ax.text(
                    row["_xi"], row["_yi"], lbl,
                    ha="center", va="center", fontsize=8.5, fontweight=f_wt, color=t_col, zorder=3,
                )

        n_v = len(var_order)
        lbls_fmt = [quickText(v, auto_text=auto_text) for v in var_order]
        ax.set_xlim(0.5, n_v + 0.5)
        ax.set_ylim(0.5, n_v + 0.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(range(1, n_v + 1))
        ax.set_xticklabels(lbls_fmt, rotation=90)
        ax.set_yticks(range(1, n_v + 1))
        ax.set_yticklabels(lbls_fmt)
        ax.grid(False)

    if dendrogram and hc_first is not None:
        fig = mpl.figure.Figure(figsize=(7.2, 6.8), dpi=120)
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        FigureCanvasAgg(fig)
        gs = GridSpec(2, 2, figure=fig, width_ratios=[4.5, 1.0], height_ratios=[1.0, 4.5], wspace=0.03, hspace=0.03)
        ax_top = fig.add_subplot(gs[0, 0])
        ax_main = fig.add_subplot(gs[1, 0])
        ax_right = fig.add_subplot(gs[1, 1])

        apply_openair_style(fig, [ax_main], theme=theme, key_position=key_position, extra_args=extra_args, auto_text=auto_text)
        _draw_cor_panel(ax_main, panel_records[0]["df"], panel_records[0]["var_order"])

        hierarchy.dendrogram(hc_first["linkage"], ax=ax_top, orientation="top", no_labels=True, link_color_func=lambda k: "black")
        ax_top.axis("off")
        hierarchy.dendrogram(hc_first["linkage"], ax=ax_right, orientation="right", no_labels=True, link_color_func=lambda k: "black")
        ax_right.axis("off")
        ax_list = [ax_main]
    else:
        panels = [str(r["key"]) for r in panel_records] if type_cols else None
        fig, axes_map, _ = create_facet_figure(
            panels=panels,
            nrow=extra_args.get("nrow"),
            ncol=extra_args.get("ncol"),
            coord="cartesian",
            theme=theme,
            key_position=key_position,
            sharex=False,
            sharey=False,
            extra_args=extra_args,
            auto_text=auto_text,
        )
        for rec in panel_records:
            pname = str(rec["key"]) if type_cols else "default"
            _draw_cor_panel(axes_map[pname], rec["df"], rec["var_order"])
        ax_list = list(axes_map.values())

    if categorical:
        handles = [Patch(facecolor=cat_to_color[lv], edgecolor=border_col) for lv in cats_lvl]
        add_openair_legend(
            fig,
            handles,
            [str(lv) for lv in cats_lvl],
            key_position=key_position,
            title=kt_val,
            reverse=True,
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
    elif mappable is not None:
        add_openair_colorbar(
            fig, mappable, axes=ax_list, key_position=key_position, title=kt_val, theme=theme, auto_text=auto_text
        )

    if plot:
        fig.canvas.draw()

    out_cols = ["row", "col", "cor", "pval", "psig", "pstars"] + (type_cols or [])
    out_df = plotdata[out_cols].reset_index(drop=True)
    return OpenairResult(plot=fig, data=out_df, call="corPlot", clust=hc_first if cluster else None)
