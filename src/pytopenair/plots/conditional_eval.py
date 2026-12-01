"""Port of ``openair/R/conditionalEval.R`` — conditional quantile with evaluation stats."""

from __future__ import annotations

import math
from typing import Any, Sequence

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pytopenair.core.colors import openColours
from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import quickText, resolve_colour_opts
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    _style_strip_title,
    add_openair_legend,
    apply_openair_style,
    get_theme_cols,
    theme_openair,
)
from pytopenair.core.utilities import (
    check_numeric,
    check_prep,
    check_type,
    date_types,
    map_type,
    normalise_type,
)
from pytopenair.plots.eval_plots import conditionalQuantile
from pytopenair.stats.mod_stats import STAT_FUNCTIONS
from pytopenair.utils.cut_data import cutData


class _Missing:
    def __init__(self, default: Any) -> None:
        self.default = default

    def __repr__(self) -> str:
        return repr(self.default)


_THE_STATS = ("MB", "NMB", "r", "COE", "MGE", "NMGE", "RMSE", "FAC2")
_CUT_KWARG_NAMES = (
    "hemisphere",
    "n_levels",
    "wd_res",
    "start_day",
    "start_season",
    "local_tz",
    "latitude",
    "longitude",
    "drop",
)


def _bin_pred_cut(mod_vals: np.ndarray, bins_breaks: np.ndarray, labs: np.ndarray) -> np.ndarray:
    codes = pd.cut(mod_vals, bins=bins_breaks, include_lowest=True, right=True, labels=False)
    codes_arr = np.asarray(codes, dtype=np.float64)
    idx = np.where(np.isnan(codes_arr), 0, codes_arr.astype(np.int64))
    idx = np.clip(idx, 0, len(labs) - 1)
    return labs[idx]


def _draw_left_cq_subfig(
    subfig: Any,
    cq_data: pd.DataFrame,
    type_cols: list[str] | None,
    bin_width: float,
    cols_val: Any,
    theme: str | ThemeConfig,
    auto_text: bool,
    extra_args: dict[str, Any],
) -> None:
    if cols_val == "greyscale":
        ideal_col = "black"
        col_1, col_2, col_5 = "#BFBFBF", "#808080", "#404040"
    else:
        pal = resolve_colour_opts(cols_val, n=3)
        ideal_col = "#0080ff"
        col_1, col_2, col_5 = pal[0], pal[1], pal[2]

    n_panels = len(cq_data)
    nrow = extra_args.get("nrow")
    ncol = extra_args.get("ncol")
    if nrow is None and ncol is None:
        c_count = 1 if n_panels == 1 else math.ceil(math.sqrt(n_panels))
        r_count = math.ceil(n_panels / c_count)
    elif ncol is not None and nrow is None:
        c_count = int(ncol)
        r_count = math.ceil(n_panels / c_count)
    elif nrow is not None and ncol is None:
        r_count = int(nrow)
        c_count = math.ceil(n_panels / r_count)
    else:
        r_count, c_count = int(nrow), int(ncol)  # type: ignore[arg-type]

    gs = subfig.add_gridspec(r_count, c_count)
    axes: list[mpl.axes.Axes] = []
    first_ax: mpl.axes.Axes | None = None
    for idx in range(n_panels):
        r_idx, c_idx = idx // c_count, idx % c_count
        kw: dict[str, Any] = {}
        if first_ax is not None:
            kw["sharex"] = first_ax
            kw["sharey"] = first_ax
        ax = subfig.add_subplot(gs[r_idx, c_idx], **kw)
        if first_ax is None:
            first_ax = ax
        axes.append(ax)

    cfg = apply_openair_style(
        subfig,
        axes,
        theme=theme,
        coord="cartesian",
        key_position="bottom",
        extra_args={k: v for k, v in extra_args.items() if k not in ("title", "subtitle", "caption")},
        auto_text=auto_text,
    )

    obs_min_g = min(float(r["obs_range"]["obs_min"].iloc[0]) for r in cq_data["cq"])
    obs_max_g = max(float(r["obs_range"]["obs_max"].iloc[0]) for r in cq_data["cq"])
    max_pred_cnt = max(
        1.0,
        max(float(r["hist"].loc[r["hist"]["hist_type"] == "predicted", "count"].max()) for r in cq_data["cq"]),
    )

    def _norm_cnt(cnt: float) -> float:
        return obs_min_g + (cnt / max_pred_cnt) * (obs_max_g - obs_min_g)

    for idx_p, (_, row) in enumerate(cq_data.iterrows()):
        ax = axes[idx_p]
        if type_cols:
            _style_strip_title(ax, str(row[type_cols[0]]), cfg, auto_text=auto_text)

        cq_item = row["cq"]
        qdf = cq_item["quant"]
        hdf = cq_item["hist"]
        orng = cq_item["obs_range"]

        for _, hrow in hdf[hdf["hist_type"] == "predicted"].iterrows():
            ht = _norm_cnt(float(hrow["count"]))
            ax.add_patch(
                Rectangle(
                    (float(hrow["x"]) - bin_width / 2.0, 0.0),
                    bin_width,
                    ht,
                    facecolor=(0.0, 0.0, 0.0, 0.15),
                    edgecolor="none",
                    zorder=1,
                )
            )
        for _, hrow in hdf[hdf["hist_type"] == "observed"].iterrows():
            ht = _norm_cnt(float(hrow["count"]))
            ax.add_patch(
                Rectangle(
                    (float(hrow["x"]) - bin_width / 2.0, 0.0),
                    bin_width,
                    ht,
                    facecolor="none",
                    edgecolor=ideal_col,
                    linewidth=0.4,
                    zorder=1,
                )
            )

        xv = qdf["x"].to_numpy(dtype=np.float64)
        ax.fill_between(xv, qdf["q3"], qdf["q1"], color=col_2, alpha=2.0 / 3.0, zorder=2)
        ax.fill_between(xv, qdf["q2"], qdf["q4"], color=col_2, alpha=2.0 / 3.0, zorder=2)
        ax.fill_between(xv, qdf["q1"], qdf["q2"], color=col_1, alpha=2.0 / 3.0, zorder=3)
        ax.plot(xv, qdf["med"], color=col_5, linewidth=1.6, zorder=4)

        omin = float(orng["obs_min"].iloc[0])
        omax = float(orng["obs_max"].iloc[0])
        ax.plot([omin, omax], [omin, omax], color=ideal_col, linewidth=1.5, zorder=4)
        ax.set_xlim(obs_min_g, obs_max_g)
        ax.set_ylim(obs_min_g, obs_max_g)
        ax.set_aspect("equal", adjustable="box")

    if len(axes) == 1:
        axes[0].set_xlabel(quickText("predicted value", auto_text=auto_text))
        axes[0].set_ylabel(quickText("observed value", auto_text=auto_text))
    else:
        subfig.supxlabel(quickText("predicted value", auto_text=auto_text))
        subfig.supylabel(quickText("observed value", auto_text=auto_text))

    handles = [
        Patch(facecolor=col_1, edgecolor=col_1, alpha=2.0 / 3.0),
        Patch(facecolor=col_2, edgecolor=col_2, alpha=2.0 / 3.0),
        Line2D([0], [0], color=col_5, linewidth=1.6),
        Line2D([0], [0], color=ideal_col, linewidth=1.5),
    ]
    labels = ["25/75th percentile", "10/90th percentile", "median", "perfect model"]
    add_openair_legend(
        subfig,
        handles,
        labels,
        key_position="bottom",
        title=None,
        ncol=1,
        theme=theme,
        auto_text=auto_text,
        loc="outside lower center",
    )


def _draw_right_other_subfig(
    subfig: Any,
    other_results: pd.DataFrame,
    stat_col: str,
    type_cols: list[str] | None,
    bin_width: float,
    y_lo: float,
    y_hi: float,
    col_var: Any,
    theme: str | ThemeConfig,
    auto_text: bool,
    panel_label_args: dict[str, Any],
) -> None:
    stat_levels = (
        list(other_results[stat_col].cat.categories)
        if isinstance(other_results[stat_col].dtype, pd.CategoricalDtype)
        else sorted(other_results[stat_col].dropna().unique().tolist())
    )
    cols = [_r_color_to_mpl(c) for c in openColours(col_var, max(1, len(stat_levels)))]
    col_map = {lv: cols[i] for i, lv in enumerate(stat_levels)}

    if type_cols:
        t0 = type_cols[0]
        t_levels = (
            list(other_results[t0].cat.categories)
            if isinstance(other_results[t0].dtype, pd.CategoricalDtype)
            else sorted(other_results[t0].dropna().unique().tolist())
        )
    else:
        t_levels = ["default"]

    n_panels = len(t_levels)
    ncol = panel_label_args.get("ncol")
    nrow = panel_label_args.get("nrow")
    if nrow is None and ncol is None:
        c_count = 1 if n_panels == 1 else math.ceil(math.sqrt(n_panels))
        r_count = math.ceil(n_panels / c_count)
    elif ncol is not None and nrow is None:
        c_count = int(ncol)
        r_count = math.ceil(n_panels / c_count)
    elif nrow is not None and ncol is None:
        r_count = int(nrow)
        c_count = math.ceil(n_panels / r_count)
    else:
        r_count, c_count = int(nrow), int(ncol)  # type: ignore[arg-type]

    gs = subfig.add_gridspec(r_count, c_count)
    axes: list[mpl.axes.Axes] = []
    first_ax: mpl.axes.Axes | None = None
    for idx in range(n_panels):
        r_idx, c_idx = idx // c_count, idx % c_count
        kw: dict[str, Any] = {}
        if first_ax is not None:
            kw["sharex"] = first_ax
            kw["sharey"] = first_ax
        ax = subfig.add_subplot(gs[r_idx, c_idx], **kw)
        if first_ax is None:
            first_ax = ax
        axes.append(ax)

    cfg = apply_openair_style(
        subfig,
        axes,
        theme=theme,
        coord="cartesian",
        key_position="bottom",
        extra_args=panel_label_args,
        auto_text=auto_text,
    )

    for idx_p, lv in enumerate(t_levels):
        ax = axes[idx_p]
        if type_cols:
            _style_strip_title(ax, str(lv), cfg, auto_text=auto_text)
        sub = other_results[other_results[type_cols[0]] == lv] if type_cols else other_results

        for b_val, grp in sub.groupby("pred.cut", sort=True):
            bottom = 0.0
            for slv in stat_levels:
                match = grp[grp[stat_col] == slv]
                if match.empty:
                    continue
                freq = float(match["Freq"].iloc[0])
                ax.bar(
                    float(b_val),
                    freq,
                    width=bin_width,
                    bottom=bottom,
                    color=col_map[slv],
                    edgecolor="none",
                    align="center",
                    zorder=2,
                )
                bottom += freq

        ax.set_xlim(y_lo, y_hi)
        ax.set_ylim(1.0, 0.0)

    xlab = quickText(panel_label_args.get("xlab", ""), auto_text=auto_text)
    ylab = quickText(panel_label_args.get("ylab", "proportion"), auto_text=auto_text)
    if len(axes) == 1:
        if xlab:
            axes[0].set_xlabel(xlab)
        axes[0].set_ylabel(ylab)
    else:
        if xlab:
            subfig.supxlabel(xlab)
        subfig.supylabel(ylab)

    handles = [Patch(facecolor=col_map[lv], edgecolor="none") for lv in stat_levels]
    add_openair_legend(
        subfig,
        handles,
        [str(lv) for lv in stat_levels],
        key_position="bottom",
        title=stat_col,
        ncol=1,
        theme=theme,
        auto_text=auto_text,
        loc="outside lower center",
    )


def _draw_right_stat_subfig(
    subfig: Any,
    results: pd.DataFrame,
    stat_list: list[str],
    var_obs_list: list[str],
    var_names: Sequence[str] | None,
    type_cols: list[str] | None,
    y_lo: float,
    y_hi: float,
    col_var: Any,
    theme: str | ThemeConfig,
    auto_text: bool,
    panel_label_args: dict[str, Any],
) -> None:
    colors = [_r_color_to_mpl(c) for c in openColours(col_var, max(1, len(var_obs_list)))]
    col_map = {vo: colors[i] for i, vo in enumerate(var_obs_list)}
    disp_names = list(var_names) if var_names is not None else list(var_obs_list)

    if type_cols:
        t0 = type_cols[0]
        t_levels = (
            list(results[t0].cat.categories)
            if isinstance(results[t0].dtype, pd.CategoricalDtype)
            else sorted(results[t0].dropna().unique().tolist())
        )
    else:
        t_levels = [None]

    multi_stat = len(stat_list) > 1
    multi_type = type_cols is not None

    if multi_stat and multi_type:
        r_count, c_count = len(stat_list), len(t_levels)
    elif multi_stat:
        c_count = int(panel_label_args.get("ncol") or math.ceil(math.sqrt(len(stat_list))))
        r_count = int(panel_label_args.get("nrow") or math.ceil(len(stat_list) / c_count))
    elif multi_type:
        c_count = int(panel_label_args.get("ncol") or math.ceil(math.sqrt(len(t_levels))))
        r_count = int(panel_label_args.get("nrow") or math.ceil(len(t_levels) / c_count))
    else:
        r_count, c_count = 1, 1

    gs = subfig.add_gridspec(r_count, c_count)
    panel_specs: list[tuple[str, Any, str]] = []
    if multi_stat and multi_type:
        for st in stat_list:
            for tv in t_levels:
                panel_specs.append((st, tv, f"{st} | {tv}"))
    elif multi_stat:
        for st in stat_list:
            panel_specs.append((st, None, st))
    elif multi_type:
        for tv in t_levels:
            panel_specs.append((stat_list[0], tv, str(tv)))
    else:
        panel_specs.append((stat_list[0], None, stat_list[0]))

    axes: list[mpl.axes.Axes] = []
    first_ax: mpl.axes.Axes | None = None
    for idx in range(len(panel_specs)):
        r_idx, c_idx = idx // c_count, idx % c_count
        kw: dict[str, Any] = {}
        if first_ax is not None:
            kw["sharex"] = first_ax
        ax = subfig.add_subplot(gs[r_idx, c_idx], **kw)
        if first_ax is None:
            first_ax = ax
        axes.append(ax)

    cfg = apply_openair_style(
        subfig,
        axes,
        theme=theme,
        coord="cartesian",
        key_position="bottom",
        extra_args=panel_label_args,
        auto_text=auto_text,
    )

    lw = float(panel_label_args.get("linewidth", 1.0)) * 1.4
    for idx_p, (st, tv, plabel) in enumerate(panel_specs):
        ax = axes[idx_p]
        _style_strip_title(ax, plabel, cfg, auto_text=auto_text)
        mask = results["statistic"].astype(str) == st
        if type_cols and tv is not None:
            mask &= results[type_cols[0]] == tv
        sub = results.loc[mask]

        if st in ("MB", "NMB"):
            ax.axhline(0.0, linestyle="--", color="grey", linewidth=1.0, zorder=1)
        elif st in ("r", "COE", "FAC2"):
            ax.axhline(1.0, linestyle="--", color="grey", linewidth=1.0, zorder=1)

        for vo in var_obs_list:
            sub_g = sub[sub["group"].astype(str) == vo].sort_values("pred.cut")
            if sub_g.empty:
                continue
            xv = sub_g["pred.cut"].to_numpy(dtype=np.float64)
            mv = sub_g["mean"].to_numpy(dtype=np.float64)
            lv = sub_g["lower"].to_numpy(dtype=np.float64)
            uv = sub_g["upper"].to_numpy(dtype=np.float64)
            c = col_map[vo]
            ax.fill_between(xv, lv, uv, color=c, alpha=0.3, linewidth=0.0, zorder=2)
            ax.plot(xv, mv, color=c, linewidth=lw, zorder=3)

        ax.set_xlim(y_lo, y_hi)

    xlab = quickText(panel_label_args.get("xlab", ""), auto_text=auto_text)
    ylab = quickText(panel_label_args.get("ylab", ""), auto_text=auto_text)
    if len(axes) == 1:
        if xlab:
            axes[0].set_xlabel(xlab)
        if ylab:
            axes[0].set_ylabel(ylab)
    else:
        if xlab:
            subfig.supxlabel(xlab)
        if ylab:
            subfig.supylabel(ylab)

    handles = [Line2D([0], [0], color=col_map[vo], linewidth=lw) for vo in var_obs_list]
    add_openair_legend(
        subfig,
        handles,
        disp_names,
        key_position="bottom",
        title="variable",
        ncol=1,
        theme=theme,
        auto_text=auto_text,
        loc="outside lower center",
    )


def conditionalEval(
    mydata: pd.DataFrame,
    obs: str = "obs",
    mod: str = "mod",
    var_obs: str | Sequence[str] | None = "var.obs",
    var_mod: str | Sequence[str] | None = "var.mod",
    type: str | Sequence[str] | None = None,
    bins: int = 31,
    statistic: str | Sequence[str] = "MB",
    cols: str | Sequence[str] = _Missing("YlOrRd"),  # type: ignore[assignment]
    col_var: str | Sequence[str] = "Set1",
    theme: str | ThemeConfig = "default",
    var_names: Sequence[str] | None = None,
    auto_text: bool = True,
    plot: bool = True,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::conditionalEval`` — conditional quantile + evaluation statistics."""
    type_cols = normalise_type(type)

    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "seq")

    check_type(type_cols, max_types=1)

    extra_args = dict(kwargs)
    seed = extra_args.pop("seed", None)
    n_boot = int(extra_args.pop("n_boot", 200))
    panel_label_args = {k: v for k, v in extra_args.items() if k not in ("title", "subtitle", "caption")}

    stat_seq = [statistic] if isinstance(statistic, str) else list(statistic)
    df_in = mydata.copy()

    other = False
    stat_col: str | None = None
    if any(s in date_types for s in stat_seq):
        stat_col = next(s for s in stat_seq if s in date_types)
        df_in = cutData(df_in, type=stat_col)
        other = True
    elif any(s in df_in.columns for s in stat_seq):
        stat_col = next(s for s in stat_seq if s in df_in.columns)
        df_in = cutData(df_in, type=stat_col)
        other = True
    elif "cluster" in stat_seq:
        stat_col = "cluster"
        other = True

    if other:
        var_obs_list: list[str] = []
        var_mod_list: list[str] = []
        stat_list: list[str] = []
    else:
        var_obs_list = [] if var_obs is None else ([var_obs] if isinstance(var_obs, str) else list(var_obs))
        var_mod_list = [] if var_mod is None else ([var_mod] if isinstance(var_mod, str) else list(var_mod))
        if len(var_obs_list) == 0 or len(var_mod_list) == 0:
            raise ValueError("No variables chosen to analyse")
        if len(var_obs_list) != len(var_mod_list):
            raise ValueError("Number of `var_obs` does not equal number of `var_mod` variables")
        stat_list = [s for s in stat_seq if s in _THE_STATS]
        if not stat_list:
            raise ValueError(f"Invalid `statistic` {statistic!r}; must be one of {_THE_STATS} or a column/date type.")

    req_vars = [mod, obs, *var_obs_list, *var_mod_list]
    if other and stat_col is not None:
        req_vars.append(stat_col)
    if type_cols and any(t in date_types for t in type_cols):
        req_vars.append("date")
    if other and stat_col == "cluster":
        if "cluster" not in req_vars:
            req_vars.append("cluster")
        if "hour.inc" in df_in.columns:
            df_in = df_in[df_in["hour.inc"] == 0].copy()

    req_vars = list(dict.fromkeys(req_vars))
    df_prep = check_prep(df_in, req_vars, type_arg=type_cols, require_data=True)
    df_prep = check_numeric(df_prep, [mod, obs, *var_obs_list, *var_mod_list])
    df_prep = df_prep.dropna().reset_index(drop=True)

    lo = float(min(df_prep[mod].min(), df_prep[obs].min()))
    hi = float(max(df_prep[mod].max(), df_prep[obs].max()))

    cq_res = conditionalQuantile(
        df_prep,
        obs=obs,
        mod=mod,
        type=type_cols,
        bins=bins,
        cols=cols_val,
        theme=theme,
        key_position="bottom",
        key_columns=1,
        auto_text=auto_text,
        plot=False,
    )
    cq_data = cq_res.data
    if isinstance(cq_res.plot, Figure):
        plt.close(cq_res.plot)

    cut_kwargs = {k: extra_args[k] for k in _CUT_KWARG_NAMES if k in extra_args}
    if type_cols:
        df_prep = cutData(df_prep, type=type_cols, **cut_kwargs)

    y_lo = lo
    y_hi = hi * 1.05
    bins_breaks = np.linspace(math.floor(lo), math.ceil(hi), int(bins))
    bin_width = float(bins_breaks[1] - bins_breaks[0])
    labs = bins_breaks[:-1] + 0.5 * bin_width

    rng = np.random.default_rng(seed)

    if other:
        assert stat_col is not None

        def _compute_other(sub: pd.DataFrame) -> pd.DataFrame:
            sub = sub.copy()
            sub["pred.cut"] = _bin_pred_cut(sub[mod].to_numpy(dtype=np.float64), bins_breaks, labs)
            counts = (
                sub.groupby(["pred.cut", stat_col], observed=True, sort=True)
                .size()
                .reset_index(name="n")
            )
            totals = counts.groupby("pred.cut", sort=False)["n"].transform("sum")
            counts["Freq"] = counts["n"] / totals
            return counts.drop(columns=["n"]).reset_index(drop=True)

        return_data = map_type(df_prep, type_cols=type_cols, fun=_compute_other, row_bind=True)
        if isinstance(df_prep[stat_col].dtype, pd.CategoricalDtype):
            return_data[stat_col] = pd.Categorical(
                return_data[stat_col],
                categories=df_prep[stat_col].cat.categories,
                ordered=df_prep[stat_col].cat.ordered,
            )
    else:
        def _compute_stat(sub: pd.DataFrame, st: str, v_obs: str, v_mod: str) -> pd.DataFrame:
            sub = sub.copy()
            sub["pred.cut"] = _bin_pred_cut(sub[mod].to_numpy(dtype=np.float64), bins_breaks, labs)
            stat_fn = STAT_FUNCTIONS[st]
            rows: list[dict[str, Any]] = []
            for pcut, grp in sub.groupby("pred.cut", sort=True):
                n_grp = len(grp)
                if n_grp <= 4:
                    rows.append({"pred.cut": float(pcut), "mean": math.nan, "lower": math.nan, "upper": math.nan})
                    continue
                vo_arr = grp[v_obs].to_numpy(dtype=np.float64)
                vm_arr = grp[v_mod].to_numpy(dtype=np.float64)
                boot_vals = np.empty(n_boot, dtype=np.float64)
                for b in range(n_boot):
                    idx = rng.integers(0, n_grp, size=n_grp)
                    samp = pd.DataFrame({v_obs: vo_arr[idx], v_mod: vm_arr[idx]})
                    val = float(stat_fn(samp, mod=v_mod, obs=v_obs)[st].iloc[0])
                    boot_vals[b] = val if math.isfinite(val) else math.nan

                finite_vals = boot_vals[~np.isnan(boot_vals)]
                if len(finite_vals) == 0:
                    m_v, lo_v, hi_v = math.nan, math.nan, math.nan
                else:
                    m_v = float(np.mean(finite_vals))
                    lo_v = float(np.quantile(finite_vals, 0.025))
                    hi_v = float(np.quantile(finite_vals, 0.975))
                rows.append({"pred.cut": float(pcut), "mean": m_v, "lower": lo_v, "upper": hi_v})
            out_df = pd.DataFrame(rows)
            out_df["statistic"] = st
            out_df["group"] = v_obs
            return out_df

        def _compute_all_stats(sub: pd.DataFrame) -> pd.DataFrame:
            parts = [
                _compute_stat(sub, st, vo, vm)
                for st in stat_list
                for vo, vm in zip(var_obs_list, var_mod_list)
            ]
            return pd.concat(parts, ignore_index=True)

        return_data = map_type(df_prep, type_cols=type_cols, fun=_compute_all_stats, row_bind=True)
        for col in ("mean", "lower", "upper"):
            arr = return_data[col].to_numpy(dtype=np.float64)
            return_data[col] = np.where(np.isinf(arr), math.nan, arr)
        return_data["statistic"] = pd.Categorical(return_data["statistic"], categories=stat_list, ordered=False)
        return_data["group"] = pd.Categorical(return_data["group"], categories=var_obs_list, ordered=False)

    fig = Figure(figsize=(11.5, 5.8), dpi=120, layout="constrained")
    FigureCanvasAgg(fig)
    cfg = theme_openair(theme=theme)
    fig.set_facecolor(cfg.plot_bg)

    subfigs = fig.subfigures(1, 2, wspace=0.04)
    _draw_left_cq_subfig(
        subfigs[0],
        cq_data=cq_data,
        type_cols=type_cols,
        bin_width=bin_width,
        cols_val=cols_val,
        theme=theme,
        auto_text=auto_text,
        extra_args=extra_args,
    )
    if other:
        assert stat_col is not None
        _draw_right_other_subfig(
            subfigs[1],
            other_results=return_data,
            stat_col=stat_col,
            type_cols=type_cols,
            bin_width=bin_width,
            y_lo=y_lo,
            y_hi=y_hi,
            col_var=col_var,
            theme=theme,
            auto_text=auto_text,
            panel_label_args=panel_label_args,
        )
    else:
        _draw_right_stat_subfig(
            subfigs[1],
            results=return_data,
            stat_list=stat_list,
            var_obs_list=var_obs_list,
            var_names=var_names,
            type_cols=type_cols,
            y_lo=y_lo,
            y_hi=y_hi,
            col_var=col_var,
            theme=theme,
            auto_text=auto_text,
            panel_label_args=panel_label_args,
        )

    title_txt = extra_args.get("title")
    if title_txt is not None:
        fig.suptitle(quickText(title_txt, auto_text=auto_text), fontsize=cfg.base_size * 1.2, fontweight="bold")

    if plot:
        fig.canvas.draw()

    return OpenairResult(
        plot=fig,
        data=return_data.reset_index(drop=True),
        call="conditionalEval",
    )
