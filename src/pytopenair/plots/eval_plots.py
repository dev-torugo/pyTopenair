"""Port of ``openair/R/TaylorDiagram.R`` and ``openair/R/conditionalQuantile.R``."""

from __future__ import annotations

import math
from typing import Any, Sequence
import warnings

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle
import numpy as np
import pandas as pd

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import _r_pretty, quickText, resolve_colour_opts
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    add_openair_legend,
    create_facet_figure,
    get_theme_cols,
)
from pytopenair.core.utilities import (
    check_has_data,
    check_key_position,
    check_numeric,
    check_prep,
    check_type,
    date_types,
    map_type,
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
        20: "o",
    }
    return mapping.get(int(shape), "o")


def TaylorDiagram(
    mydata: pd.DataFrame,
    obs: str = "obs",
    mod: str | Sequence[str] = "mod",
    group: str | Sequence[str] | None = None,
    type: str | Sequence[str] | None = None,
    normalise: bool = False,
    pos_cor: bool | None = None,
    cols: str | Sequence[str] | dict[str, Any] = _Missing("brewer1"),  # type: ignore[assignment]
    theme: str | ThemeConfig = "default",
    rms_col: str = "darkgoldenrod",
    cor_col: str = "black",
    arrow_lwd: float = 3.0,
    annotate: str = "centred\nRMS error",
    text_obs: str = "observed",
    key_title: str | None = _Missing(None),  # type: ignore[assignment]
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::TaylorDiagram`` — Taylor diagram for model evaluation."""
    del key_rows  # accepted for R signature compatibility
    extra_args = dict(kwargs)

    type_cols = normalise_type(type)
    group_cols = normalise_type(group)
    check_type(type_cols, max_types=2)
    key_position = check_key_position(key_position, key)

    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "qual")

    missing_kt = isinstance(key_title, _Missing)
    kt_val: Any = (group_cols[0] if group_cols else None) if missing_kt else key_title
    kt_val = _check_key_header(kt_val, extra_args)

    sd_lab = "standard deviation (normalised)" if normalise else "standard deviation"
    user_shape = extra_args.get("shape", 20)
    pt_size = float(extra_args.get("size", 2.0)) * 24.0
    fontsize = float(extra_args.get("fontsize", 11.0))

    mod_list = [mod] if isinstance(mod, str) else list(mod)
    combine = len(mod_list) == 2

    if group_cols and type_cols and any(g in type_cols for g in group_cols):
        raise ValueError("Can't have `group` also in `type`.")

    check_has_data(mydata, [obs, *mod_list])

    cut_kwargs = {
        k: extra_args[k]
        for k in (
            "hemisphere", "n_levels", "wd_res", "start_day", "start_season", "local_tz", "latitude", "longitude", "drop"
        )
        if k in extra_args
    }

    df = mydata.copy()
    df = cutData(df, type=type_cols, **cut_kwargs)

    two_grp = False
    orig_group: list[str] = []
    req_vars: list[str] = (["date"] if any(t in date_types for t in (type_cols or [])) else []) + [obs, *mod_list]

    if not group_cols:
        if "group" not in (type_cols or []) and "group" not in [obs, *mod_list]:
            df["group"] = pd.Categorical(["modelled"] * len(df), categories=["modelled"], ordered=False)
            group_var: str | None = "group"
            req_vars.append("group")
        else:
            group_var = None
    else:
        df = cutData(df, type=group_cols, **cut_kwargs)
        if len(group_cols) == 2:
            two_grp = True
            orig_group = list(group_cols)
            req_vars.extend(orig_group)
            comp = df[orig_group[0]].astype(str) + "___" + df[orig_group[1]].astype(str)
            cats = list(dict.fromkeys(comp.tolist()))
            df["newgrp"] = pd.Categorical(comp, categories=cats, ordered=False)
            group_var = "newgrp"
        else:
            group_var = group_cols[0]

        if group_var in date_types or any(t in date_types for t in (type_cols or [])):
            req_vars.append("date")
        req_vars.append(group_var)

    req_vars = list(dict.fromkeys(req_vars))
    df = check_prep(df, req_vars, type_arg=type_cols, remove_calms=True, require_data=True)
    df = check_numeric(df, [obs, *mod_list])
    df = df.dropna().reset_index(drop=True)

    def _calc_stats(sub: pd.DataFrame, mod_col: str) -> pd.DataFrame:
        o = sub[obs].to_numpy(dtype=np.float64)
        m = sub[mod_col].to_numpy(dtype=np.float64)
        r_val = float(np.corrcoef(o, m)[0, 1]) if len(o) > 1 and np.std(o) > 0 and np.std(m) > 0 else np.nan
        sd_obs = float(np.std(o, ddof=1)) if len(o) > 1 else np.nan
        sd_mod = float(np.std(m, ddof=1)) if len(m) > 1 else np.nan
        if normalise and sd_obs and not math.isnan(sd_obs):
            sd_mod = sd_mod / sd_obs
            sd_obs = 1.0
        return pd.DataFrame({"R": [r_val], "sd.obs": [sd_obs], "sd.mod": [sd_mod]})

    by_vars = ([group_var] if group_var else []) + (type_cols or [])
    results = map_type(df, by_vars or None, lambda sub: _calc_stats(sub, mod_list[0]), row_bind=True)

    positive_only = pos_cor if pos_cor is not None else not bool((results["R"] < 0).any())

    if combine:
        results_new = map_type(df, by_vars or None, lambda sub: _calc_stats(sub, mod_list[1]), row_bind=True)
        results["taylor_mod_id"] = mod_list[0]
        results_new["taylor_mod_id"] = mod_list[1]
        results = pd.concat([results, results_new], ignore_index=True)
        results["taylor_mod_id"] = pd.Categorical(results["taylor_mod_id"], categories=mod_list, ordered=True)

    if group_var is None:
        results["MyGroupVar"] = pd.Categorical(["MyGroupVar"] * len(results), categories=["MyGroupVar"])
        group_var = "MyGroupVar"

    if two_grp:
        split_df = results["newgrp"].astype(str).str.split("___", n=1, expand=True)
        for i, gcol in enumerate(orig_group):
            cats_g = list(dict.fromkeys(split_df[i].tolist()))
            results[gcol] = pd.Categorical(split_df[i], categories=cats_g, ordered=False)
        group_plot_col = orig_group[0]
        if missing_kt:
            kt_val = orig_group[0]
    else:
        results["newgrp"] = results[group_var]
        group_plot_col = group_var

    grp_levels = (
        list(results[group_plot_col].cat.categories)
        if isinstance(results[group_plot_col].dtype, pd.CategoricalDtype)
        else list(dict.fromkeys(results[group_plot_col].dropna().tolist()))
    )
    n_grps = max(1, len(grp_levels))
    pal = resolve_colour_opts(cols_val, n=n_grps)
    grp_color_map = {lv: pal[i % len(pal)] for i, lv in enumerate(grp_levels)}

    shape_seq = [user_shape] if not isinstance(user_shape, (list, tuple)) else list(user_shape)
    grp_shape_map = {lv: _r_shape_to_mpl(shape_seq[i % len(shape_seq)]) for i, lv in enumerate(grp_levels)}

    # Compute outer radius
    sd_all = np.concatenate([results["sd.obs"].dropna().to_numpy(), results["sd.mod"].dropna().to_numpy()])
    max_sd = float(np.max(sd_all)) if len(sd_all) else 1.0
    sd_ticks = _r_pretty(0.0, max_sd * 1.08, n=6)
    sd_ticks = sd_ticks[sd_ticks >= 0.0]
    r_max = float(sd_ticks[-1]) if len(sd_ticks) else max_sd * 1.1

    # Panels setup
    if not type_cols:
        panel_keys: list[tuple[Any, ...]] = [("default",)]
        panel_labels = ["default"]
        fig, axes_map, _ = create_facet_figure(
            panels=None, coord="cartesian", theme=theme, key_position=key_position, extra_args=extra_args, auto_text=auto_text
        )
    elif len(type_cols) == 1:
        t0 = type_cols[0]
        vals = (
            list(results[t0].cat.categories)
            if isinstance(results[t0].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(results[t0].dropna().tolist()))
        )
        panel_keys = [(v,) for v in vals]
        panel_labels = [str(v) for v in vals]
        fig, axes_map, _ = create_facet_figure(
            panels=panel_labels,
            nrow=extra_args.get("nrow"),
            ncol=extra_args.get("ncol"),
            coord="cartesian",
            theme=theme,
            key_position=key_position,
            sharex=True,
            sharey=True,
            extra_args=extra_args,
            auto_text=auto_text,
        )
    else:
        t0, t1 = type_cols[0], type_cols[1]
        v0 = (
            list(results[t0].cat.categories)
            if isinstance(results[t0].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(results[t0].dropna().tolist()))
        )
        v1 = (
            list(results[t1].cat.categories)
            if isinstance(results[t1].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(results[t1].dropna().tolist()))
        )
        panel_keys = [(a, b) for a in v0 for b in v1]
        panel_labels = [f"{a} | {b}" for a, b in panel_keys]
        fig, axes_map, _ = create_facet_figure(
            panels=panel_labels,
            nrow=extra_args.get("nrow", len(v0)),
            ncol=extra_args.get("ncol", len(v1)),
            coord="cartesian",
            theme=theme,
            key_position=key_position,
            sharex=True,
            sharey=True,
            extra_args=extra_args,
            auto_text=auto_text,
        )

    rms_mpl = _r_color_to_mpl(rms_col)
    cor_mpl = _r_color_to_mpl(cor_col)
    theta_max = math.pi / 2.0 if positive_only else math.pi
    x_breaks = [0.1 * k for k in range(1, 10)] + [0.95, 0.99]
    if not positive_only:
        x_breaks = [-0.99, -0.95] + [-0.1 * k for k in range(9, 0, -1)] + [0.0] + x_breaks

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        if not type_cols:
            sub = results
        elif len(type_cols) == 1:
            sub = results[results[type_cols[0]] == key_tuple[0]]
        else:
            sub = results[(results[type_cols[0]] == key_tuple[0]) & (results[type_cols[1]] == key_tuple[1])]

        sd_obs_val = float(sub["sd.obs"].iloc[0]) if not sub.empty else 1.0
        thetas_arc = np.linspace(0.0, theta_max, 360)

        # Radial SD grid arcs
        for rt in sd_ticks[1:]:
            ax.plot(rt * np.cos(thetas_arc), rt * np.sin(thetas_arc), color="#D9D9D9", linewidth=0.6, zorder=1)
        # Outer boundary arc & axes lines
        ax.plot(r_max * np.cos(thetas_arc), r_max * np.sin(thetas_arc), color="black", linewidth=0.9, zorder=2)
        ax.plot([-r_max if not positive_only else 0.0, r_max], [0.0, 0.0], color="black", linewidth=0.9, zorder=2)
        ax.plot([0.0, 0.0], [0.0, r_max], color="black", linewidth=0.8, zorder=2)

        # Correlation rays and outer labels
        for r_tick in x_breaks:
            ang = math.acos(max(-1.0, min(1.0, r_tick)))
            cx, cy = math.cos(ang), math.sin(ang)
            ax.plot([0.0, r_max * cx], [0.0, r_max * cy], color="#E5E5E5", linewidth=0.5, zorder=1)
            ax.plot([0.98 * r_max * cx, r_max * cx], [0.98 * r_max * cy, r_max * cy], color="black", linewidth=0.7, zorder=2)
            ax.text(
                1.035 * r_max * cx,
                1.035 * r_max * cy,
                f"{r_tick:g}",
                ha="center",
                va="center",
                fontsize=fontsize * 0.72,
                color=cor_mpl,
                rotation=math.degrees(ang) - 90.0 if positive_only else (math.degrees(ang) - 90.0),
                zorder=3,
            )

        # Correlation title
        if positive_only:
            ax.text(
                1.14 * r_max * math.cos(math.pi / 4.0),
                1.14 * r_max * math.sin(math.pi / 4.0),
                "correlation",
                ha="center",
                va="center",
                rotation=-45,
                fontsize=fontsize * 0.9,
                color=cor_mpl,
            )
        else:
            ax.text(0.0, 1.13 * r_max, "correlation", ha="center", va="center", fontsize=fontsize * 0.9, color=cor_mpl)

        # Observed SD dashed arc + observed point
        ax.plot(sd_obs_val * np.cos(thetas_arc), sd_obs_val * np.sin(thetas_arc), color="black", linestyle="--", linewidth=0.8, zorder=2)
        ax.scatter([sd_obs_val], [0.0], color="black", marker="o", s=pt_size * 1.1, zorder=6)

        # Centred RMSE contours centered at (sd_obs_val, 0) clipped inside outer arc
        max_crmse = math.hypot(r_max + (sd_obs_val if not positive_only else 0.0), r_max)
        crmse_levels = _r_pretty(0.0, max_crmse * 0.75, n=5)
        crmse_levels = crmse_levels[crmse_levels > 0.0]
        phi = np.linspace(0.0, math.pi, 360)
        for cr in crmse_levels:
            cx_pts = sd_obs_val + cr * np.cos(phi)
            cy_pts = cr * np.sin(phi)
            inside = (cx_pts ** 2 + cy_pts ** 2 <= r_max ** 2 + 1e-9) & (cy_pts >= 0.0)
            if positive_only:
                inside &= cx_pts >= -1e-9
            if np.any(inside):
                cx_v = np.where(inside, cx_pts, np.nan)
                cy_v = np.where(inside, cy_pts, np.nan)
                ax.plot(cx_v, cy_v, color=rms_mpl, linestyle="--", linewidth=0.8, zorder=2)
                valid_idx = np.where(inside)[0]
                mid_idx = valid_idx[len(valid_idx) // 2]
                ax.text(
                    cx_pts[mid_idx],
                    cy_pts[mid_idx],
                    f"{cr:g}",
                    color=rms_mpl,
                    fontsize=fontsize * 0.72,
                    ha="center",
                    va="bottom",
                    zorder=3,
                )

        # RMS annotation
        ax.text(
            0.92 * r_max if positive_only else 0.95 * r_max,
            0.92 * r_max,
            annotate,
            ha="right",
            va="top",
            color=rms_mpl,
            fontsize=fontsize * 0.85,
            zorder=4,
        )

        # Plot model points or arrows
        if combine:
            for gval, gsub in sub.groupby("newgrp", observed=True, sort=False):
                r1_row = gsub[gsub["taylor_mod_id"] == mod_list[0]]
                r2_row = gsub[gsub["taylor_mod_id"] == mod_list[1]]
                if r1_row.empty or r2_row.empty:
                    continue
                r1, s1 = float(r1_row["R"].iloc[0]), float(r1_row["sd.mod"].iloc[0])
                r2, s2 = float(r2_row["R"].iloc[0]), float(r2_row["sd.mod"].iloc[0])
                x1, y1 = s1 * r1, s1 * math.sqrt(max(0.0, 1.0 - r1 ** 2))
                x2, y2 = s2 * r2, s2 * math.sqrt(max(0.0, 1.0 - r2 ** 2))
                glvl = r1_row[group_plot_col].iloc[0]
                col = grp_color_map.get(glvl, "black")
                ax.add_patch(
                    FancyArrowPatch(
                        (x1, y1),
                        (x2, y2),
                        arrowstyle="-|>,head_length=5,head_width=3",
                        color=col,
                        linewidth=arrow_lwd / 2.0,
                        zorder=5,
                    )
                )
        else:
            for _, row in sub.iterrows():
                rv, sv = float(row["R"]), float(row["sd.mod"])
                if math.isnan(rv) or math.isnan(sv):
                    continue
                px = sv * rv
                py = sv * math.sqrt(max(0.0, 1.0 - rv ** 2))
                glvl = row[group_plot_col]
                ax.scatter(
                    [px],
                    [py],
                    color=grp_color_map.get(glvl, "black"),
                    marker=grp_shape_map.get(glvl, "o"),
                    s=pt_size,
                    zorder=5,
                )

        # Clean framing
        ax.set_aspect("equal", adjustable="box")
        x_lo = -1.12 * r_max if not positive_only else -0.05 * r_max
        ax.set_xlim(x_lo, 1.16 * r_max)
        ax.set_ylim(-0.05 * r_max, 1.18 * r_max)
        ax.set_xticks([t for t in sd_ticks if t <= r_max] if positive_only else [-t for t in reversed(sd_ticks) if t > 0] + [t for t in sd_ticks])
        ax.set_xticklabels([f"{abs(t):g}" for t in ax.get_xticks()])
        ax.set_yticks([t for t in sd_ticks if t <= r_max] if positive_only else [])
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if not positive_only:
            ax.spines["left"].set_visible(False)

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", sd_lab), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", sd_lab), auto_text=auto_text) if positive_only else None
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            if ylab is not None:
                ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            if ylab is not None:
                fig.supylabel(ylab)

    handles = []
    labels = []
    for lv in grp_levels:
        handles.append(
            Line2D(
                [0],
                [0],
                color=grp_color_map[lv],
                marker="None" if combine else grp_shape_map[lv],
                linestyle="-" if combine else "None",
                linewidth=arrow_lwd / 2.0 if combine else 0.0,
                markersize=6,
            )
        )
        labels.append(str(lv))
    handles.append(Line2D([0], [0], color="black", marker="o", linestyle="None", markersize=6))
    labels.append(text_obs)

    add_openair_legend(
        fig,
        handles,
        labels,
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

    return OpenairResult(plot=fig, data=results.reset_index(drop=True), call="TaylorDiagram")


def conditionalQuantile(
    mydata: pd.DataFrame,
    obs: str = "obs",
    mod: str = "mod",
    type: str | Sequence[str] | None = None,
    bins: int = 31,
    min_bin: Sequence[int] = (10, 20),
    cols: str | Sequence[str] = _Missing("YlOrRd"),  # type: ignore[assignment]
    theme: str | ThemeConfig = "default",
    key_columns: int = 2,
    key_rows: int | None = None,
    key_position: str = "bottom",
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::conditionalQuantile`` — conditional quantile evaluation plot."""
    del key_rows  # accepted for R signature compatibility
    extra_args = dict(kwargs)

    type_cols = normalise_type(type)
    check_type(type_cols, max_types=2)
    key_position = check_key_position(key_position, key)

    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "seq")

    req_vars: list[str] = (["date"] if any(t in date_types for t in (type_cols or [])) else []) + [mod, obs]
    req_vars = list(dict.fromkeys(req_vars))

    df = check_prep(mydata, req_vars, type_arg=type_cols, require_data=True)
    df = check_numeric(df, [mod, obs])
    df = df.dropna().reset_index(drop=True)

    cut_kwargs = {
        k: extra_args[k]
        for k in (
            "hemisphere", "n_levels", "wd_res", "start_day", "start_season", "local_tz", "latitude", "longitude", "drop"
        )
        if k in extra_args
    }
    if type_cols:
        df = cutData(df, type=type_cols, **cut_kwargs)

    lo = float(min(df[mod].min(), df[obs].min()))
    hi = float(max(df[mod].max(), df[obs].max()))
    bins_breaks = np.linspace(math.floor(lo), math.ceil(hi), int(bins))
    bin_width = float(bins_breaks[1] - bins_breaks[0])
    labs = bins_breaks[:-1] + 0.5 * bin_width
    n_bins = len(labs)

    if cols_val == "greyscale":
        ideal_col = "black"
        col_1, col_2, col_5 = "#BFBFBF", "#808080", "#404040"
    else:
        pal = resolve_colour_opts(cols_val, n=3)
        ideal_col = "#0080ff"
        col_1, col_2, col_5 = pal[0], pal[1], pal[2]

    def _compute_cq(sub: pd.DataFrame) -> dict[str, pd.DataFrame]:
        obs_vec = sub[obs].to_numpy(dtype=np.float64)
        pred_vec = sub[mod].to_numpy(dtype=np.float64)

        pred_idx = pd.cut(pred_vec, bins=bins_breaks, include_lowest=True, right=True, labels=False)
        obs_idx = pd.cut(obs_vec, bins=bins_breaks, include_lowest=True, right=True, labels=False)

        pred_cnt = np.zeros(n_bins, dtype=np.int64)
        obs_cnt = np.zeros(n_bins, dtype=np.int64)
        med = np.full(n_bins, np.nan, dtype=np.float64)
        q1 = np.full(n_bins, np.nan, dtype=np.float64)
        q2 = np.full(n_bins, np.nan, dtype=np.float64)
        q3 = np.full(n_bins, np.nan, dtype=np.float64)
        q4 = np.full(n_bins, np.nan, dtype=np.float64)

        for b in range(n_bins):
            m_p = pred_idx == b
            cnt_p = int(np.sum(m_p))
            pred_cnt[b] = cnt_p
            obs_cnt[b] = int(np.sum(obs_idx == b))
            if cnt_p > 0:
                vals = obs_vec[m_p]
                med[b] = float(np.median(vals))
                if cnt_p > int(min_bin[0]):
                    q1[b] = float(np.quantile(vals, 0.25))
                    q2[b] = float(np.quantile(vals, 0.75))
                if cnt_p > int(min_bin[1]):
                    q3[b] = float(np.quantile(vals, 0.10))
                    q4[b] = float(np.quantile(vals, 0.90))

        quant_df = pd.DataFrame({"x": labs, "med": med, "q1": q1, "q2": q2, "q3": q3, "q4": q4})
        hist_df = pd.DataFrame(
            {
                "x": np.concatenate([labs, labs]),
                "count": np.concatenate([pred_cnt, obs_cnt]),
                "hist_type": ["predicted"] * n_bins + ["observed"] * n_bins,
            }
        )
        obs_range_df = pd.DataFrame({"obs_min": [float(np.min(obs_vec))], "obs_max": [float(np.max(obs_vec))]})
        return {"quant": quant_df, "hist": hist_df, "obs_range": obs_range_df}

    records: list[dict[str, Any]] = []
    if not type_cols:
        if "date" in df.columns:
            dt = pd.to_datetime(df["date"])
            def_lbl = f"{dt.min().strftime('%d %B %Y')} to {dt.max().strftime('%d %B %Y')}"
        else:
            def_lbl = "all data"
        records.append({"default": def_lbl, "cq": _compute_cq(df)})
        all_res = pd.DataFrame(records)
        panel_keys: list[tuple[Any, ...]] = [("default",)]
        panel_labels = ["default"]
        fig, axes_map, _ = create_facet_figure(
            panels=None, coord="cartesian", theme=theme, key_position=key_position, extra_args=extra_args, auto_text=auto_text
        )
    else:
        for keys, grp in df.groupby(type_cols, observed=True, sort=True):
            if not isinstance(keys, tuple):
                keys = (keys,)
            rec = {col: val for col, val in zip(type_cols, keys)}
            rec["cq"] = _compute_cq(grp)
            records.append(rec)
        all_res = pd.DataFrame(records)
        if len(type_cols) == 1:
            t0 = type_cols[0]
            vals = list(dict.fromkeys(all_res[t0].tolist()))
            panel_keys = [(v,) for v in vals]
            panel_labels = [str(v) for v in vals]
            nrow, ncol = extra_args.get("nrow"), extra_args.get("ncol")
        else:
            t0, t1 = type_cols[0], type_cols[1]
            v0 = list(dict.fromkeys(all_res[t0].tolist()))
            v1 = list(dict.fromkeys(all_res[t1].tolist()))
            panel_keys = [(a, b) for a in v0 for b in v1]
            panel_labels = [f"{a} | {b}" for a, b in panel_keys]
            nrow = extra_args.get("nrow", len(v0))
            ncol = extra_args.get("ncol", len(v1))

        fig, axes_map, _ = create_facet_figure(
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

    obs_min_g = min(float(r["obs_range"]["obs_min"].iloc[0]) for r in all_res["cq"])
    obs_max_g = max(float(r["obs_range"]["obs_max"].iloc[0]) for r in all_res["cq"])
    max_pred_cnt = max(
        float(r["hist"].loc[r["hist"]["hist_type"] == "predicted", "count"].max()) for r in all_res["cq"]
    )
    max_pred_cnt = max(1.0, max_pred_cnt)

    def _norm_count(cnt: np.ndarray) -> np.ndarray:
        return obs_min_g + (cnt / max_pred_cnt) * (obs_max_g - obs_min_g)

    for idx_p, (key_tuple, plabel) in enumerate(zip(panel_keys, panel_labels)):
        ax = axes_map[plabel]
        if not type_cols:
            cq_item = all_res["cq"].iloc[0]
        elif len(type_cols) == 1:
            cq_item = all_res.loc[all_res[type_cols[0]] == key_tuple[0], "cq"].iloc[0]
        else:
            cq_item = all_res.loc[
                (all_res[type_cols[0]] == key_tuple[0]) & (all_res[type_cols[1]] == key_tuple[1]), "cq"
            ].iloc[0]

        qdf = cq_item["quant"]
        hdf = cq_item["hist"]
        orng = cq_item["obs_range"]

        h_pred = hdf[hdf["hist_type"] == "predicted"]
        h_obs = hdf[hdf["hist_type"] == "observed"]

        for _, hrow in h_pred.iterrows():
            ht = float(_norm_count(np.array([hrow["count"]], dtype=np.float64))[0])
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
        for _, hrow in h_obs.iterrows():
            ht = float(_norm_count(np.array([hrow["count"]], dtype=np.float64))[0])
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

        ax2 = ax.twinx()
        ax2.set_ylim(0.0, max_pred_cnt)
        if idx_p == len(panel_labels) - 1:
            ax2.set_ylabel("sample size for histograms", fontsize=10)
        else:
            ax2.set_yticklabels([])

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", "predicted value"), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", "observed value"), auto_text=auto_text)
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            fig.supylabel(ylab)

    handles = [
        Patch(facecolor=col_1, edgecolor=col_1, alpha=2.0 / 3.0),
        Patch(facecolor=col_2, edgecolor=col_2, alpha=2.0 / 3.0),
        Line2D([0], [0], color=col_5, linewidth=1.6),
        Line2D([0], [0], color=ideal_col, linewidth=1.5),
    ]
    labels = ["25/75th percentile", "10/90th percentile", "median", "perfect model"]
    add_openair_legend(
        fig,
        handles,
        labels,
        key_position=key_position,
        title=None,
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

    return OpenairResult(plot=fig, data=all_res.reset_index(drop=True), call="conditionalQuantile")
