"""1:1 Python port of ``openair/R/windRose.R`` — ``windRose`` and ``pollutionRose``."""

from __future__ import annotations

import math
from typing import Any, Sequence
import warnings

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pytopenair.core.colors import openColors
from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import (
    _r_pretty,
    get_labels_from_breaks,
    quickText,
    resolve_colour_opts,
)
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    add_openair_colorbar,
    add_openair_legend,
    annotate_compass_points,
    create_facet_figure,
    get_theme_cols,
    labs_openair,
    resolve_compass_points,
    resolve_linetype,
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


def _is_na_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except Exception:
        return False


def _wrap_wd_label(x: float | np.ndarray) -> str | np.ndarray:
    arr = np.asarray(x, dtype=float)
    arr = np.where(arr > 180.0, arr - 360.0, arr)
    arr = np.round(arr, 1)
    if arr.ndim == 0:
        v = float(arr)
        return f"+{v:g}" if v >= 0 else f"{v:g}"
    return np.array([f"+{v:g}" if v >= 0 else f"{v:g}" for v in arr])


def _check_key_header(key_title: Any, extra_args: dict[str, Any]) -> Any:
    if "key_header" in extra_args or "key_footer" in extra_args or "key.header" in extra_args or "key.footer" in extra_args:
        warnings.warn(
            "`key_header` and `key_footer` are deprecated. Please use `key_title`.",
            UserWarning,
            stacklevel=3,
        )
        parts = [
            extra_args.get("key_header") or extra_args.get("key.header"),
            extra_args.get("key_footer") or extra_args.get("key.footer"),
        ]
        parts = [str(p) for p in parts if p is not None]
        if parts:
            return "\n".join(parts)
    return key_title


def _apply_offset_rorigin(ax: Any, max_r: float, offset: float) -> None:
    if offset > 0 and offset < 100 and max_r > 0:
        ax.set_rorigin(-max_r * (offset / (100.0 - offset)))
    else:
        ax.set_rorigin(0.0)


def _legend_loc_kw(key_position: str) -> dict[str, str]:
    mapping = {
        "right": "outside center right",
        "left": "outside center left",
        "top": "outside upper center",
        "bottom": "outside lower center",
    }
    return {"loc": mapping.get(key_position, "outside center right")}


def _groupby_cols(cols: Sequence[str]) -> Any:
    return cols[0] if len(cols) == 1 else list(cols)


def windRose(
    mydata: pd.DataFrame,
    ws: str = "ws",
    wd: str = "wd",
    ws2: str | float | None = None,
    wd2: str | float | None = None,
    ws_int: float = 2,
    angle: float = 30,
    type: str | Sequence[str] | None = None,
    calm_thresh: float = 0,
    bias_corr: bool = True,
    cols: Any = "default",
    theme: str | ThemeConfig | None = "default",
    grid_line: float | dict[str, Any] | None = None,
    width: float = 0.9,
    seg: float = 0.9,
    auto_text: bool = True,
    breaks: int | float | Sequence[float] = 4,
    offset: float = 10,
    normalise: bool = False,
    max_freq: float | None = None,
    paddle: bool = True,
    key_title: str = "(m/s)",
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "bottom",
    dig_lab: int = 5,
    include_lowest: bool = False,
    statistic: str | dict[str, Any] = "prop.count",
    pollutant: str | None = None,
    annotate: bool = True,
    angle_scale: float = 315,
    compass_points: int = 4,
    border: str | None = None,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Traditional wind rose plot (port of ``openair::windRose``)."""
    type_list = normalise_type(type)
    key_position = check_key_position(key_position, key)
    resolve_compass_points(compass_points)

    cols_missing = cols == "default"
    if cols_missing:
        cols = get_theme_cols(cols, theme, "seq")

    if isinstance(cols, str) and cols == "greyscale":
        calm_col = "black"
    else:
        calm_col = "forestgreen"

    check_vars = [ws, wd] + ([pollutant] if pollutant is not None else [])
    mydata = check_numeric(mydata, vars_=check_vars)
    check_has_data(mydata, check_vars)

    diff = (not _is_na_scalar(ws2)) and (not _is_na_scalar(wd2))
    if diff and angle == 30:
        angle = 10

    if 360.0 / float(angle) != round(360.0 / float(angle)):
        warnings.warn(
            "`angle` will produce some spoke overlap. Use an angle dividing cleanly into 360.",
            UserWarning,
            stacklevel=2,
        )
    angle = max(float(angle), 3.0)

    check_type(type_list, max_types=2)
    extra_args = dict(kwargs)

    # Preset statistics
    if isinstance(statistic, str):
        ok_stat = ("prop.count", "prop.mean", "abs.count", "frequency")
        if statistic not in ok_stat:
            raise ValueError(f"`statistic` must be one of {ok_stat}, got {statistic!r}.")
        if statistic == "prop.count":
            stat_fun = len
            stat_unit = "%"
            stat_scale = "all"
            stat_lab = "Frequency of counts by wind direction (%)"
            stat_fun2 = lambda arr: f"{float(np.nanmean(arr)):.{dig_lab}g}"
            stat_lab2 = "mean"
            stat_labcalm = lambda x: np.round(x, 1)
        elif statistic == "prop.mean":
            stat_fun = lambda arr: float(np.nansum(arr))
            stat_unit = "%"
            stat_scale = "panel"
            stat_lab = "Proportion contribution to the mean (%)"
            stat_fun2 = lambda arr: f"{float(np.nanmean(arr)):.5g}"
            stat_lab2 = "mean"
            stat_labcalm = lambda x: np.round(x, 1)
        else:  # abs.count / frequency
            stat_fun = len
            stat_unit = ""
            stat_scale = "none"
            stat_lab = "Count by wind direction"
            stat_fun2 = lambda arr: str(int(round(len(arr))))
            stat_lab2 = "count"
            stat_labcalm = lambda x: np.round(x, 0)
    elif isinstance(statistic, dict):
        stat_fun = statistic["fun"]
        stat_unit = statistic["unit"]
        stat_scale = statistic["scale"]
        stat_lab = statistic["lab"]
        stat_fun2 = statistic["fun2"]
        stat_lab2 = statistic["lab2"]
        stat_labcalm = statistic["labcalm"]
    else:
        raise TypeError("`statistic` must be a string or a dict.")

    vars_req = [wd, ws]
    rm_neg = True
    if diff:
        ws2_str = str(ws2)
        wd2_str = str(wd2)
        mydata = mydata.copy()
        mydata[".ws_bias"] = mydata[ws2_str] - mydata[ws]
        mydata[".wd_bias"] = ((mydata[wd2_str] - mydata[wd]) + 180.0) % 360.0 - 180.0
        vars_req = [wd, ws, ".ws_bias", ".wd_bias"]
        rm_neg = False
        seg = 1.0

    if type_list and any(t in date_types for t in type_list):
        vars_req.append("date")
    if pollutant is not None:
        vars_req.append(pollutant)

    cut_kwargs = {k: v for k, v in extra_args.items() if k in ("hemisphere", "latitude", "longitude", "local_tz", "wd_res", "start_day", "start_season", "n_levels")}
    mydata = cutData(mydata, type_list, **cut_kwargs)
    mydata = check_prep(
        mydata,
        vars_req,
        type_list,
        remove_negative_ws=rm_neg,
        ws=ws,
        wd=wd,
        require_data=True,
    )
    mydata_orig = mydata.copy()

    mydata = mydata[mydata[ws].notna()].copy()
    pol_col = pollutant if pollutant is not None else ws
    mydata["x"] = mydata[pol_col].to_numpy(dtype=float)

    wd_binned = angle * np.ceil(mydata[wd].to_numpy(dtype=float) / angle - 0.5)
    wd_binned[wd_binned == 0] = 360.0
    if calm_thresh == 0:
        wd_binned[mydata[ws].to_numpy(dtype=float) == 0] = -999.0
    else:
        wd_binned[mydata[ws].to_numpy(dtype=float) < calm_thresh] = -999.0
    mydata[wd] = wd_binned

    wd_res = int(extra_args.get("wd_res", extra_args.get("wd.res", 8)))
    wd_layout = bool(type_list and "wd" in type_list)

    # ------------------------------------------------------------------
    # Comparison branch (ws2 / wd2 supplied)
    # ------------------------------------------------------------------
    if diff:
        group_cols = list(type_list) if type_list else []
        non_calm = mydata[(mydata[wd] != -999) & mydata[".ws_bias"].notna()].copy()
        diff_results = (
            non_calm.groupby([wd] + group_cols, observed=True, sort=True)
            .agg(mean_ws_bias=(".ws_bias", "mean"), n=(".ws_bias", "size"))
            .reset_index()
        )
        if wd != "wd":
            diff_results = diff_results.rename(columns={wd: "wd"})

        valid_wd_bias = mydata[mydata[".wd_bias"].notna()].copy()
        valid_wd_bias["_sin"] = np.sin(np.deg2rad(valid_wd_bias[".wd_bias"]))
        valid_wd_bias["_cos"] = np.cos(np.deg2rad(valid_wd_bias[".wd_bias"]))
        if group_cols:
            wd_bias_panel = (
                valid_wd_bias.groupby(group_cols, observed=True, sort=True)
                .agg(u=("_sin", "mean"), v=("_cos", "mean"), mean_ws_bias=(".ws_bias", "mean"))
                .reset_index()
            )
        else:
            wd_bias_panel = pd.DataFrame(
                {
                    "u": [float(valid_wd_bias["_sin"].mean())],
                    "v": [float(valid_wd_bias["_cos"].mean())],
                    "mean_ws_bias": [float(valid_wd_bias[".ws_bias"].mean())],
                }
            )
        wd_bias_panel["panel_wd_bias"] = (np.degrees(np.arctan2(wd_bias_panel["u"], wd_bias_panel["v"])) % 360.0)

        max_abs_bias = float(np.nanmax(np.abs(diff_results["mean_ws_bias"]))) if len(diff_results) else 1.0
        if not np.isfinite(max_abs_bias) or max_abs_bias == 0:
            max_abs_bias = 1.0
        if max_freq is not None:
            max_abs_bias = float(max_freq) / 2.0

        r0 = max_abs_bias * 1.5
        total_r = r0 + max_abs_bias * 1.2
        bias_pretty = _r_pretty(-max_abs_bias * 1.1, max_abs_bias * 1.1, n=5)
        valid_b = (r0 + bias_pretty >= 0) & (r0 + bias_pretty <= total_r)
        grid_breaks_r = r0 + bias_pretty[valid_b]
        grid_labels_v = bias_pretty[valid_b]

        if isinstance(grid_line, dict):
            grid_lty = resolve_linetype(grid_line.get("lty", 1))
            grid_col = _r_color_to_mpl(grid_line.get("col", "grey85"))
        else:
            grid_lty = "-"
            grid_col = _r_color_to_mpl("grey85")

        if cols_missing:
            div_cols = [_r_color_to_mpl(c) for c in ("steelblue3", "white", "tomato2")]
        else:
            div_cols = openColors(cols, n=3)

        import matplotlib.colors as mcolors
        cmap = mcolors.LinearSegmentedColormap.from_list("wind_diff", div_cols)
        norm_c = mcolors.TwoSlopeNorm(vmin=-max_abs_bias, vcenter=0.0, vmax=max_abs_bias)

        if key_title == "(m/s)":
            key_title = "ws bias\n(m/s)"

        panels = None
        if group_cols:
            panel_keys = list(diff_results.groupby(_groupby_cols(group_cols), observed=True, sort=True).groups.keys())
            panels = [str(k) if not isinstance(k, tuple) else " | ".join(map(str, k)) for k in panel_keys]

        fig, axes_map, cfg = create_facet_figure(
            panels=panels,
            nrow=extra_args.get("nrow"),
            ncol=extra_args.get("ncol"),
            wd_layout=wd_layout,
            wd_res=wd_res,
            coord="radial",
            theme=theme,
            key_position=key_position,
            extra_args=extra_args,
            auto_text=auto_text,
        )

        bar_width = math.radians(angle * seg)
        for p_idx, (p_key, ax) in enumerate(axes_map.items()):
            if group_cols:
                mask = (
                    diff_results[group_cols[0]].astype(str) == p_key
                    if len(group_cols) == 1
                    else diff_results[group_cols].astype(str).agg(" | ".join, axis=1) == p_key
                )
                sub = diff_results[mask]
                pmask = (
                    wd_bias_panel[group_cols[0]].astype(str) == p_key
                    if len(group_cols) == 1
                    else wd_bias_panel[group_cols].astype(str).agg(" | ".join, axis=1) == p_key
                )
                prow = wd_bias_panel[pmask].iloc[0]
            else:
                sub = diff_results
                prow = wd_bias_panel.iloc[0]

            thetas = np.deg2rad(sub["wd"].to_numpy(dtype=float))
            biases = sub["mean_ws_bias"].to_numpy(dtype=float)
            bottoms = np.minimum(r0, r0 + biases)
            heights = np.abs(biases)
            bar_cols = cmap(norm_c(biases))
            ax.bar(thetas, heights, width=bar_width, bottom=bottoms, color=bar_cols, edgecolor="none", zorder=2)

            theta_ring = np.linspace(0, 2 * np.pi, 361)
            ax.plot(theta_ring, np.full_like(theta_ring, r0), color="#4D4D4D", linewidth=0.8, zorder=3)
            arr_th = math.radians(float(prow["panel_wd_bias"]))
            ax.annotate(
                "",
                xy=(arr_th, r0),
                xytext=(arr_th, 0.0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.4),
                zorder=4,
            )

            ax.set_ylim(0, total_r)
            _apply_offset_rorigin(ax, total_r, offset)
            ax.set_yticks(grid_breaks_r)
            ax.set_yticklabels([f"{v:g} m/s" for v in grid_labels_v], fontsize=cfg.base_size * 0.75)
            ax.set_rlabel_position(angle_scale)
            ax.yaxis.grid(True, color=grid_col, linestyle=grid_lty, linewidth=0.5)
            if annotate:
                annotate_compass_points(ax, size=cfg.base_size * 0.9, theme=theme, points=compass_points)
                ax.text(
                    0.99,
                    0.01,
                    f"ws bias = {prow['mean_ws_bias']:.2f} m/s\nwd bias = {_wrap_wd_label(prow['panel_wd_bias'])}\u00b0",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=cfg.base_size * 0.78,
                    color=calm_col,
                )
            else:
                ax.set_xticks([])

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_c)
        sm.set_array([])
        add_openair_colorbar(
            fig,
            sm,
            axes=list(axes_map.values()),
            key_position=key_position,
            title=key_title,
            theme=theme,
            auto_text=auto_text,
        )
        labs = labs_openair(
            extra_args,
            auto_text=auto_text,
            caption="Mean wind speed bias (test \u2212 reference) by reference direction" if annotate else None,
        )
        if labs["caption"] is not None:
            fig.text(0.5, 0.01, labs["caption"], ha="center", va="bottom", fontsize=cfg.base_size * 0.8, color=cfg.caption_color)

        return OpenairResult(plot=fig, data=diff_results, call="windRose")

    # ------------------------------------------------------------------
    # Standard windRose / pollutionRose binning
    # ------------------------------------------------------------------
    if isinstance(breaks, (int, float, np.number)) or (isinstance(breaks, (list, tuple, np.ndarray)) and len(breaks) == 1):
        n_b = int(breaks[0] if isinstance(breaks, (list, tuple, np.ndarray)) else breaks)
        brks = np.arange(0, n_b, dtype=float) * float(ws_int)
    else:
        brks = np.asarray(breaks, dtype=float)

    max_x = float(np.nanmax(mydata["x"]))
    min_x = float(np.nanmin(mydata["x"]))
    if np.max(brks) < max_x:
        brks = np.append(brks, max_x)
    if np.min(brks) > min_x:
        warnings.warn("Some values are below minimum break.", UserWarning, stacklevel=2)

    brks = np.unique(brks)
    interval_labels = get_labels_from_breaks(brks, sep=" to ", dig_lab=dig_lab)
    mydata["x_cat"] = pd.cut(
        mydata["x"],
        bins=brks,
        labels=interval_labels,
        include_lowest=include_lowest,
        right=True,
    )

    def _prepare_rose_data(df_sub: pd.DataFrame) -> pd.DataFrame:
        if df_sub["x_cat"].isna().all():
            return pd.DataFrame(
                {
                    "wd": [np.nan],
                    "interval": pd.Categorical([np.nan], categories=interval_labels),
                    "value": [np.nan],
                    "freqs": [np.nan],
                    "calm": [100.0],
                    "panel.fun": [np.nan],
                    "mean.wd": [np.nan],
                }
            )

        all_n = float(stat_fun(df_sub[wd]))
        calm_vals = df_sub.loc[df_sub[wd] == -999, pol_col]
        calm_n = float(stat_fun(calm_vals)) if len(calm_vals) > 0 else 0.0

        non_calm = df_sub[df_sub[wd].notna() & (df_sub[wd] != -999)].copy()
        wd_vals = np.sort(non_calm[wd].unique())

        grouped = (
            non_calm.groupby([wd, "x_cat"], observed=True)[pol_col]
            .apply(lambda s: float(stat_fun(s.to_numpy())))
            .reset_index(name="value")
        )
        full_idx = pd.MultiIndex.from_product([wd_vals, interval_labels], names=["wd", "interval"])
        grouped = grouped.rename(columns={wd: "wd", "x_cat": "interval"})
        res_df = (
            grouped.set_index(["wd", "interval"])
            .reindex(full_idx, fill_value=0.0)
            .reset_index()
        )
        res_df["value"] = res_df["value"].fillna(0.0)

        if stat_scale == "all":
            calm_n = (calm_n / all_n) * 100.0 if all_n > 0 else 0.0
            res_df["value"] = (res_df["value"] / all_n) * 100.0 if all_n > 0 else 0.0
        elif stat_scale == "panel":
            total = float(stat_fun(res_df["value"])) + calm_n
            if total > 0:
                calm_n = (calm_n / total) * 100.0
                res_df["value"] = (res_df["value"] / total) * 100.0

        freqs_df = non_calm.groupby(wd, observed=True).size().reset_index(name="freqs").rename(columns={wd: "wd"})

        wd_arr = df_sub[wd].to_numpy(dtype=float)
        u_m = float(np.nanmean(np.sin(2.0 * np.pi * wd_arr / 360.0)))
        v_m = float(np.nanmean(np.cos(2.0 * np.pi * wd_arr / 360.0)))
        mean_wd = math.degrees(math.atan2(u_m, v_m))
        if not math.isnan(mean_wd):
            if mean_wd < 0:
                mean_wd += 360.0
            if mean_wd > 180:
                mean_wd -= 360.0

        res_df = res_df.merge(freqs_df, on="wd", how="left")
        res_df["calm"] = calm_n
        res_df["panel.fun"] = str(stat_fun2(df_sub[pol_col].to_numpy(dtype=float)))
        res_df["mean.wd"] = mean_wd
        return res_df

    results = map_type(mydata, type_list, _prepare_rose_data, row_bind=True)
    results["calm"] = stat_labcalm(results["calm"].to_numpy(dtype=float))
    results["mean.wd"] = stat_labcalm(results["mean.wd"].to_numpy(dtype=float))

    # Bias correction
    def _apply_bias_corr(res_sub: pd.DataFrame) -> pd.DataFrame:
        if type_list:
            mask = np.ones(len(mydata_orig), dtype=bool)
            for tc in type_list:
                mask &= mydata_orig[tc].astype(str).to_numpy() == str(res_sub[tc].iloc[0])
            wd_orig = mydata_orig.loc[mask, wd].to_numpy(dtype=float)
        else:
            wd_orig = mydata_orig[wd].to_numpy(dtype=float)

        valid_wd = wd_orig[~np.isnan(wd_orig)]
        if len(valid_wd) == 0 or not np.all(np.round(valid_wd) % 10 == 0):
            return res_sub

        bins = angle * np.ceil(np.arange(10.0, 361.0, 10.0) / angle - 0.5)
        bins[bins == 0] = 360.0
        uniq_b, counts = np.unique(bins, return_counts=True)
        cf_map = dict(zip(uniq_b, float(np.mean(counts)) / counts))
        cf_vals = res_sub["wd"].map(cf_map).fillna(1.0)
        res_sub = res_sub.copy()
        res_sub["value"] = res_sub["value"] * cf_vals
        return res_sub

    if bias_corr:
        if type_list:
            parts = []
            for _, grp in results.groupby(_groupby_cols(type_list), observed=True, sort=True):
                parts.append(_apply_bias_corr(grp))
            results = pd.concat(parts, ignore_index=True)
        else:
            results = _apply_bias_corr(results)

    grp_wd_type = ["wd"] + (list(type_list) if type_list else [])
    if normalise:
        results[".total"] = results.groupby(_groupby_cols(grp_wd_type), observed=True)["value"].transform("sum")
        if type_list:
            results["freq"] = results[".total"] / results.groupby(_groupby_cols(type_list), observed=True)[".total"].transform("sum")
            results["norm"] = results["freq"] / results.groupby(_groupby_cols(type_list), observed=True)["freq"].transform("max")
        else:
            tot_sum = float(results[".total"].sum())
            results["freq"] = results[".total"] / tot_sum if tot_sum > 0 else 0.0
            max_f = float(results["freq"].max())
            results["norm"] = results["freq"] / max_f if max_f > 0 else 0.0
        results["value"] = np.where(results[".total"] > 0, results["value"] / results[".total"], 0.0)
        results = results.drop(columns=[".total"])
        stat_lab = "Normalised by wind sector"
        stat_unit = ""
        seg = 1.0
    else:
        results["norm"] = np.nan

    if max_freq is None:
        totals = results.groupby(grp_wd_type, observed=True)["value"].sum()
        max_freq_val = float(totals.max()) if len(totals) else 10.0
    else:
        max_freq_val = float(max_freq)
    if not np.isfinite(max_freq_val) or max_freq_val <= 0:
        max_freq_val = 1.0

    if isinstance(grid_line, dict):
        grid_value = grid_line.get("value")
        grid_lty = resolve_linetype(grid_line.get("lty", 1))
        grid_col = _r_color_to_mpl(grid_line.get("col", "grey85"))
    else:
        grid_value = grid_line
        grid_lty = "-"
        grid_col = _r_color_to_mpl("grey85")

    # Prepare cumulative values for plotting
    results["interval"] = pd.Categorical(results["interval"], categories=interval_labels, ordered=True)
    results = results.sort_values(grp_wd_type + ["interval"]).reset_index(drop=True)
    results["cum_value"] = results.groupby(grp_wd_type, observed=True)["value"].cumsum()
    results["lag_value"] = results["cum_value"] - results["value"]

    key_title = _check_key_header(key_title, extra_args)
    pal_cols = resolve_colour_opts(cols, n=len(interval_labels))

    panels = None
    if type_list:
        panel_keys = list(results.groupby(_groupby_cols(type_list), observed=True, sort=True).groups.keys())
        panels = [str(k) if not isinstance(k, tuple) else " | ".join(map(str, k)) for k in panel_keys]

    fig, axes_map, cfg = create_facet_figure(
        panels=panels,
        nrow=extra_args.get("nrow"),
        ncol=extra_args.get("ncol"),
        wd_layout=wd_layout,
        wd_res=wd_res,
        coord="radial",
        theme=theme,
        key_position=key_position,
        extra_args=extra_args,
        auto_text=auto_text,
    )

    if normalise or not paddle:
        paddle_widths = [math.radians(angle * seg)] * len(interval_labels)
    else:
        box_w = np.linspace(0.002 ** 0.25, 0.016 ** 0.25, len(interval_labels)) ** 4
        box_w = box_w / np.max(box_w) if np.max(box_w) > 0 else np.ones_like(box_w)
        paddle_widths = [math.radians(angle * seg * width) * (0.25 + 0.75 * float(bw)) for bw in box_w]

    edge_c = _r_color_to_mpl(border) if border is not None and not _is_na_scalar(border) else "none"
    y_max_lim = max_freq_val if normalise else max_freq_val * 1.08

    if grid_value is not None:
        y_ticks = np.arange(0.0, max_freq_val + 1e-9, float(grid_value))
    else:
        y_ticks = _r_pretty(0.0, max_freq_val, n=5)
        y_ticks = y_ticks[(y_ticks >= 0) & (y_ticks <= y_max_lim)]

    for p_key, ax in axes_map.items():
        if type_list:
            mask = (
                results[type_list[0]].astype(str) == p_key
                if len(type_list) == 1
                else results[type_list].astype(str).agg(" | ".join, axis=1) == p_key
            )
            sub = results[mask]
        else:
            sub = results

        for i_idx, lbl in enumerate(interval_labels):
            s_i = sub[(sub["interval"] == lbl) & (sub["value"] > 0) & sub["wd"].notna()]
            if len(s_i) == 0:
                continue
            thetas = np.deg2rad(s_i["wd"].to_numpy(dtype=float))
            heights = s_i["value"].to_numpy(dtype=float)
            bottoms = s_i["lag_value"].to_numpy(dtype=float)
            ax.bar(
                thetas,
                heights,
                width=paddle_widths[i_idx],
                bottom=bottoms,
                color=pal_cols[i_idx],
                edgecolor=edge_c,
                linewidth=0.4 if edge_c != "none" else 0.0,
                zorder=2,
            )

        if normalise:
            s_first = sub[sub["interval"] == interval_labels[0]]
            s_first = s_first[s_first["norm"].notna() & (s_first["norm"] > 0)]
            if len(s_first):
                ax.bar(
                    np.deg2rad(s_first["wd"].to_numpy(dtype=float)),
                    s_first["norm"].to_numpy(dtype=float),
                    width=math.radians(angle * seg),
                    bottom=0.0,
                    facecolor="none",
                    edgecolor="black",
                    linewidth=0.8,
                    zorder=4,
                )

        ax.set_ylim(0.0, y_max_lim)
        _apply_offset_rorigin(ax, y_max_lim, offset)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{v:g}{stat_unit}" for v in y_ticks], fontsize=cfg.base_size * 0.75)
        ax.set_rlabel_position(angle_scale)
        ax.yaxis.grid(True, color=grid_col, linestyle=grid_lty, linewidth=0.5)

        if annotate:
            annotate_compass_points(ax, size=cfg.base_size * 0.9, theme=theme, points=compass_points)
            p_fun_txt = sub["panel.fun"].iloc[0] if len(sub) else ""
            calm_txt = sub["calm"].iloc[0] if len(sub) else ""
            ax.text(
                0.99,
                0.01,
                f"{stat_lab2} = {p_fun_txt}\ncalm = {calm_txt}{stat_unit}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=cfg.base_size * 0.78,
                color=calm_col,
            )
        else:
            ax.set_xticks([])

    handles = [mpatches.Patch(facecolor=pal_cols[i], edgecolor=edge_c if edge_c != "none" else "none") for i in range(len(interval_labels))]
    add_openair_legend(
        fig,
        handles,
        interval_labels,
        key_position=key_position,
        title=key_title,
        reverse=True,
        ncol=key_columns,
        theme=theme,
        auto_text=auto_text,
        **_legend_loc_kw(key_position),
    )
    labs = labs_openair(extra_args, auto_text=auto_text, caption=stat_lab if annotate else None)
    if labs["caption"] is not None:
        fig.text(0.5, 0.01, labs["caption"], ha="center", va="bottom", fontsize=cfg.base_size * 0.8, color=cfg.caption_color)

    # Pivot back to wide format (Interval1, Interval2, ...) matching R output
    valid_res = results[results["interval"].notna()].copy()
    valid_res["_idx"] = valid_res["interval"].cat.codes + 1
    valid_res["_iname"] = "Interval" + valid_res["_idx"].astype(str)
    valid_res["cum_val"] = valid_res["cum_value"]

    id_cols = (list(type_list) if type_list else []) + ["wd", "freqs", "calm", "panel.fun", "mean.wd", "norm"]
    if "freq" in valid_res.columns:
        id_cols.append("freq")
    newdata = valid_res.pivot(index=id_cols, columns="_iname", values="cum_val").reset_index()
    newdata.columns.name = None
    int_cols = [f"Interval{i}" for i in range(1, len(interval_labels) + 1) if f"Interval{i}" in newdata.columns]
    newdata = newdata[id_cols + int_cols].sort_values((list(type_list) if type_list else []) + ["wd"]).reset_index(drop=True)
    newdata.attrs["intervals"] = list(interval_labels)

    return OpenairResult(plot=fig, data=newdata, call="windRose")


def pollutionRose(
    mydata: pd.DataFrame,
    pollutant: str = "nox",
    key_title: str | None = None,
    key_position: str = "right",
    breaks: int | float | Sequence[float] | None = 6,
    paddle: bool = False,
    seg: float = 0.9,
    normalise: bool = False,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Pollution rose variation of ``windRose`` (port of ``openair::pollutionRose``)."""
    extra_args = dict(kwargs)
    if key_title is None:
        key_title = pollutant
    key_title = _check_key_header(key_title, extra_args)

    if "ws2" in extra_args and not _is_na_scalar(extra_args["ws2"]):
        pollutant = extra_args.get("ws", "ws")
        if breaks == 6:
            breaks = None

    if breaks is None:
        breaks = 6

    mydata = check_numeric(mydata, vars_=[pollutant])
    check_has_data(mydata, [pollutant])

    if isinstance(breaks, (int, float, np.number)) or (isinstance(breaks, (list, tuple, np.ndarray)) and len(breaks) == 1):
        b_n = int(breaks[0] if isinstance(breaks, (list, tuple, np.ndarray)) else breaks)
        p_min = float(np.nanmin(mydata[pollutant]))
        p_90 = float(np.nanquantile(mydata[pollutant].dropna(), 0.9))
        breaks_use: Any = np.unique(_r_pretty(p_min, p_90, n=b_n))
    else:
        breaks_use = breaks

    res = windRose(
        mydata,
        pollutant=pollutant,
        seg=seg,
        key_position=key_position,
        key_title=key_title,
        key=key,
        breaks=breaks_use,
        normalise=normalise,
        paddle=paddle,
        plot=plot,
        **kwargs,
    )
    res.call = "pollutionRose"
    return res


__all__ = ["windRose", "pollutionRose"]
