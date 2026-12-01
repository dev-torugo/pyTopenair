"""Ports of ``openair/R/TheilSen.R``, ``smoothTrend.R``, and ``trendLevel.R``."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence
import warnings

import matplotlib as mpl
from matplotlib.collections import PatchCollection
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.tsa.seasonal import STL

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import (
    _r_pretty,
    cut_plot_breaks,
    quickText,
    resolve_break_opts,
    resolve_colour_opts,
    resolve_windflow_opts,
)
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    add_openair_colorbar,
    add_openair_legend,
    add_ref_lines,
    create_facet_figure,
    get_theme_col_na,
    get_theme_cols,
    resolve_linetype,
    theme_openair,
)
from pytopenair.core.utilities import (
    check_key_position,
    check_numeric,
    check_prep,
    check_type,
    date_types,
    find_time_interval,
    map_type,
    normalise_type,
)
from pytopenair.stats.calc_percentile import calcPercentile
from pytopenair.stats.regression import samp_boot_block, sen_theil
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.time_average import timeAverage


class _Missing:
    def __init__(self, default: Any) -> None:
        self.default = default

    def __repr__(self) -> str:
        return repr(self.default)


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


def _extract_cut_kwargs(extra_args: dict[str, Any]) -> dict[str, Any]:
    return {k: extra_args[k] for k in _CUT_KWARG_NAMES if k in extra_args}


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
    if shape is None or (isinstance(shape, float) and math.isnan(shape)):
        return "none"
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
        21: "o",
    }
    return mapping.get(int(shape), "o")


def _apply_date_axis(ax: mpl.axes.Axes, date_breaks: Any = 7, date_format: str | None = None) -> None:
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


def _panel_keys_and_labels(
    df: pd.DataFrame,
    type_cols: list[str] | None,
    drop: bool = True,
) -> tuple[list[tuple[Any, ...]], list[str]]:
    if not type_cols:
        return [("default",)], ["default"]

    def _levels_for(col: str) -> list[Any]:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cats = list(s.cat.categories)
            if drop:
                present = set(s.dropna().tolist())
                cats = [c for c in cats if c in present]
            return cats
        return sorted(s.dropna().unique().tolist())

    if len(type_cols) == 1:
        vals = _levels_for(type_cols[0])
        return [(v,) for v in vals], [str(v) for v in vals]

    v0 = _levels_for(type_cols[0])
    v1 = _levels_for(type_cols[1])
    keys = [(a, b) for a in v0 for b in v1]
    labels = [f"{a} | {b}" for a, b in keys]
    return keys, labels


def _filter_panel(df: pd.DataFrame, type_cols: list[str] | None, key_tuple: tuple[Any, ...]) -> pd.DataFrame:
    if not type_cols:
        return df
    mask = np.ones(len(df), dtype=bool)
    for col, val in zip(type_cols, key_tuple):
        mask &= df[col].to_numpy() == val
    return df.loc[mask]


def _fill_ts_gaps(values: np.ndarray, dates: pd.Series, pollutant: str, silent: bool = False) -> np.ndarray:
    """Port of ``openair:::fill_ts_gaps`` — linear regression per calendar month."""
    vals = np.asarray(values, dtype=np.float64).copy()
    is_na = np.isnan(vals)
    n_missing = int(np.sum(is_na))
    if n_missing == 0:
        return vals

    if not silent:
        warnings.warn(
            f"{n_missing} missing monthly value(s) found in {pollutant!r}; "
            "filled using a linear model fitted per calendar month before deseasonalising.",
            UserWarning,
            stacklevel=3,
        )

    overall_mean = float(np.nanmean(vals)) if np.any(~is_na) else math.nan
    months = pd.to_datetime(dates).dt.month.to_numpy()
    t_idx = np.arange(1, len(vals) + 1, dtype=np.float64)

    for m in range(1, 13):
        m_mask = months == m
        if not np.any(m_mask & is_na):
            continue
        obs_mask = m_mask & (~is_na)
        n_obs = int(np.sum(obs_mask))
        miss_mask = m_mask & is_na
        if n_obs >= 2:
            slope, intercept = np.polyfit(t_idx[obs_mask], vals[obs_mask], 1)
            vals[miss_mask] = slope * t_idx[miss_mask] + intercept
        elif n_obs == 1:
            vals[miss_mask] = vals[obs_mask][0]
        else:
            vals[miss_mask] = overall_mean
    return vals


def _deseason_monthly(
    dates: pd.Series,
    values: np.ndarray,
    pollutant: str,
    deseason: bool,
    silent: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Deseasonalise a monthly series via STL (``s.window = 11``, ``robust = True``)."""
    n = len(values)
    was_na = np.isnan(values)
    if not deseason or n <= 24:
        return values.copy(), np.zeros(n, dtype=bool)

    filled = _fill_ts_gaps(values, dates, pollutant, silent=silent) if np.any(was_na) else values.copy()
    stl_res = STL(
        filled,
        period=12,
        seasonal=11,
        seasonal_deg=1,
        robust=True,
        seasonal_jump=2,
        trend_jump=3,
        low_pass_jump=2,
    ).fit()
    deseas = np.asarray(stl_res.trend + stl_res.resid, dtype=np.float64)
    return deseas, was_na


def _date_to_days(dates: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(dates).dt.tz_localize(None).dt.normalize()
    return (dt - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.float64)


def _date_to_epoch_seconds(dates: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(dates)
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    return (dt - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64)


def _pct_per_year(slope: float, intercept: float, d_start: float, d_end: float) -> float:
    if d_end == d_start or any(math.isnan(v) for v in (slope, intercept, d_start, d_end)):
        return math.nan
    c_start = slope * d_start / 365.0 + intercept
    c_end = slope * d_end / 365.0 + intercept
    if c_start == 0.0:
        return math.nan
    return 100.0 * 365.0 * (c_end / c_start - 1.0) / (d_end - d_start)


def _norm_interval_arg(mydata: pd.DataFrame) -> str:
    days = float(find_time_interval(mydata["date"], return_seconds=True)) / 86400.0
    if math.floor(days) == 31:
        return "month"
    if math.floor(days) in (365, 366):
        return "year"
    return str(find_time_interval(mydata["date"], return_seconds=False))


def _restore_type_categories(
    target: pd.DataFrame,
    source: pd.DataFrame,
    type_cols: list[str] | None,
) -> pd.DataFrame:
    if not type_cols:
        return target
    for col in type_cols:
        if col in target.columns and col in source.columns and isinstance(source[col].dtype, pd.CategoricalDtype):
            target[col] = pd.Categorical(
                target[col],
                categories=source[col].cat.categories,
                ordered=source[col].cat.ordered,
            )
    return target


def _legend_outside_loc(key_position: str) -> str:
    return {
        "right": "outside center right",
        "left": "outside center left",
        "top": "outside upper center",
        "bottom": "outside lower center",
    }.get(key_position, "outside center right")


def _set_axis_limits(ax: mpl.axes.Axes, extra_args: dict[str, Any], is_date_x: bool = True) -> None:
    xlim = extra_args.get("xlim")
    ylim = extra_args.get("ylim")
    if xlim is not None and len(xlim) == 2:
        if is_date_x:
            lo, hi = pd.Timestamp(xlim[0]), pd.Timestamp(xlim[1])
            ax.set_xlim(mdates.date2num(lo.to_pydatetime()), mdates.date2num(hi.to_pydatetime()))
        else:
            ax.set_xlim(float(xlim[0]), float(xlim[1]))
    if ylim is not None and len(ylim) == 2:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))


# =============================================================================
# TheilSen
# =============================================================================


def TheilSen(
    mydata: pd.DataFrame,
    pollutant: str = "nox",
    deseason: bool = False,
    type: str | Sequence[str] | None = None,
    avg_time: str = "month",
    statistic: str = "mean",
    percentile: float | None = None,
    data_thresh: float = 0.0,
    alpha: float = 0.05,
    dec_place: int = 2,
    lab_frac: float = 0.99,
    lab_cex: float = 0.8,
    ref_x: Any = None,
    ref_y: Any = None,
    data_col: str = "cornflowerblue",
    trend: dict[str, Any] | None = None,
    text_col: str = "darkgreen",
    slope_text: str | None = None,
    cols: str | Sequence[str] | None = None,
    theme: str | ThemeConfig = "default",
    auto_text: bool = True,
    autocor: bool = False,
    slope_percent: bool = False,
    date_breaks: Any = 7,
    date_format: str | None = None,
    plot: bool = True,
    silent: bool = False,
    **kwargs: Any,
) -> OpenairResult | None:
    """Port of ``openair::TheilSen`` — Theil-Sen trend estimation and plotting."""
    type_cols = normalise_type(type)
    if avg_time not in ("year", "month", "season"):
        raise ValueError(f"`avg_time` must be one of ('year', 'month', 'season'), got {avg_time!r}.")

    check_type(type_cols, max_types=2)
    extra_args = dict(kwargs)
    nboot = int(extra_args.pop("nboot", 599))
    seed = extra_args.pop("seed", True)

    trend_cfg: dict[str, Any] = {
        "lty": [1, 5],
        "lwd": [2, 1],
        "col": ["red", "red"],
    }
    if trend is not None:
        trend_cfg.update(trend)
    if cols is not None and (cols == "greyscale" or list(cols) == ["greyscale"]):
        trend_cfg["col"] = ["black", "black"]
        data_col = "darkgrey"
        text_col = "black"

    interval = _norm_interval_arg(mydata)
    df = check_prep(mydata, ["date", pollutant], type_arg=type_cols, require_data=True)
    df = check_numeric(df, [pollutant])
    cut_kwargs = _extract_cut_kwargs(extra_args)
    if type_cols:
        df = cutData(df, type=type_cols, **cut_kwargs)

    df_avg = timeAverage(
        df,
        type=type_cols,
        avg_time=avg_time,
        statistic=statistic,
        percentile=percentile,
        data_thresh=data_thresh,
        interval=interval,
        progress=not silent,
    )
    df_avg = _restore_type_categories(df_avg, df, type_cols)

    def _process_subset(sub: pd.DataFrame) -> pd.DataFrame:
        vals = sub[pollutant].to_numpy(dtype=np.float64)
        if np.all(np.isnan(vals)):
            return pd.DataFrame(
                {
                    "b": [math.nan],
                    "a": [math.nan],
                    "lower.a": [math.nan],
                    "upper.a": [math.nan],
                    "lower.b": [math.nan],
                    "upper.b": [math.nan],
                    "p": [math.nan],
                    "p.stars": [np.nan],
                }
            )

        valid_idx = np.flatnonzero(~np.isnan(vals))
        sub_trim = sub.iloc[valid_idx[0] : valid_idx[-1] + 1].copy()
        dates_norm = pd.to_datetime(sub_trim["date"]).dt.tz_localize(None).dt.normalize()
        sub_trim["date"] = dates_norm

        if avg_time == "month":
            conc, was_na = _deseason_monthly(
                dates_norm,
                sub_trim[pollutant].to_numpy(dtype=np.float64),
                pollutant=pollutant,
                deseason=deseason,
                silent=silent,
            )
            all_res = pd.DataFrame({"date": dates_norm, "conc": conc, "imputed": was_na})
        else:
            all_res = pd.DataFrame(
                {
                    "date": dates_norm,
                    "conc": sub_trim[pollutant].to_numpy(dtype=np.float64),
                    "imputed": False,
                }
            )

        valid_res = all_res.dropna(subset=["conc"]).reset_index(drop=True)
        if len(valid_res) < 6:
            out = valid_res.copy()
            for col in ("a", "b", "lower.a", "upper.a", "lower.b", "upper.b", "p"):
                out[col] = math.nan
            out["p.stars"] = np.nan
            return out

        x_days = _date_to_days(valid_res["date"])
        y_vals = valid_res["conc"].to_numpy(dtype=np.float64)
        st = sen_theil(
            x_days,
            y_vals,
            nboot=nboot,
            alpha=alpha,
            autocor=autocor,
            seed=seed,
        )
        mk_df = pd.DataFrame(
            {
                "date": valid_res["date"],
                "a": st["a"],
                "b": st["b"],
                "upper.a": st["upper.a"],
                "upper.b": st["upper.b"],
                "lower.a": st["lower.a"],
                "lower.b": st["lower.b"],
                "p": st["p"],
                "p.stars": st["p.stars"],
            }
        )
        return pd.merge(all_res, mk_df, on="date", how="outer", sort=False).sort_values("date").reset_index(drop=True)

    split_data = map_type(df_avg, type_cols=type_cols, fun=_process_subset, row_bind=True)
    if len(split_data) < 2:
        return None
    split_data = _restore_type_categories(split_data, df, type_cols)

    split_data["slope"] = 365.0 * split_data["b"]
    split_data["intercept"] = split_data["a"]
    split_data["intercept.lower"] = split_data["lower.a"]
    split_data["intercept.upper"] = split_data["upper.a"]
    split_data["lower"] = 365.0 * split_data["lower.b"]
    split_data["upper"] = 365.0 * split_data["upper.b"]

    # Summary table (res2) per conditioning group
    group_cols = [*(type_cols or []), "p.stars"]
    valid_stats = split_data.dropna(subset=["slope", "lower", "upper", "p.stars"]).copy()
    if len(valid_stats) > 0:
        num_cols = [c for c in valid_stats.columns if c not in group_cols and pd.api.types.is_numeric_dtype(valid_stats[c])]
        if type_cols:
            res2 = (
                valid_stats.groupby(group_cols, observed=True, sort=False)[num_cols]
                .mean(numeric_only=True)
                .reset_index()
            )
            if "date" in valid_stats.columns:
                date_means = (
                    valid_stats.groupby(group_cols, observed=True, sort=False)["date"]
                    .mean()
                    .reset_index()
                )
                res2 = pd.merge(res2, date_means, on=group_cols, how="left")
        else:
            row: dict[str, Any] = {"p.stars": valid_stats["p.stars"].iloc[0]}
            for c in num_cols:
                row[c] = float(np.nanmean(valid_stats[c].to_numpy(dtype=np.float64)))
            if "date" in valid_stats.columns:
                row["date"] = valid_stats["date"].mean()
            res2 = pd.DataFrame([row])
    else:
        res2 = pd.DataFrame(columns=[*(type_cols or []), "p.stars", "slope", "lower", "upper", "a", "b", "upper.a", "upper.b", "lower.a", "lower.b", "p"])

    # Percentage change per year
    def _calc_pct_df(sub: pd.DataFrame) -> pd.DataFrame:
        if len(sub) == 0 or pd.isna(sub["slope"].iloc[0]):
            return pd.DataFrame({"slope.percent": [math.nan], "lower.percent": [math.nan], "upper.percent": [math.nan]})
        d_start = float(_date_to_days(pd.Series([sub["date"].iloc[0]]))[0])
        d_end = float(_date_to_days(pd.Series([sub["date"].iloc[-1]]))[0])
        row0 = sub.dropna(subset=["slope"]).iloc[0]
        return pd.DataFrame(
            {
                "slope.percent": [_pct_per_year(float(row0["slope"]), float(row0["intercept"]), d_start, d_end)],
                "lower.percent": [_pct_per_year(float(row0["lower"]), float(row0["intercept.lower"]), d_start, d_end)],
                "upper.percent": [_pct_per_year(float(row0["upper"]), float(row0["intercept.upper"]), d_start, d_end)],
            }
        )

    pct_df = map_type(split_data, type_cols=type_cols, fun=_calc_pct_df, row_bind=True)
    if type_cols:
        split_data = pd.merge(split_data, pct_df, on=type_cols, how="left")
        res2 = pd.merge(res2, pct_df, on=type_cols, how="left")
        split_data = _restore_type_categories(split_data, df, type_cols)
        res2 = _restore_type_categories(res2, df, type_cols)
        res2 = res2.sort_values(type_cols, kind="mergesort").reset_index(drop=True)
    else:
        for c in ("slope.percent", "lower.percent", "upper.percent"):
            split_data[c] = float(pct_df[c].iloc[0])
            if len(res2) > 0:
                res2[c] = float(pct_df[c].iloc[0])

    fig = _build_theilsen_plot(
        split_data=split_data,
        res2=res2,
        type_cols=type_cols,
        slope_percent=slope_percent,
        dec_place=dec_place,
        slope_text=slope_text,
        lab_cex=lab_cex,
        lab_frac=lab_frac,
        text_col=text_col,
        data_col=data_col,
        trend=trend_cfg,
        extra_args=extra_args,
        pollutant=pollutant,
        ref_x=ref_x,
        ref_y=ref_y,
        auto_text=auto_text,
        date_breaks=date_breaks,
        date_format=date_format,
        theme=theme,
    )

    if plot:
        fig.canvas.draw()

    return OpenairResult(
        plot=fig,
        data={
            "main.data": split_data.reset_index(drop=True),
            "res2": res2.reset_index(drop=True),
            "subsets": ["main.data", "res2"],
        },
        call="TheilSen",
    )


def _build_theilsen_plot(
    split_data: pd.DataFrame,
    res2: pd.DataFrame,
    type_cols: list[str] | None,
    slope_percent: bool,
    dec_place: int,
    slope_text: str | None,
    lab_cex: float,
    lab_frac: float,
    text_col: str,
    data_col: str,
    trend: dict[str, Any],
    extra_args: dict[str, Any],
    pollutant: str,
    ref_x: Any,
    ref_y: Any,
    auto_text: bool,
    date_breaks: Any,
    date_format: str | None,
    theme: str | ThemeConfig,
) -> mpl.figure.Figure:
    panel_keys, panel_labels = _panel_keys_and_labels(split_data, type_cols, drop=False)
    fig, axes_map, _ = create_facet_figure(
        panels=None if not type_cols else panel_labels,
        nrow=extra_args.get("nrow"),
        ncol=extra_args.get("ncol"),
        wd_layout=(type_cols == ["wd"]),
        wd_res=int(extra_args.get("wd_res", extra_args.get("wd.res", 8))),
        coord="cartesian",
        theme=theme,
        key_position="none",
        sharex=True,
        sharey=True,
        extra_args=extra_args,
        auto_text=auto_text,
    )

    slope_var = "slope.percent" if slope_percent else "slope"
    lower_var = "lower.percent" if slope_percent else "lower"
    upper_var = "upper.percent" if slope_percent else "upper"
    units_str = "%" if slope_percent else "units"
    unit_label = slope_text if slope_text is not None else f"{units_str}/year"

    d_col = _r_color_to_mpl(data_col)
    t_col = _r_color_to_mpl(text_col)
    tr_cols = [_r_color_to_mpl(c) for c in trend.get("col", ["red", "red"])]
    tr_ltys = [resolve_linetype(lt) for lt in trend.get("lty", [1, 5])]
    tr_lwds = [float(w) for w in trend.get("lwd", [2, 1])]
    if len(tr_cols) == 1:
        tr_cols = tr_cols * 2
    if len(tr_ltys) == 1:
        tr_ltys = tr_ltys * 2
    if len(tr_lwds) == 1:
        tr_lwds = tr_lwds * 2

    line_lw = float(extra_args.get("linewidth", 0.75) if not isinstance(extra_args.get("linewidth"), (list, tuple)) else extra_args["linewidth"][0])
    line_ls = resolve_linetype(extra_args.get("linetype", 1) if not isinstance(extra_args.get("linetype"), (list, tuple)) else extra_args["linetype"][0])
    pt_alpha = float(extra_args.get("alpha", 1.0) if not isinstance(extra_args.get("alpha"), (list, tuple)) else extra_args["alpha"][0])
    pt_size = float(extra_args.get("size", 3.0) if not isinstance(extra_args.get("size"), (list, tuple)) else extra_args["size"][0]) * 10.0
    pt_shape = _r_shape_to_mpl(extra_args.get("shape", 1) if not isinstance(extra_args.get("shape"), (list, tuple)) else extra_args["shape"][0])

    x_all_num = mdates.date2num(pd.to_datetime(split_data["date"]).dt.to_pydatetime())
    x_span = (float(np.nanmin(x_all_num)), float(np.nanmax(x_all_num)))

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        sub = _filter_panel(split_data, type_cols, key_tuple)
        sub_res = _filter_panel(res2, type_cols, key_tuple) if len(res2) > 0 else res2

        if not sub.empty:
            x_dt = pd.to_datetime(sub["date"])
            y_v = sub["conc"].to_numpy(dtype=np.float64)
            ax.plot(x_dt, y_v, color=d_col, linewidth=line_lw, linestyle=line_ls, alpha=pt_alpha, zorder=2)
            if pt_shape != "none":
                face = "none" if pt_shape == "o" and extra_args.get("shape", 1) in (1, None) else d_col
                ax.scatter(x_dt, y_v, s=pt_size, marker=pt_shape, facecolors=face, edgecolors=d_col, alpha=pt_alpha, zorder=3)
            if "imputed" in sub.columns and sub["imputed"].any():
                imp = sub[sub["imputed"]]
                ax.scatter(
                    pd.to_datetime(imp["date"]),
                    imp["conc"],
                    s=float(extra_args.get("cex", 3.0)) * 10.0,
                    marker="o",
                    facecolors="grey",
                    edgecolors="#333333",
                    zorder=4,
                )

        if not sub_res.empty:
            r0 = sub_res.iloc[0]
            xs = np.array([x_span[0], x_span[1]], dtype=np.float64)
            if not math.isnan(float(r0["a"])) and not math.isnan(float(r0["b"])):
                ax.plot(mdates.num2date(xs), r0["a"] + r0["b"] * xs, color=tr_cols[0], linewidth=tr_lwds[0] / 2.0 + 0.4, linestyle=tr_ltys[0], zorder=5)
                ax.plot(mdates.num2date(xs), r0["upper.a"] + r0["upper.b"] * xs, color=tr_cols[1], linewidth=tr_lwds[1] / 2.0 + 0.3, linestyle=tr_ltys[1], zorder=5)
                ax.plot(mdates.num2date(xs), r0["lower.a"] + r0["lower.b"] * xs, color=tr_cols[1], linewidth=tr_lwds[1] / 2.0 + 0.3, linestyle=tr_ltys[1], zorder=5)

            sv = float(r0[slope_var])
            lv = float(r0[lower_var])
            uv = float(r0[upper_var])
            stars = "" if pd.isna(r0["p.stars"]) else str(r0["p.stars"])
            txt = f"{sv:.{dec_place}f} [{lv:.{dec_place}f}, {uv:.{dec_place}f}] {unit_label} {stars}".rstrip()
            ax.text(
                0.5,
                lab_frac,
                txt,
                transform=ax.transAxes,
                ha="center",
                va="top",
                color=t_col,
                fontsize=max(7.0, lab_cex * 11.0),
                fontweight="bold",
                zorder=6,
            )

        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x", axis_type="date")
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y", axis_type="numeric")

        _apply_date_axis(ax, date_breaks=date_breaks, date_format=date_format)
        _set_axis_limits(ax, extra_args, is_date_x=True)

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", "year"), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", pollutant), auto_text=auto_text)
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            fig.supylabel(ylab)

    return fig


# =============================================================================
# smoothTrend
# =============================================================================


def _fit_smoothtrend_gam(
    sub: pd.DataFrame,
    k: int | None = None,
    simulate: bool = False,
    n_sim: int = 200,
    autocor: bool = False,
    level: float = 0.95,
    n_pts: int = 100,
) -> pd.DataFrame:
    """Fit penalized cubic B-spline GAM (with GCV smoothing selection) for ``smoothTrend``."""
    valid = sub.dropna(subset=["date", "conc"]).copy()
    tz = pd.to_datetime(sub["date"]).dt.tz

    if len(valid) < 6:
        return pd.DataFrame(
            {
                "date": pd.to_datetime(valid["date"]),
                "pred": np.full(len(valid), math.nan),
                "lower": np.full(len(valid), math.nan),
                "upper": np.full(len(valid), math.nan),
            }
        )

    x_sec = _date_to_epoch_seconds(valid["date"])
    y_vals = valid["conc"].to_numpy(dtype=np.float64)
    x_min, x_max = float(np.min(x_sec)), float(np.max(x_sec))
    span = max(1.0, x_max - x_min)
    x_scaled = (x_sec - x_min) / span
    xseq_scaled = np.linspace(0.0, 1.0, int(n_pts))
    xseq_sec = x_min + xseq_scaled * span

    z_crit = float(stats.norm.ppf(level / 2.0 + 0.5))

    def _fit_gam_once(xs: np.ndarray, ys: np.ndarray, alpha_fixed: float | None = None):
        n_obs = len(xs)
        k_val = 10 if k is None else int(k)
        df_bs = min(k_val, max(4, n_obs - 2))
        if df_bs < 4 or n_obs <= 5:
            raise ValueError("Insufficient points for BSplines GAM")
        bs = BSplines(xs[:, None], df=[df_bs], degree=[3])
        exog = np.ones((n_obs, 1), dtype=np.float64)

        if alpha_fixed is None:
            def _gcv(log_a: float) -> float:
                a_val = float(math.exp(log_a))
                res = GLMGam(ys, exog=exog, smoother=bs, alpha=[a_val]).fit()
                edf = float(np.sum(res.hat_matrix_diag))
                if edf >= n_obs - 0.5:
                    return 1e18
                rss = float(np.sum(res.resid_response ** 2))
                return float(n_obs) * rss / ((n_obs - edf) ** 2)

            opt = minimize_scalar(_gcv, bounds=(-10.0, 15.0), method="bounded")
            alpha_use = float(math.exp(opt.x))
        else:
            alpha_use = float(alpha_fixed)

        fit_res = GLMGam(ys, exog=exog, smoother=bs, alpha=[alpha_use]).fit()
        return fit_res, alpha_use

    try:
        mod, best_alpha = _fit_gam_once(x_scaled, y_vals)
        exog_pred = np.ones((len(xseq_scaled), 1), dtype=np.float64)

        if not simulate:
            pr = mod.get_prediction(exog=exog_pred, exog_smooth=xseq_scaled[:, None])
            pred_mean = np.asarray(pr.predicted_mean, dtype=np.float64)
            se_mean = np.asarray(pr.se_mean, dtype=np.float64)
            lower = pred_mean - z_crit * se_mean
            upper = pred_mean + z_crit * se_mean
        else:
            sam_size = len(y_vals)
            block_length = max(1, round(sam_size ** (1.0 / 3.0))) if autocor else 1
            boot_idx = samp_boot_block(sam_size, int(n_sim), block_length)
            pred_in = np.asarray(mod.predict(exog=np.ones((sam_size, 1)), exog_smooth=x_scaled[:, None]), dtype=np.float64)
            resids = y_vals - pred_in
            boot_pred = np.empty((len(xseq_scaled), int(n_sim)), dtype=np.float64)
            for i in range(int(n_sim)):
                y_b = pred_in + resids[boot_idx[:, i]]
                m_b, _ = _fit_gam_once(x_scaled, y_b, alpha_fixed=best_alpha)
                boot_pred[:, i] = np.asarray(m_b.predict(exog=exog_pred, exog_smooth=xseq_scaled[:, None]), dtype=np.float64)
            pred_mean = np.mean(boot_pred, axis=1)
            lower = np.quantile(boot_pred, 0.025, axis=1)
            upper = np.quantile(boot_pred, 0.975, axis=1)
    except Exception:
        # Fallback to LOWESS smoothing when GAM cannot fit (mirrors smoothTrend.R error handler)
        lo_res = lowess(y_vals, x_scaled, frac=min(0.75, max(0.3, 4.0 / len(x_scaled))), return_sorted=True)
        pred_mean = np.interp(xseq_scaled, lo_res[:, 0], lo_res[:, 1])
        res_se = float(np.std(y_vals - np.interp(x_scaled, lo_res[:, 0], lo_res[:, 1]), ddof=1))
        lower = pred_mean - z_crit * res_se / math.sqrt(max(1, len(y_vals) / 3.0))
        upper = pred_mean + z_crit * res_se / math.sqrt(max(1, len(y_vals) / 3.0))

    fit_dates = pd.to_datetime(xseq_sec, unit="s", utc=True if tz is not None else False)
    if tz is not None:
        fit_dates = fit_dates.tz_convert(tz)

    return pd.DataFrame(
        {
            "date": fit_dates,
            "pred": pred_mean,
            "lower": lower,
            "upper": upper,
        }
    )


def smoothTrend(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    avg_time: str = "month",
    data_thresh: float = 0.0,
    statistic: str = "mean",
    percentile: float | Sequence[float] | None = None,
    k: int | None = None,
    deseason: bool = False,
    simulate: bool = False,
    n: int = 200,
    autocor: bool = False,
    type: str | Sequence[str] | None = None,
    cols: str | Sequence[str] = _Missing("brewer1"),  # type: ignore[assignment]
    theme: str | ThemeConfig = "default",
    ref_x: Any = None,
    ref_y: Any = None,
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "bottom",
    name_pol: Sequence[str] | None = None,
    date_breaks: Any = 7,
    date_format: str | None = None,
    auto_text: bool = True,
    ci: bool = True,
    progress: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::smoothTrend`` — non-parametric GAM smooth trends."""
    del key_rows
    type_cols = normalise_type(type)
    key_position = check_key_position(key_position, key)

    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "qual")

    check_type(type_cols, max_types=2)
    extra_args = dict(kwargs)

    pol_list = [pollutant] if isinstance(pollutant, str) else list(pollutant)
    pct_missing = percentile is None or (
        isinstance(percentile, float) and math.isnan(percentile)
    )
    if not pct_missing:
        pct_list = (
            [float(percentile)]
            if isinstance(percentile, (int, float, np.number))
            else [float(p) for p in percentile]
        )
        if len(pol_list) > 1 and len(pct_list) > 1:
            warnings.warn(
                f"Cannot choose multiple values of both `percentile` and `pollutant`; using percentile={pct_list[0]}.",
                UserWarning,
                stacklevel=2,
            )
            pct_list = [pct_list[0]]
        if statistic != "percentile":
            statistic = "percentile"
    else:
        pct_list = []

    interval = _norm_interval_arg(mydata)
    cut_kwargs = _extract_cut_kwargs(extra_args)

    # Prepare data
    df = check_prep(mydata, ["date", *pol_list], type_arg=type_cols, require_data=True)
    df = check_numeric(df, pol_list)
    if type_cols:
        df = cutData(df, type=type_cols, **cut_kwargs)

    if "variable" in df.columns and "variable" not in pol_list:
        df = df.rename(columns={"variable": "theVar"})
        if type_cols:
            type_cols = ["theVar" if t == "variable" else t for t in type_cols]

    id_vars = list(dict.fromkeys(["date", *(type_cols or [])]))
    df_long = df[id_vars + pol_list].melt(
        id_vars=id_vars,
        value_vars=pol_list,
        var_name="variable",
        value_name="value",
    )
    df_long["variable"] = pd.Categorical(df_long["variable"], categories=pol_list, ordered=True)

    if len(pct_list) > 1:
        prefix = f"{pol_list[0]} percentile "
        df_avg = calcPercentile(
            df_long,
            type=[*(type_cols or []), "variable"],
            pollutant="value",
            avg_time=avg_time,
            percentile=pct_list,
            data_thresh=data_thresh,
            prefix=prefix,
        )
        pct_cols = [
            f"{prefix}{int(p) if float(p).is_integer() else p}" for p in pct_list
        ]
        keep_id = [c for c in ["date", *(type_cols or [])] if c in df_avg.columns]
        df_avg = df_avg[keep_id + pct_cols].melt(
            id_vars=keep_id,
            value_vars=pct_cols,
            var_name="variable",
            value_name="value",
        )
        df_avg["variable"] = pd.Categorical(df_avg["variable"], categories=pct_cols, ordered=True)
    else:
        single_pct = pct_list[0] if len(pct_list) == 1 else None
        df_avg = timeAverage(
            df_long,
            type=[*(type_cols or []), "variable"],
            avg_time=avg_time,
            percentile=single_pct,
            statistic=statistic,
            data_thresh=data_thresh,
            interval=interval,
            progress=progress,
        )
        df_avg["variable"] = pd.Categorical(df_avg["variable"], categories=pol_list, ordered=True)

    df_avg = _restore_type_categories(df_avg, df, type_cols)
    var_levels = list(df_avg["variable"].cat.categories) if isinstance(df_avg["variable"].dtype, pd.CategoricalDtype) else sorted(df_avg["variable"].unique().tolist())
    group_vars = [*(type_cols or []), "variable"]

    def _prep_deseason(sub: pd.DataFrame) -> pd.DataFrame:
        vals = sub["value"].to_numpy(dtype=np.float64)
        if np.all(np.isnan(vals)):
            return pd.DataFrame({"date": pd.Series(dtype=sub["date"].dtype), "conc": pd.Series(dtype="float64"), "imputed": pd.Series(dtype="bool")})
        valid_idx = np.flatnonzero(~np.isnan(vals))
        sub_trim = sub.iloc[valid_idx[0] : valid_idx[-1] + 1].copy()
        deseas, was_na = _deseason_monthly(
            sub_trim["date"],
            sub_trim["value"].to_numpy(dtype=np.float64),
            pollutant=", ".join(pol_list),
            deseason=deseason,
            silent=not progress,
        )
        return pd.DataFrame({"date": sub_trim["date"].reset_index(drop=True), "conc": deseas, "imputed": was_na})

    newdata = map_type(df_avg, type_cols=group_vars, fun=_prep_deseason, row_bind=True)
    newdata = _restore_type_categories(newdata, df, type_cols)
    newdata["variable"] = pd.Categorical(newdata["variable"], categories=var_levels, ordered=True)

    fit_df = map_type(
        newdata,
        type_cols=group_vars,
        fun=lambda sub: _fit_smoothtrend_gam(
            sub,
            k=k,
            simulate=simulate,
            n_sim=n,
            autocor=autocor,
        ),
        row_bind=True,
    )
    fit_df = _restore_type_categories(fit_df, df, type_cols)
    fit_df["variable"] = pd.Categorical(fit_df["variable"], categories=var_levels, ordered=True)

    fig = _build_smoothtrend_plot(
        newdata=newdata,
        fit_df=fit_df,
        var_levels=var_levels,
        type_cols=type_cols,
        pollutant=", ".join(pol_list),
        cols_val=cols_val,
        theme=theme,
        ref_x=ref_x,
        ref_y=ref_y,
        key_columns=key_columns,
        key_position=key_position,
        name_pol=name_pol,
        date_breaks=date_breaks,
        date_format=date_format,
        auto_text=auto_text,
        ci=ci,
        extra_args=extra_args,
    )

    if plot:
        fig.canvas.draw()

    return OpenairResult(
        plot=fig,
        data={
            "data": newdata.reset_index(drop=True),
            "fit": fit_df.reset_index(drop=True),
            "subsets": ["data", "fit"],
        },
        fit=fit_df.reset_index(drop=True),
        call="smoothTrend",
    )


def _recycle_style(val: Any, n: int, default: Any) -> list[Any]:
    v = default if val is None else val
    seq = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
    return [seq[i % len(seq)] for i in range(n)]


def _build_smoothtrend_plot(
    newdata: pd.DataFrame,
    fit_df: pd.DataFrame,
    var_levels: list[str],
    type_cols: list[str] | None,
    pollutant: str,
    cols_val: Any,
    theme: str | ThemeConfig,
    ref_x: Any,
    ref_y: Any,
    key_columns: int | None,
    key_position: str,
    name_pol: Sequence[str] | None,
    date_breaks: Any,
    date_format: str | None,
    auto_text: bool,
    ci: bool,
    extra_args: dict[str, Any],
) -> mpl.figure.Figure:
    panel_keys, panel_labels = _panel_keys_and_labels(newdata, type_cols, drop=True)
    fig, axes_map, _ = create_facet_figure(
        panels=None if not type_cols else panel_labels,
        nrow=extra_args.get("nrow"),
        ncol=extra_args.get("ncol"),
        wd_layout=(type_cols == ["wd"]),
        wd_res=int(extra_args.get("wd_res", extra_args.get("wd.res", 8))),
        coord="cartesian",
        theme=theme,
        key_position=key_position if len(var_levels) > 1 else "none",
        sharex=True,
        sharey=True,
        extra_args=extra_args,
        auto_text=auto_text,
    )

    n_vars = len(var_levels)
    pal = [_r_color_to_mpl(c) for c in resolve_colour_opts(cols_val, n=n_vars)]
    ltypes = [resolve_linetype(lt) for lt in _recycle_style(extra_args.get("linetype"), n_vars, 1)]
    lwidths = [float(w) for w in _recycle_style(extra_args.get("linewidth"), n_vars, 1.0)]
    shapes = [_r_shape_to_mpl(s) for s in _recycle_style(extra_args.get("shape"), n_vars, 1)]
    sizes = [float(s) * 5.0 for s in _recycle_style(extra_args.get("size"), n_vars, 5.0)]
    ribbon_alpha = float(extra_args.get("alpha", 1.0 / 3.0))

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        sub_data = _filter_panel(newdata, type_cols, key_tuple)
        sub_fit = _filter_panel(fit_df, type_cols, key_tuple)

        for idx, var_name in enumerate(var_levels):
            col = pal[idx]
            ls = ltypes[idx]
            lw = lwidths[idx]
            mk = shapes[idx]
            ms = sizes[idx]

            d_v = sub_data[sub_data["variable"] == var_name]
            f_v = sub_fit[sub_fit["variable"] == var_name]

            if not d_v.empty:
                x_d = pd.to_datetime(d_v["date"])
                y_d = d_v["conc"].to_numpy(dtype=np.float64)
                ax.plot(x_d, y_d, color=col, linestyle=ls, linewidth=lw * 0.5, zorder=2)
                if mk != "none":
                    raw_shape = _recycle_style(extra_args.get("shape"), n_vars, 1)[idx]
                    face = "none" if raw_shape in (1, None) else col
                    ax.scatter(x_d, y_d, s=ms, marker=mk, facecolors=face, edgecolors=col, zorder=3)
                if "imputed" in d_v.columns and d_v["imputed"].any():
                    imp = d_v[d_v["imputed"]]
                    ax.scatter(
                        pd.to_datetime(imp["date"]),
                        imp["conc"],
                        s=float(extra_args.get("cex", 1.0)) * 30.0,
                        marker="o",
                        facecolors="grey",
                        edgecolors="#333333",
                        zorder=4,
                    )

            if not f_v.empty:
                x_f = pd.to_datetime(f_v["date"])
                if ci:
                    ax.fill_between(x_f, f_v["lower"], f_v["upper"], color=col, alpha=ribbon_alpha, linewidth=0.0, zorder=1)
                ax.plot(x_f, f_v["pred"], color=col, linestyle=ls, linewidth=lw * 1.3, zorder=5)

        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x", axis_type="datetime")
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y", axis_type="numeric")

        _apply_date_axis(ax, date_breaks=date_breaks, date_format=date_format)
        _set_axis_limits(ax, extra_args, is_date_x=True)

    ax_list = list(axes_map.values())
    if ax_list:
        xlab = quickText(extra_args.get("xlab", "date"), auto_text=auto_text)
        ylab = quickText(extra_args.get("ylab", pollutant), auto_text=auto_text)
        if len(ax_list) == 1:
            ax_list[0].set_xlabel(xlab)
            ax_list[0].set_ylabel(ylab)
        else:
            fig.supxlabel(xlab)
            fig.supylabel(ylab)

    if n_vars > 1 and key_position != "none":
        disp_labels = list(name_pol) if name_pol is not None else [str(v) for v in var_levels]
        handles = [
            Line2D(
                [0],
                [0],
                color=pal[i],
                linestyle=ltypes[i],
                linewidth=lwidths[i] * 1.3,
                marker=None if shapes[i] == "none" else shapes[i],
                markersize=5,
            )
            for i in range(n_vars)
        ]
        add_openair_legend(
            fig,
            handles,
            disp_labels,
            key_position=key_position,
            title=None,
            ncol=key_columns,
            theme=theme,
            auto_text=auto_text,
            loc=_legend_outside_loc(key_position),
        )

    return fig


# =============================================================================
# trendLevel
# =============================================================================


def _check_num_vector(vec: Any, default: tuple[float, ...], name: str, length: int) -> list[float]:
    if isinstance(vec, (int, float, np.number)):
        arr = [float(vec)]
    elif isinstance(vec, (list, tuple, np.ndarray)) and all(isinstance(v, (int, float, np.number)) or v is None or (isinstance(v, float) and math.isnan(v)) for v in vec):
        arr = [math.nan if v is None else float(v) for v in vec]
    else:
        warnings.warn(f"openair::trendLevel ignored unrecognised `{name}` option.", UserWarning, stacklevel=3)
        return [float(d) for d in default]

    out = [arr[i % len(arr)] for i in range(length)]
    return [float(default[i]) if math.isnan(v) else float(v) for i, v in enumerate(out)]


def _ordinal_suffix(p: float) -> str:
    p_str = str(int(p)) if float(p).is_integer() else str(p)
    last = p_str[-1]
    suf = {"1": "st", "2": "nd", "3": "rd"}.get(last, "th")
    return f"{p_str}{suf} Perc."


def _draw_windflow_cells(
    ax: mpl.axes.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    ws: np.ndarray,
    wd: np.ndarray,
    windflow: dict[str, Any],
    max_ws_global: float,
) -> None:
    lims = windflow.get("limits") or [None, None]
    ws_min = float(lims[0]) if lims[0] is not None else 0.0
    ws_max = float(lims[1]) if lims[1] is not None else max(1.0, max_ws_global)
    if ws_max <= ws_min:
        ws_max = ws_min + 1.0

    rng = windflow.get("range") or [0.01, 0.5]
    lo_r, hi_r = float(rng[0]), float(rng[1])
    norm = np.clip((ws - ws_min) / (ws_max - ws_min), 0.0, 1.0)
    lengths = lo_r + norm * (hi_r - lo_r)

    angles_rad = np.deg2rad(-wd - 90.0)
    dx = lengths * np.cos(angles_rad)
    dy = lengths * np.sin(angles_rad)

    col = _r_color_to_mpl(windflow.get("colour", "black"))
    ls = resolve_linetype(windflow.get("linetype", 1))
    lw = float(windflow.get("linewidth", 0.75))
    alpha = float(windflow.get("alpha", 1.0))

    for x0, y0, ux, uy in zip(xs, ys, dx, dy):
        if any(math.isnan(v) for v in (x0, y0, ux, uy)):
            continue
        ax.add_patch(
            FancyArrowPatch(
                (x0 - 0.5 * ux, y0 - 0.5 * uy),
                (x0 + 0.5 * ux, y0 + 0.5 * uy),
                arrowstyle="-|>,head_length=3.5,head_width=2.2",
                color=col,
                linewidth=lw,
                linestyle=ls,
                alpha=alpha,
                zorder=5,
            )
        )


def trendLevel(
    mydata: pd.DataFrame,
    pollutant: str = "nox",
    x: str = "month",
    y: str = "hour",
    type: str | Sequence[str] | None = None,
    rotate_axis: float | Sequence[float] = (90, 0),
    n_levels: int | Sequence[int] = (10, 10, 4),
    windflow: bool | dict[str, Any] | None = None,
    limits: Sequence[float] | None = None,
    breaks: Sequence[float] | None = None,
    trans: bool | str = False,
    min_bin: int = 1,
    cols: str | Sequence[str] = _Missing("default"),  # type: ignore[assignment]
    theme: str | ThemeConfig = "default",
    auto_text: bool = True,
    key_title: str | None = _Missing("use.stat.name"),  # type: ignore[assignment]
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    statistic: str | Callable[..., Any] = "mean",
    percentile: float = 95.0,
    stat_args: dict[str, Any] | None = None,
    stat_safe_mode: bool = True,
    drop_unused_types: bool = True,
    col_na: str = _Missing("white"),  # type: ignore[assignment]
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::trendLevel`` — heatmap of binned statistics."""
    del key_rows
    type_cols = normalise_type(type)
    key_position = check_key_position(key_position, key)

    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "seq")

    missing_col_na = isinstance(col_na, _Missing)
    col_na_val = get_theme_col_na(col_na.default if missing_col_na else col_na, theme)
    col_na_mpl = _r_color_to_mpl(col_na_val)

    extra_args = dict(kwargs)
    break_opts = resolve_break_opts(breaks, extra_args)

    if not isinstance(x, str):
        x_seq = list(x)
        x = str(x_seq[0])
        warnings.warn(f"`openair::trendLevel` does not allow multiple `x` values; using {x!r}.", UserWarning, stacklevel=2)
    if not isinstance(y, str):
        y_seq = list(y)
        y = str(y_seq[0])
        warnings.warn(f"`openair::trendLevel` does not allow multiple `y` values; using {y!r}.", UserWarning, stacklevel=2)

    check_type(type_cols, max_types=2)

    all_terms = [pollutant, x, y, *(type_cols or [])]
    if len(all_terms) != len(set(all_terms)):
        raise ValueError(
            f"Duplicate term(s) in `pollutant` ({pollutant!r}), `x` ({x!r}), `y` ({y!r}), and `type` ({type_cols!r})."
        )

    wf_opts = resolve_windflow_opts(windflow, range=(0.01, 0.5))
    if wf_opts["windflow"] and (x in ("ws", "wd") or y in ("ws", "wd") or any(t in ("ws", "wd") for t in (type_cols or []))):
        raise ValueError("Cannot use `windflow` and have `x`, `y` and/or `type` be 'ws' or 'wd'.")

    rot_vals = _check_num_vector(rotate_axis, (90.0, 0.0), "rotate_axis", 2)
    nlev_vals = [int(v) for v in _check_num_vector(n_levels, (10.0, 10.0, 4.0), "n_levels", 3)]

    valid_stats = ("mean", "max", "min", "median", "frequency", "sum", "sd", "percentile")
    if isinstance(statistic, str):
        if statistic not in valid_stats:
            raise ValueError(f"Invalid `statistic` {statistic!r}; valid options: {valid_stats}.")
        stat_name = statistic
        if statistic == "mean":
            stat_fn = lambda arr: math.nan if np.all(np.isnan(arr)) else float(np.nanmean(arr))
        elif statistic == "median":
            stat_fn = lambda arr: math.nan if np.all(np.isnan(arr)) else float(np.nanmedian(arr))
        elif statistic == "sd":
            def stat_fn(arr: np.ndarray) -> float:
                v = arr[~np.isnan(arr)]
                return math.nan if len(v) < 2 else float(np.std(v, ddof=1))
        elif statistic == "max":
            stat_fn = lambda arr: math.nan if np.all(np.isnan(arr)) else float(np.nanmax(arr))
        elif statistic == "min":
            stat_fn = lambda arr: math.nan if np.all(np.isnan(arr)) else float(np.nanmin(arr))
        elif statistic == "sum":
            stat_fn = lambda arr: math.nan if np.all(np.isnan(arr)) else float(np.nansum(arr))
        elif statistic == "frequency":
            stat_fn = lambda arr: math.nan if np.all(np.isnan(arr)) else float(np.sum(~np.isnan(arr)))
        else:  # percentile
            if percentile < 0 or percentile > 100:
                raise ValueError("`percentile` must be between 0 and 100.")
            stat_fn = lambda arr: math.nan if np.all(np.isnan(arr)) else float(np.nanpercentile(arr, float(percentile)))
            stat_name = _ordinal_suffix(float(percentile))
    elif callable(statistic):
        raw_name = getattr(statistic, "__name__", "level")
        stat_name = "level" if raw_name == "<lambda>" else raw_name
        extra_stat_args = dict(stat_args or {})

        def stat_fn(arr: np.ndarray) -> float:
            if stat_safe_mode and (len(arr) == 0 or np.all(np.isnan(arr))):
                return math.nan
            res = statistic(arr, **extra_stat_args)
            if isinstance(res, (list, tuple, np.ndarray, pd.Series)):
                return float(res[0]) if len(res) > 0 else math.nan
            return float(res)
    else:
        raise TypeError(f"`statistic` must be a valid string or callable, not {type(statistic).__name__}.")

    req_vars = [pollutant]
    if x in date_types or y in date_types or any(t in date_types for t in (type_cols or [])):
        req_vars.append("date")
    if wf_opts["windflow"]:
        req_vars.extend(["ws", "wd"])
    req_vars = list(dict.fromkeys(req_vars))

    df = check_prep(mydata, req_vars, type_arg=[x, y, *(type_cols or [])], require_data=True)
    df = check_numeric(df, [v for v in req_vars if v != "date"])

    if wf_opts["windflow"]:
        rad = np.deg2rad(df["wd"].to_numpy(dtype=np.float64))
        ws_arr = df["ws"].to_numpy(dtype=np.float64)
        df["wind_u"] = -ws_arr * np.sin(rad)
        df["wind_v"] = -ws_arr * np.cos(rad)
        df = df.drop(columns=["ws", "wd"])

    cut_kwargs = _extract_cut_kwargs(extra_args)
    cut_kwargs.pop("n_levels", None)
    cut_kwargs.pop("drop", None)

    df = cutData(df, type=x, n_levels=nlev_vals[0], is_axis=True, **cut_kwargs)
    df = cutData(df, type=y, n_levels=nlev_vals[1], is_axis=True, **cut_kwargs)
    if type_cols:
        df = cutData(df, type=type_cols, n_levels=nlev_vals[2], drop="outside", **cut_kwargs)

    group_cols = [x, y, *(type_cols or [])]
    records: list[dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols, observed=True, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        arr = grp[pollutant].to_numpy(dtype=np.float64)
        n_valid = int(np.sum(~np.isnan(arr)))
        val = stat_fn(arr)
        rec = {col: k for col, k in zip(group_cols, keys)}
        rec[pollutant] = val
        rec["n"] = n_valid
        if wf_opts["windflow"]:
            u_m = float(np.nanmean(grp["wind_u"].to_numpy(dtype=np.float64)))
            v_m = float(np.nanmean(grp["wind_v"].to_numpy(dtype=np.float64)))
            rec["ws"] = math.hypot(u_m, v_m) if not (math.isnan(u_m) or math.isnan(v_m)) else math.nan
            rec["wd"] = (math.degrees(math.atan2(-u_m, -v_m)) % 360.0) if not (math.isnan(u_m) or math.isnan(v_m)) else math.nan
        records.append(rec)

    newdata = pd.DataFrame(records)
    for col in group_cols:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            newdata[col] = pd.Categorical(
                newdata[col],
                categories=df[col].cat.categories,
                ordered=df[col].cat.ordered,
            )
    newdata = newdata.sort_values([*(type_cols or []), x, y], kind="mergesort").reset_index(drop=True)

    if min_bin > 1:
        mask_low = newdata["n"] < int(min_bin)
        newdata.loc[mask_low, pollutant] = math.nan
        if wf_opts["windflow"]:
            newdata.loc[mask_low, ["ws", "wd"]] = math.nan

    kt_val = f"{stat_name} {pollutant}" if isinstance(key_title, _Missing) else (
        key_title.replace("use.stat.name", stat_name) if isinstance(key_title, str) else key_title
    )
    kt_val = _check_key_header(kt_val, extra_args)

    categorical = break_opts.get("breaks") is not None
    if categorical:
        newdata[pollutant] = cut_plot_breaks(newdata[pollutant], break_opts)

    fig = _build_trendlevel_plot(
        newdata=newdata,
        pollutant=pollutant,
        x=x,
        y=y,
        type_cols=type_cols,
        rotate_axis=rot_vals,
        categorical=categorical,
        cols_val=cols_val,
        col_na_mpl=col_na_mpl,
        limits=limits,
        trans=trans,
        wf_opts=wf_opts,
        theme=theme,
        auto_text=auto_text,
        key_title=kt_val,
        key_columns=key_columns,
        key_position=key_position,
        drop_unused_types=drop_unused_types,
        extra_args=extra_args,
    )

    if plot:
        fig.canvas.draw()

    return OpenairResult(plot=fig, data=newdata, call="trendLevel")


def _axis_levels(s: pd.Series) -> list[Any]:
    if isinstance(s.dtype, pd.CategoricalDtype):
        return list(s.cat.categories)
    vals = s.dropna().unique().tolist()
    try:
        return sorted(vals, key=lambda v: float(v))
    except (TypeError, ValueError):
        return sorted(vals, key=lambda v: str(v))


def _build_trendlevel_plot(
    newdata: pd.DataFrame,
    pollutant: str,
    x: str,
    y: str,
    type_cols: list[str] | None,
    rotate_axis: list[float],
    categorical: bool,
    cols_val: Any,
    col_na_mpl: Any,
    limits: Sequence[float] | None,
    trans: bool | str,
    wf_opts: dict[str, Any],
    theme: str | ThemeConfig,
    auto_text: bool,
    key_title: Any,
    key_columns: int | None,
    key_position: str,
    drop_unused_types: bool,
    extra_args: dict[str, Any],
) -> mpl.figure.Figure:
    panel_keys, panel_labels = _panel_keys_and_labels(newdata, type_cols, drop=drop_unused_types)
    fig, axes_map, _ = create_facet_figure(
        panels=None if not type_cols else panel_labels,
        nrow=extra_args.get("nrow"),
        ncol=extra_args.get("ncol"),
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

    x_levels = _axis_levels(newdata[x])
    y_levels = _axis_levels(newdata[y])
    x_map = {lv: i for i, lv in enumerate(x_levels)}
    y_map = {lv: i for i, lv in enumerate(y_levels)}
    nx, ny = len(x_levels), len(y_levels)

    border_col = _r_color_to_mpl(extra_args.get("border", "none"))
    if border_col == "transparent":
        border_col = "none"

    if categorical:
        cat_levels = list(newdata[pollutant].cat.categories)
        pal = [_r_color_to_mpl(c) for c in resolve_colour_opts(cols_val, n=max(1, len(cat_levels)))]
        cat_cmap = {lv: pal[i] for i, lv in enumerate(cat_levels)}
        norm = None
        cmap = None
    else:
        vals_num = newdata[pollutant].to_numpy(dtype=np.float64)
        finite = vals_num[np.isfinite(vals_num)]
        vmin = float(limits[0]) if limits is not None and len(limits) >= 1 and limits[0] is not None else (float(np.min(finite)) if len(finite) else 0.0)
        vmax = float(limits[1]) if limits is not None and len(limits) >= 2 and limits[1] is not None else (float(np.max(finite)) if len(finite) else 1.0)
        if vmax <= vmin:
            vmax = vmin + 1.0
        pal = [_r_color_to_mpl(c) for c in resolve_colour_opts(cols_val, n=100)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list("openair_tl", pal).with_extremes(bad=col_na_mpl)
        if trans == "log10":
            norm = mpl.colors.LogNorm(vmin=max(1e-9, vmin), vmax=vmax, clip=True)
        elif trans == "sqrt":
            norm = mpl.colors.PowerNorm(gamma=0.5, vmin=max(0.0, vmin), vmax=vmax, clip=True)
        else:
            norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax, clip=True)

    max_ws_global = float(np.nanmax(newdata["ws"].to_numpy(dtype=np.float64))) if wf_opts["windflow"] and "ws" in newdata.columns and not newdata["ws"].isna().all() else 1.0

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        ax.grid(False)
        ax.set_facecolor(col_na_mpl)
        sub = _filter_panel(newdata, type_cols, key_tuple)

        patches: list[Rectangle] = []
        face_colors: list[Any] = []
        for _, row in sub.iterrows():
            ix = x_map.get(row[x])
            iy = y_map.get(row[y])
            if ix is None or iy is None:
                continue
            val = row[pollutant]
            if pd.isna(val):
                fc = col_na_mpl
            elif categorical:
                fc = cat_cmap.get(val, col_na_mpl)
            else:
                v_clamped = float(np.clip(float(val), norm.vmin, norm.vmax))
                fc = cmap(norm(v_clamped))
            patches.append(Rectangle((ix - 0.5, iy - 0.5), 1.0, 1.0))
            face_colors.append(fc)

        if patches:
            pc = PatchCollection(
                patches,
                facecolors=face_colors,
                edgecolors=border_col,
                linewidths=0.5 if border_col != "none" else 0.0,
                zorder=2,
            )
            ax.add_collection(pc)

        if wf_opts["windflow"] and "ws" in sub.columns and "wd" in sub.columns:
            xs = np.array([x_map.get(v, math.nan) for v in sub[x]], dtype=np.float64)
            ys = np.array([y_map.get(v, math.nan) for v in sub[y]], dtype=np.float64)
            _draw_windflow_cells(
                ax,
                xs,
                ys,
                sub["ws"].to_numpy(dtype=np.float64),
                sub["wd"].to_numpy(dtype=np.float64),
                wf_opts,
                max_ws_global=max_ws_global,
            )

        ax.set_xlim(-0.5, max(0.5, nx - 0.5))
        ax.set_ylim(-0.5, max(0.5, ny - 0.5))
        x_step = max(1, nx // 12) if nx > 15 else 1
        y_step = max(1, ny // 12) if ny > 15 else 1
        ax.set_xticks(list(range(0, nx, x_step)))
        ax.set_xticklabels([str(x_levels[i]) for i in range(0, nx, x_step)], rotation=rotate_axis[0], ha="center" if rotate_axis[0] in (0, 90) else "right")
        ax.set_yticks(list(range(0, ny, y_step)))
        ax.set_yticklabels([str(y_levels[i]) for i in range(0, ny, y_step)], rotation=rotate_axis[1])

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

    if categorical:
        handles = [Patch(facecolor=cat_cmap[lv], edgecolor="none") for lv in cat_levels]
        add_openair_legend(
            fig,
            handles,
            [str(lv) for lv in cat_levels],
            key_position=key_position,
            title=key_title,
            reverse=True,
            ncol=key_columns,
            theme=theme,
            auto_text=auto_text,
            loc=_legend_outside_loc(key_position),
        )
    else:
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        add_openair_colorbar(
            fig,
            sm,
            axes=ax_list,
            key_position=key_position,
            title=key_title,
            theme=theme,
            auto_text=auto_text,
        )

    return fig
