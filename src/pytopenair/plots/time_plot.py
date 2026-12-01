"""1:1 Python port of ``openair/R/timePlot.R`` and ``openair/R/timeProp.R``."""

from __future__ import annotations

from datetime import datetime
import math
import re
from typing import Any, Sequence
import warnings

import matplotlib as mpl
from matplotlib.axes import Axes
import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np
import pandas as pd
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.nonparametric.smoothers_lowess import lowess

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import quickText, resolve_colour_opts, resolve_windflow_opts
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    add_openair_legend,
    add_ref_lines,
    apply_openair_style,
    create_facet_figure,
    get_theme_cols,
    labs_openair,
    resolve_linetype,
)
from pytopenair.core.utilities import (
    check_duplicate_rows,
    check_key_position,
    check_numeric,
    check_prep,
    check_type,
    date_types,
    normalise_type,
)
from pytopenair.stats.calc_percentile import _format_percentile_name, calcPercentile
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.date_pad import datePad
from pytopenair.utils.time_average import timeAverage

__all__ = ["timePlot", "timeProp"]


_LEGEND_LOC_MAP: dict[str, str] = {
    "right": "outside center right",
    "left": "outside center left",
    "top": "outside upper center",
    "bottom": "outside lower center",
}


class _Missing:
    def __init__(self, default: Any) -> None:
        self.default = default

    def __repr__(self) -> str:
        return repr(self.default)


def _is_missing(val: Any) -> bool:
    return isinstance(val, _Missing)


def _unwrap(val: Any) -> Any:
    return val.default if isinstance(val, _Missing) else val


def _as_str_list(val: str | Sequence[str]) -> list[str]:
    return [val] if isinstance(val, str) else list(val)


def _normalise_extra_keys(extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(extra)
    dot_map = {
        "key.header": "key_header",
        "key.footer": "key_footer",
        "wd.res": "wd_res",
        "n.levels": "n_levels",
        "local.tz": "local_tz",
        "start.day": "start_day",
        "start.season": "start_season",
        "vector.ws": "vector_ws",
        "start.date": "start_date",
        "end.date": "end_date",
        "strip.position": "strip_position",
        "date.breaks": "date_breaks",
        "date.format": "date_format",
    }
    for k_dot, k_under in dot_map.items():
        if k_dot in out and k_under not in out:
            out[k_under] = out.pop(k_dot)
    return out


def _check_key_header(key_title: Any, extra: dict[str, Any]) -> Any:
    kh = extra.pop("key_header", None)
    kf = extra.pop("key_footer", None)
    if kh is not None or kf is not None:
        warnings.warn(
            "`key.header` and `key.footer` are deprecated. Use `key_title` instead.",
            UserWarning,
            stacklevel=3,
        )
        parts = [str(p) for p in (kh, kf) if p is not None]
        return "\n".join(parts)
    return key_title


def _extract_cut_kwargs(extra: dict[str, Any]) -> dict[str, Any]:
    keys = (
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
    return {k: extra[k] for k in keys if k in extra}


def _extract_timeavg_kwargs(extra: dict[str, Any]) -> dict[str, Any]:
    keys = ("start_date", "end_date", "interval", "vector_ws", "fill")
    return {k: extra[k] for k in keys if k in extra}


def _r_shape_to_mpl(shape: Any) -> str:
    if isinstance(shape, str):
        return shape
    mapping = {
        0: "s",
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


def _recycle(val: Any, n: int, default: Any) -> list[Any]:
    v = default if val is None else val
    seq = [v] if isinstance(v, (str, bytes)) or not isinstance(v, Sequence) else list(v)
    if not seq:
        seq = [default]
    return [seq[i % len(seq)] for i in range(n)]


def _apply_date_axis(ax: Axes, date_breaks: Any = 7, date_format: str | None = None) -> None:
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


def _draw_windflow_arrows(
    ax: Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    windflow: dict[str, Any],
    is_date_x: bool = True,
) -> None:
    if "ws" not in df.columns or "wd" not in df.columns:
        return
    sub = df.dropna(subset=[x_col, y_col, "ws", "wd"]).copy()
    lims = windflow.get("limits") or [None, None]
    if lims[0] is not None:
        sub = sub[sub["ws"] >= float(lims[0])]
    if lims[1] is not None:
        sub = sub[sub["ws"] <= float(lims[1])]
    sub = sub[sub["ws"] > 0]
    if sub.empty:
        return

    xv = mdates.date2num(pd.to_datetime(sub[x_col])) if is_date_x else sub[x_col].to_numpy(dtype=np.float64)
    yv = sub[y_col].to_numpy(dtype=np.float64)
    ws = sub["ws"].to_numpy(dtype=np.float64)
    wd = sub["wd"].to_numpy(dtype=np.float64)

    max_ws = float(np.nanmax(ws)) or 1.0
    xr = ax.get_xlim()
    yr = ax.get_ylim()
    dx_scale = (xr[1] - xr[0]) * 0.045
    dy_scale = (yr[1] - yr[0]) * 0.045
    rng = windflow.get("range") or [0.1, 1.0]
    r_lo, r_hi = float(rng[0]), float(rng[1])
    lens = r_lo + (ws / max_ws) * (r_hi - r_lo)
    ang = np.deg2rad(-wd - 90.0)

    col = _r_color_to_mpl(windflow.get("colour", "black"))
    lw = float(windflow.get("linewidth", 0.5))
    alpha = float(windflow.get("alpha", 1.0))

    for x0, y0, lval, a in zip(xv, yv, lens, ang):
        dx = lval * dx_scale * math.cos(a)
        dy = lval * dy_scale * math.sin(a)
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x0 + dx, y0 + dy),
                arrowstyle="-|>,head_length=3,head_width=2",
                color=col,
                linewidth=lw,
                alpha=alpha,
                zorder=5,
            )
        )


def _draw_gam_smooth(
    ax: Axes,
    dates: pd.Series,
    values: pd.Series,
    color: str,
    ci: bool = True,
    smooth_k: int | None = None,
) -> None:
    sub = pd.DataFrame({"d": dates, "y": values}).dropna()
    if len(sub) < 4:
        return
    sub = sub.sort_values("d", kind="mergesort")
    x_num = mdates.date2num(pd.to_datetime(sub["d"]))
    y_val = sub["y"].to_numpy(dtype=np.float64)
    if np.ptp(x_num) <= 0:
        return

    k = int(smooth_k) if smooth_k is not None else min(10, max(4, len(sub) // 4))
    k = max(4, min(k, len(sub) - 1))

    x_grid = np.linspace(float(x_num.min()), float(x_num.max()), min(200, max(50, len(sub))))
    try:
        x_scaled = (x_num - x_num.min()) / np.ptp(x_num)
        xg_scaled = (x_grid - x_num.min()) / np.ptp(x_num)
        bs = BSplines(x_scaled[:, None], df=[k], degree=[3])
        exog = np.ones((len(x_scaled), 1))
        res = GLMGam(y_val, exog=exog, smoother=bs, alpha=np.array([1.0])).fit()
        exog_p = np.ones((len(xg_scaled), 1))
        pred = res.get_prediction(exog=exog_p, exog_smooth=xg_scaled[:, None]).summary_frame()
        mean_y = pred["mean"].to_numpy(dtype=np.float64)
        lo_y = pred["mean_ci_lower"].to_numpy(dtype=np.float64)
        hi_y = pred["mean_ci_upper"].to_numpy(dtype=np.float64)
    except Exception:
        smoothed = lowess(y_val, x_num, frac=0.6, return_sorted=True)
        x_grid = smoothed[:, 0]
        mean_y = smoothed[:, 1]
        resid_sd = float(np.std(y_val - np.interp(x_num, x_grid, mean_y), ddof=1)) if len(y_val) > 2 else 0.0
        band = 1.96 * resid_sd / math.sqrt(max(1.0, len(y_val) / 10.0))
        lo_y = mean_y - band
        hi_y = mean_y + band

    x_dates = mdates.num2date(x_grid)
    if ci:
        ax.fill_between(x_dates, lo_y, hi_y, color=color, alpha=0.2, zorder=3)
    ax.plot(x_dates, mean_y, color=color, linewidth=1.6, zorder=4)


def _prepare_timeplot_data(
    mydata: pd.DataFrame,
    pollutants: list[str],
    type_list: list[str] | None,
    avg_time: str,
    date_pad: bool,
    windflow: dict[str, Any],
    group: bool | str,
    cut_kwargs: dict[str, Any],
) -> tuple[pd.DataFrame, list[str] | None]:
    group_is_col = isinstance(group, str)
    vars_needed = list(dict.fromkeys(["date", *pollutants]))
    if windflow["windflow"]:
        for mv in ("wd", "ws"):
            if mv not in vars_needed:
                vars_needed.append(mv)
    if group_is_col and group not in date_types and group not in vars_needed:
        vars_needed.append(group)

    df = check_prep(mydata, vars_needed, type_list, require_data=True)
    num_vars = [v for v in vars_needed if v != "date" and v != group]
    df = check_numeric(df, vars_=num_vars)

    if date_pad:
        df = datePad(df, type=type_list, **cut_kwargs)

    names = list(type_list) if type_list else None
    if windflow["windflow"] and names is not None:
        names = ["ws_type" if n == "ws" else ("wd_type" if n == "wd" else n) for n in names]

    df = cutData(df, type=type_list, names=names, **cut_kwargs)

    if group_is_col:
        if group not in df.columns:
            df = cutData(df, type=group, **cut_kwargs)
        elif not isinstance(df[group].dtype, pd.CategoricalDtype):
            vals = df[group].astype(str)
            levels = list(dict.fromkeys(vals[df[group].notna()].tolist()))
            df[group] = pd.Categorical(vals.where(df[group].notna(), np.nan), categories=levels, ordered=False)

    if avg_time == "default":
        check_t = list(names or []) + ([group] if group_is_col else [])
        check_duplicate_rows(df, check_t or None, abort=True)

    return df, names


def _time_average_timeplot_data(
    mydata: pd.DataFrame,
    pollutants: list[str],
    type_cols: list[str] | None,
    statistic: str,
    avg_time: str,
    data_thresh: float,
    pct_list: list[float] | None,
    windflow: dict[str, Any],
    group: bool | str,
    ta_kwargs: dict[str, Any],
    cut_kwargs: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    group_is_col = isinstance(group, str)
    avg_type = list(type_cols or []) + ([group] if group_is_col else [])
    avg_type_arg = avg_type or None

    df = mydata
    pol_out = list(pollutants)
    if avg_time != "default":
        if pct_list is not None and len(pct_list) > 1:
            prefix = f"{pol_out[0]} percentile "
            df = calcPercentile(
                df,
                pollutant=pol_out[0],
                avg_time=avg_time,
                percentile=pct_list,
                type=avg_type_arg,
                data_thresh=data_thresh,
                prefix=prefix,
                **ta_kwargs,
                **cut_kwargs,
            )
            pol_out = [_format_percentile_name(prefix, p) for p in pct_list]
        else:
            pct_val = pct_list[0] if pct_list else None
            df = timeAverage(
                df,
                avg_time=avg_time,
                data_thresh=data_thresh,
                statistic=statistic,
                type=avg_type_arg,
                percentile=pct_val,
                progress=False,
                **ta_kwargs,
                **cut_kwargs,
            )

    flag_wind_pollutant = bool(
        windflow["windflow"]
        and ("ws" in (list(type_cols or []) + pol_out) or "wd" in (list(type_cols or []) + pol_out))
    )

    met_keys: list[str] = []
    met_data: pd.DataFrame | None = None
    if flag_wind_pollutant:
        met_vars = [v for v in ("ws", "wd") if v in pol_out]
        met_keys = [c for c in ["date", *avg_type] if c in df.columns]
        if met_vars and met_keys:
            met_data = df[met_keys + met_vars].copy()

    df = df.copy()
    df["_orig_row_"] = np.arange(len(df), dtype=np.int64)
    id_vars = [c for c in df.columns if c not in pol_out]
    df = df.melt(id_vars=id_vars, value_vars=pol_out, var_name="variable", value_name="value")
    df["variable"] = pd.Categorical(df["variable"], categories=pol_out, ordered=False)
    df = df.sort_values(["_orig_row_", "variable"], kind="mergesort").drop(columns=["_orig_row_"]).reset_index(drop=True)

    if flag_wind_pollutant and met_data is not None:
        drop_dup = [c for c in ("ws", "wd") if c in met_data.columns and c in df.columns]
        if drop_dup:
            df = df.drop(columns=drop_dup)
        df = df.merge(met_data, on=met_keys, how="left")
        ordered_cols = ["date"] + [c for c in ("ws", "wd") if c in df.columns]
        rest = [c for c in df.columns if c not in ordered_cols]
        df = df[ordered_cols + rest]

    return df, pol_out


def _normalise_timeplot_data(mydata: pd.DataFrame, normalise: str | None) -> pd.DataFrame:
    df = mydata.copy()
    if not isinstance(df["variable"].dtype, pd.CategoricalDtype):
        cats = list(dict.fromkeys(df["variable"].tolist()))
        df["variable"] = pd.Categorical(df["variable"], categories=cats, ordered=False)

    if normalise is None:
        return df

    if normalise == "mean":
        means = df.groupby("variable", observed=False)["value"].transform("mean")
        df["value"] = df["value"] / means
        return df

    try:
        parsed = datetime.strptime(str(normalise).strip(), "%d/%m/%Y")
    except ValueError as exc:
        raise ValueError(
            "Provided `normalise` option not recognised. "
            "`normalise` must be either 'mean' or a string in the format 'DD/MM/YYYY'."
        ) from exc

    target_ts = pd.Timestamp(parsed)
    date_s = pd.to_datetime(df["date"])
    if date_s.dt.tz is not None:
        target_ts = target_ts.tz_localize("GMT").tz_convert(date_s.dt.tz)

    valid = df.dropna(subset=["date", "value"]).copy()
    if valid.empty:
        df["value"] = np.nan
        return df
    valid["_diff_"] = (pd.to_datetime(valid["date"]) - target_ts).abs()
    idx_min = valid.groupby("variable", observed=True)["_diff_"].idxmin()
    target_map = valid.loc[idx_min].set_index("variable")["value"].to_dict()
    targets = df["variable"].map(target_map).astype(float)
    df["value"] = 100.0 * (df["value"] / targets)
    return df


def _replace_year(ts: pd.Timestamp, year: int) -> pd.Timestamp:
    try:
        return ts.replace(year=year)
    except ValueError:
        return ts.replace(year=year, day=28)


def timePlot(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    group: bool | str = _Missing(False),  # type: ignore[assignment]
    stack: bool = False,
    normalise: str | None = None,
    avg_time: str = _Missing("default"),  # type: ignore[assignment]
    data_thresh: float = 0,
    statistic: str = _Missing("mean"),  # type: ignore[assignment]
    percentile: float | Sequence[float] | None = None,
    date_pad: bool = False,
    type: str | Sequence[str] | None = None,
    cols: Any = _Missing("brewer1"),  # type: ignore[assignment]
    theme: str | ThemeConfig | None = "default",
    log: bool = False,
    step: bool | str = False,
    windflow: bool | dict[str, Any] | None = None,
    smooth: bool = False,
    smooth_k: int | None = None,
    ci: bool = True,
    ref_x: Any = None,
    ref_y: Any = None,
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "bottom",
    key_title: str | None = _Missing(None),  # type: ignore[assignment]
    name_pol: str | Sequence[str] | None = _Missing(None),  # type: ignore[assignment]
    date_breaks: int | str = 7,
    date_format: str | None = None,
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Plot time series for one or multiple pollutants, grouped or in separate panels.

    Port of ``openair::timePlot``.
    """
    del key_rows  # accepted for R signature compatibility
    extra_args = _normalise_extra_keys(kwargs)

    group_missing = _is_missing(group)
    group_val: bool | str = _unwrap(group)
    avg_time_missing = _is_missing(avg_time)
    avg_time_val: str = _unwrap(avg_time)
    stat_missing = _is_missing(statistic)
    stat_val: str = _unwrap(statistic)
    cols_missing = _is_missing(cols)
    cols_val: Any = _unwrap(cols)
    key_title_missing = _is_missing(key_title)
    key_title_val: str | None = _unwrap(key_title)
    name_pol_missing = _is_missing(name_pol)
    name_pol_val = _unwrap(name_pol)

    type_list = normalise_type(type)
    key_position = check_key_position(key_position, key)

    if cols_missing:
        cols_val = get_theme_cols(cols_val, theme, "qual")

    if "key_header" in extra_args or "key_footer" in extra_args:
        key_title_val = _check_key_header(key_title_val, extra_args)
        key_title_missing = False

    pollutants = _as_str_list(pollutant)

    pct_list: list[float] | None = None
    if percentile is not None:
        if isinstance(percentile, (int, float, np.number)):
            if not math.isnan(float(percentile)):
                pct_list = [float(percentile)]
        else:
            vals = [float(p) for p in percentile if not (isinstance(p, float) and math.isnan(p))]
            if vals:
                pct_list = vals

    group_is_col = isinstance(group_val, str)

    if pct_list is not None and len(pct_list) > 1 and len(pollutants) > 1:
        raise ValueError("Only one `pollutant` allowed when considering more than one `percentile`.")

    if stack and type_list is not None and len(type_list) > 1:
        raise ValueError("Cannot `stack` and have more than one `type`.")

    if group_val is False and type_list is not None and len(type_list) > 1 and (
        len(pollutants) > 1 or (pct_list is not None and len(pct_list) > 1)
    ):
        raise ValueError("`group` cannot be False and have more than one `type`.")

    check_type(type_list, max_types=2)

    if not stat_missing and avg_time_missing:
        warnings.warn("No `avg_time` specified; using 'month'.", UserWarning, stacklevel=2)
        avg_time_val = "month"

    if group_is_col:
        if group_val not in mydata.columns and group_val not in date_types:
            raise KeyError(f"Column {group_val!r} not found in `mydata`.")
        if type_list is not None and group_val in type_list:
            raise ValueError(f"`group` column {group_val!r} is also used in `type`. Choose one or the other.")
        if type_list is not None and len(type_list) > 1 and len(pollutants) > 1:
            raise ValueError("Cannot combine multiple `pollutant`s, multiple `type`s, and a `group` column simultaneously.")

    wf_opts = resolve_windflow_opts(windflow)
    cut_kwargs = _extract_cut_kwargs(extra_args)
    ta_kwargs = _extract_timeavg_kwargs(extra_args)

    df_prep, type_cols = _prepare_timeplot_data(
        mydata=mydata,
        pollutants=pollutants,
        type_list=type_list,
        avg_time=avg_time_val,
        date_pad=date_pad,
        windflow=wf_opts,
        group=group_val,
        cut_kwargs=cut_kwargs,
    )

    df_avg, pollutants = _time_average_timeplot_data(
        mydata=df_prep,
        pollutants=pollutants,
        type_cols=type_cols,
        statistic=stat_val,
        avg_time=avg_time_val,
        data_thresh=data_thresh,
        pct_list=pct_list,
        windflow=wf_opts,
        group=group_val,
        ta_kwargs=ta_kwargs,
        cut_kwargs=cut_kwargs,
    )

    df_out = _normalise_timeplot_data(df_avg, normalise=normalise)

    if avg_time_val != "default" and pct_list is not None and len(pct_list) > 1 and group_missing:
        group_val = True

    default_ylab = (
        f"normalised {', '.join(pollutants)}" if normalise is not None else ", ".join(pollutants)
    )

    if stack or type_list == ["year"]:
        dt_s = pd.to_datetime(df_out["date"])
        df_out["year"] = dt_s.dt.year.astype(str)
        first_year = int(dt_s.dt.year.iloc[0])
        df_out["date"] = dt_s.map(lambda ts: _replace_year(ts, first_year) if pd.notna(ts) else ts)
        if date_format is None:
            date_format = "%b"

    if not name_pol_missing and name_pol_val is not None:
        name_pol_list = _as_str_list(name_pol_val)
        if len(name_pol_list) != len(pollutants):
            raise ValueError("`name_pol` must have the same length as `pollutant`.")
        rename_map = dict(zip(pollutants, name_pol_list))
        df_out["variable"] = df_out["variable"].cat.rename_categories(rename_map)

    npol = len(df_out["variable"].cat.categories)
    colour_by_type = (not group_is_col) and (group_val is not True) and npol == 1 and bool(type_cols)
    type_colour_col = type_cols[0] if colour_by_type and type_cols else None

    aes_col = group_val if group_is_col else (type_colour_col if colour_by_type else "variable")
    if isinstance(df_out[aes_col].dtype, pd.CategoricalDtype):
        group_levels = list(df_out[aes_col].cat.categories)
    else:
        group_levels = list(dict.fromkeys(df_out[aes_col].dropna().astype(str).tolist()))
    n_groups = max(1, len(group_levels))

    if key_title_missing:
        legend_title = group_val if group_is_col else (type_colour_col if colour_by_type else None)
    else:
        legend_title = key_title_val

    facet_cols = list(type_cols or [])
    if group_val is not True and npol > 1:
        facet_cols.append("variable")
    if stack and "year" not in facet_cols:
        facet_cols.append("year")

    nrow = extra_args.get("nrow")
    ncol = extra_args.get("ncol")
    if nrow is None and ncol is None:
        if stack or type_list == ["year"]:
            ncol = 1
            nrow = len(df_out["year"].unique())
        elif group_val is not True and not type_list:
            ncol = 1
            nrow = npol

    if isinstance(step, bool):
        use_step = step
        step_where = "post"
    else:
        if step not in ("hv", "vh", "mid"):
            raise ValueError(f"`step` must be a bool or one of ('hv', 'vh', 'mid'), got {step!r}.")
        use_step = True
        step_where = {"hv": "post", "vh": "pre", "mid": "mid"}[step]

    palette = resolve_colour_opts(cols_val, n=n_groups)
    linetypes = [resolve_linetype(lt) for lt in _recycle(extra_args.get("linetype", extra_args.get("lty")), n_groups, 1)]
    linewidths = [float(lw) for lw in _recycle(extra_args.get("linewidth", extra_args.get("lwd")), n_groups, 1.0)]
    raw_shape = extra_args.get("shape", extra_args.get("pch"))
    use_shape = raw_shape is not None
    shapes = [_r_shape_to_mpl(s) for s in _recycle(raw_shape, n_groups, 16)] if use_shape else [None] * n_groups

    scales_arg = extra_args.get("scales", "fixed")
    sharey = scales_arg not in ("free", "free_y")
    sharex = scales_arg not in ("free", "free_x")

    if facet_cols:
        if len(facet_cols) == 1:
            fc = facet_cols[0]
            panel_cats = (
                list(df_out[fc].cat.categories)
                if isinstance(df_out[fc].dtype, pd.CategoricalDtype)
                else list(dict.fromkeys(df_out[fc].dropna().tolist()))
            )
            wd_layout = fc in ("wd", "wd_type")
            fig, axes_map, _ = create_facet_figure(
                panels=panel_cats,
                nrow=nrow,
                ncol=ncol,
                wd_layout=wd_layout,
                wd_res=int(extra_args.get("wd_res", 8)),
                theme=theme,
                key_position="none" if n_groups == 1 else key_position,
                sharex=sharex,
                sharey=sharey,
                extra_args=extra_args,
                auto_text=auto_text,
            )
            panel_iter = [(p, df_out[df_out[fc] == p], axes_map[p]) for p in panel_cats]
        else:
            fc1, fc2 = facet_cols[0], facet_cols[1]
            c1 = (
                list(df_out[fc1].cat.categories)
                if isinstance(df_out[fc1].dtype, pd.CategoricalDtype)
                else list(dict.fromkeys(df_out[fc1].dropna().tolist()))
            )
            c2 = (
                list(df_out[fc2].cat.categories)
                if isinstance(df_out[fc2].dtype, pd.CategoricalDtype)
                else list(dict.fromkeys(df_out[fc2].dropna().tolist()))
            )
            combos = [(v1, v2) for v2 in c2 for v1 in c1]
            panel_labels = [f"{v1} | {v2}" for v1, v2 in combos]
            fig, axes_map, _ = create_facet_figure(
                panels=panel_labels,
                nrow=len(c2),
                ncol=len(c1),
                theme=theme,
                key_position="none" if n_groups == 1 else key_position,
                sharex=sharex,
                sharey=sharey,
                extra_args=extra_args,
                auto_text=auto_text,
            )
            panel_iter = [
                (lbl, df_out[(df_out[fc1] == v1) & (df_out[fc2] == v2)], axes_map[lbl])
                for lbl, (v1, v2) in zip(panel_labels, combos)
            ]
    else:
        fig, axes_map, _ = create_facet_figure(
            panels=None,
            theme=theme,
            key_position="none" if n_groups == 1 else key_position,
            extra_args=extra_args,
            auto_text=auto_text,
        )
        panel_iter = [("default", df_out, axes_map["default"])]

    tz_val = None
    dt_col = pd.to_datetime(df_out["date"])
    if dt_col.dt.tz is not None:
        tz_val = str(dt_col.dt.tz)

    for _, sub, ax in panel_iter:
        if not sub.empty:
            for g_idx, g_val in enumerate(group_levels):
                gsub = sub[sub[aes_col].astype(str) == str(g_val)].sort_values("date", kind="mergesort")
                if gsub.empty:
                    continue
                col = _r_color_to_mpl(palette[g_idx % len(palette)])
                ls = linetypes[g_idx]
                lw = linewidths[g_idx]
                shp = shapes[g_idx]

                x_vals = pd.to_datetime(gsub["date"])
                y_vals = gsub["value"].to_numpy(dtype=np.float64)
                if use_step:
                    ax.step(x_vals, y_vals, where=step_where, color=col, linestyle=ls, linewidth=lw, zorder=3)
                else:
                    ax.plot(x_vals, y_vals, color=col, linestyle=ls, linewidth=lw, zorder=3)
                if shp is not None:
                    ax.scatter(x_vals, y_vals, color=col, marker=shp, s=18, zorder=4)
                if smooth:
                    _draw_gam_smooth(ax, x_vals, gsub["value"], color=col, ci=ci, smooth_k=smooth_k)

            if wf_opts["windflow"]:
                _draw_windflow_arrows(ax, sub, "date", "value", wf_opts, is_date_x=True)

        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x", axis_type="datetime", tz=tz_val)
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y", axis_type="numeric")

        if log:
            ax.set_yscale("log")
        _apply_date_axis(ax, date_breaks=date_breaks, date_format=date_format)

        if extra_args.get("xlim") is not None:
            ax.set_xlim(extra_args["xlim"])
        if extra_args.get("ylim") is not None:
            ax.set_ylim(extra_args["ylim"])

    ax_list = list(axes_map.values())
    apply_openair_style(
        fig,
        ax_list,
        theme=theme,
        coord="cartesian",
        key_position="none" if n_groups == 1 else key_position,
        extra_args=extra_args,
        xlab=extra_args.get("xlab", ""),
        ylab=extra_args.get("ylab", default_ylab),
        auto_text=auto_text,
    )

    if n_groups > 1 and key_position != "none":
        handles = [
            Line2D(
                [0],
                [0],
                color=_r_color_to_mpl(palette[i % len(palette)]),
                linestyle=linetypes[i],
                linewidth=max(1.2, linewidths[i]),
                marker=shapes[i] if use_shape else None,
            )
            for i in range(n_groups)
        ]
        add_openair_legend(
            fig,
            handles,
            [str(g) for g in group_levels],
            key_position=key_position,
            title=legend_title,
            ncol=key_columns,
            theme=theme,
            auto_text=auto_text,
            loc=_LEGEND_LOC_MAP.get(key_position, "outside lower center"),
        )

    if plot:
        fig.canvas.draw()

    return OpenairResult(
        plot=fig,
        data=df_out.reset_index(drop=True),
        call=f"timePlot(pollutant={pollutant!r})",
    )


def _parse_cut_interval(avg_time: str) -> tuple[int, str]:
    m = re.match(r"^\s*(\d+)?\s*([a-zA-Z]+)\s*$", avg_time)
    if not m:
        raise ValueError(f"`avg_time` {avg_time!r} not recognised.")
    n = int(m.group(1)) if m.group(1) else 1
    raw = m.group(2)
    unit = raw.lower()
    if unit.endswith("s") and unit != "dstday":
        unit = unit[:-1]
    if unit == "dstday":
        unit = "DSTday"
    if unit not in ("sec", "min", "hour", "day", "DSTday", "week", "month", "quarter", "year"):
        raise ValueError(f"`avg_time` unit {raw!r} not recognised.")
    return n, unit


def _cut_posixt(dates: pd.Series, avg_time: str) -> pd.Series:
    """Port of R ``base::cut.POSIXt`` for ``timeProp`` bar boundaries."""
    dt = pd.to_datetime(dates)
    tz = dt.dt.tz
    n, unit = _parse_cut_interval(avg_time)

    def _floor_single(s: pd.Series) -> pd.Series:
        if unit == "sec":
            return s.dt.floor("s")
        if unit == "min":
            return s.dt.floor("min")
        if unit == "hour":
            return s.dt.floor("h")
        if unit in ("day", "DSTday"):
            return s.dt.normalize()
        if unit == "week":
            return s.dt.normalize() - pd.to_timedelta(s.dt.day_of_week, unit="D")
        if unit == "month":
            out = pd.to_datetime({"year": s.dt.year, "month": s.dt.month, "day": 1})
            return out.dt.tz_localize(tz) if tz is not None else out
        if unit == "quarter":
            qm = ((s.dt.month - 1) // 3) * 3 + 1
            out = pd.to_datetime({"year": s.dt.year, "month": qm, "day": 1})
            return out.dt.tz_localize(tz) if tz is not None else out
        out = pd.to_datetime({"year": s.dt.year, "month": 1, "day": 1})
        return out.dt.tz_localize(tz) if tz is not None else out

    if n == 1:
        return _floor_single(dt)

    start = _floor_single(pd.Series([dt.min()])).iloc[0]
    end_max = dt.max()
    bins: list[pd.Timestamp] = []
    i = 0
    while True:
        if unit == "sec":
            cur = start + pd.Timedelta(seconds=i * n)
        elif unit == "min":
            cur = start + pd.Timedelta(minutes=i * n)
        elif unit == "hour":
            cur = start + pd.Timedelta(hours=i * n)
        elif unit in ("day", "DSTday"):
            cur = start + pd.Timedelta(days=i * n)
        elif unit == "week":
            cur = start + pd.Timedelta(weeks=i * n)
        elif unit == "month":
            cur = start + pd.DateOffset(months=i * n)
        elif unit == "quarter":
            cur = start + pd.DateOffset(months=3 * i * n)
        else:
            cur = start + pd.DateOffset(years=i * n)
        bins.append(cur)
        if cur > end_max:
            break
        i += 1

    bin_ns = pd.DatetimeIndex(bins).as_unit("ns").asi8
    dt_ns = pd.DatetimeIndex(dt).as_unit("ns").asi8
    idx = np.clip(np.searchsorted(bin_ns, dt_ns, side="right") - 1, 0, len(bins) - 1)
    res = pd.Series(pd.DatetimeIndex([bins[j] for j in idx]), index=dates.index)
    return res


def _fallback_step_timedelta(avg_time: str) -> pd.Timedelta:
    if avg_time == "season":
        return pd.Timedelta(days=91)
    n, unit = _parse_cut_interval(avg_time)
    mapping = {
        "sec": pd.Timedelta(seconds=n),
        "min": pd.Timedelta(minutes=n),
        "hour": pd.Timedelta(hours=n),
        "day": pd.Timedelta(days=n),
        "DSTday": pd.Timedelta(days=n),
        "week": pd.Timedelta(weeks=n),
        "month": pd.Timedelta(days=30 * n),
        "quarter": pd.Timedelta(days=91 * n),
        "year": pd.Timedelta(days=365 * n),
    }
    return mapping[unit]


def timeProp(
    mydata: pd.DataFrame,
    pollutant: str = "nox",
    proportion: str | None = "wd",
    avg_time: str = "day",
    type: str | Sequence[str] | None = None,
    cols: Any = _Missing("Set1"),  # type: ignore[assignment]
    theme: str | ThemeConfig | None = "default",
    normalise: bool = False,
    ref_x: Any = None,
    ref_y: Any = None,
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    key_title: str | None = _Missing(None),  # type: ignore[assignment]
    date_breaks: int | str = 7,
    date_format: str | None = None,
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Time series plot with categories shown as a stacked bar chart.

    Port of ``openair::timeProp``.
    """
    del key_rows
    extra_args = _normalise_extra_keys(kwargs)
    type_list = normalise_type(type)
    prop_list = normalise_type(proportion)
    prop_col = prop_list[0] if prop_list else None

    cols_missing = _is_missing(cols)
    cols_val: Any = _unwrap(cols)
    if cols_missing:
        cols_val = get_theme_cols(cols_val, theme, "qual")

    check_type(type_list, max_types=2)

    key_title_val = prop_col if _is_missing(key_title) else _unwrap(key_title)
    if "key_header" in extra_args or "key_footer" in extra_args:
        key_title_val = _check_key_header(key_title_val, extra_args)

    key_position = check_key_position(key_position, key)
    cut_kwargs = _extract_cut_kwargs(extra_args)

    cut_cols = list(type_list or []) + ([prop_col] if prop_col is not None else [])
    df = check_prep(mydata, ["date", pollutant], cut_cols or None, require_data=True)
    df = check_numeric(df, vars_=[pollutant])
    df = cutData(df, type=cut_cols or None, **cut_kwargs)

    if avg_time == "season":
        if type_list and any(t in ("season", "seasonyear") for t in type_list):
            raise ValueError("In `timeProp`, `type` and `avg_time` cannot both be 'season'.")
        df = cutData(df, type="seasonyear", **cut_kwargs)
        by_sy = ["seasonyear"] + list(type_list or [])
        df["xleft"] = df.groupby(by_sy, observed=True)["date"].transform("min")
        df = df.drop(columns=["seasonyear"])
    else:
        df["xleft"] = _cut_posixt(df["date"], avg_time)

    xleft_diffs = df["xleft"].diff().dropna()
    non_zero_diffs = xleft_diffs[xleft_diffs != pd.Timedelta(0)]
    if len(non_zero_diffs) > 0:
        step_td = pd.Timedelta(int(np.median(non_zero_diffs.dt.total_seconds() * 1e9)), unit="ns")
    else:
        step_td = _fallback_step_timedelta(avg_time)
    df["xright"] = df["xleft"] + step_td

    group_1 = ["xleft", "xright", *list(type_list or [])]
    group_2 = [*list(type_list or []), "xleft", "xright"] + ([prop_col] if prop_col is not None else [])

    df["mean_value"] = df.groupby(group_1, observed=True)[pollutant].transform("mean")
    results = (
        df.groupby(group_2, observed=True, sort=False)
        .agg(
            **{
                pollutant: (pollutant, "mean"),
                "mean_value": ("mean_value", "mean"),
                "n": (pollutant, "size"),
            }
        )
        .reset_index()
    )

    sort_cols = [*list(type_list or []), "xleft", "xright"] + ([prop_col] if prop_col is not None else [])
    results = results.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # Compute weighted contribution and stacked bar heights per interval
    grp_1_obj = results.groupby(group_1, observed=True, sort=False)
    n_sum = grp_1_obj["n"].transform("sum")
    results["weighted_mean"] = results[pollutant] * results["n"] / n_sum
    results["Var1"] = results["weighted_mean"].fillna(0.0)
    results["var2"] = results.groupby(group_1, observed=True, sort=False)["Var1"].cumsum()
    results["var2lag"] = results.groupby(group_1, observed=True, sort=False)["var2"].shift(1, fill_value=0.0)
    results["date"] = results["xleft"]

    if normalise:
        norm_by = [*list(type_list or []), "date"]
        v1_sum = results.groupby(norm_by, observed=True, sort=False)["Var1"].transform("sum")
        results["Var1"] = np.where(v1_sum > 0, results["Var1"] * (100.0 / v1_sum), 0.0)
        results["var2"] = results.groupby(norm_by, observed=True, sort=False)["Var1"].cumsum()
        results["var2lag"] = results.groupby(norm_by, observed=True, sort=False)["var2"].shift(1, fill_value=0.0)

    results = results.sort_values([*list(type_list or []), "date"], kind="mergesort").reset_index(drop=True)

    # Plotting
    if prop_col is not None:
        if isinstance(results[prop_col].dtype, pd.CategoricalDtype):
            prop_levels = list(results[prop_col].cat.categories)
        else:
            prop_levels = list(dict.fromkeys(results[prop_col].dropna().tolist()))
        n_prop = max(1, len(prop_levels))
        palette = resolve_colour_opts(cols_val, n=n_prop)
        color_map = {lvl: _r_color_to_mpl(palette[i % len(palette)]) for i, lvl in enumerate(prop_levels)}
    else:
        prop_levels = []
        single_col = _r_color_to_mpl(resolve_colour_opts(cols_val, n=1)[0])
        color_map = {}

    edge_col = _r_color_to_mpl(extra_args.get("border", "none"))
    edge_lw = float(extra_args.get("linewidth", extra_args.get("lwd", 0.25)))

    scales_arg = extra_args.get("scales", "fixed")
    sharey = scales_arg not in ("free", "free_y")
    sharex = scales_arg not in ("free", "free_x")

    if type_list:
        if len(type_list) == 1:
            tc = type_list[0]
            panel_cats = (
                list(results[tc].cat.categories)
                if isinstance(results[tc].dtype, pd.CategoricalDtype)
                else list(dict.fromkeys(results[tc].dropna().tolist()))
            )
            fig, axes_map, _ = create_facet_figure(
                panels=panel_cats,
                nrow=extra_args.get("nrow"),
                ncol=extra_args.get("ncol"),
                wd_layout=tc in ("wd", "wd_type"),
                wd_res=int(extra_args.get("wd_res", 8)),
                theme=theme,
                key_position=key_position if prop_col is not None else "none",
                sharex=sharex,
                sharey=sharey,
                extra_args=extra_args,
                auto_text=auto_text,
            )
            panel_iter = [(results[results[tc] == p], axes_map[p]) for p in panel_cats]
        else:
            tc1, tc2 = type_list[0], type_list[1]
            c1 = (
                list(results[tc1].cat.categories)
                if isinstance(results[tc1].dtype, pd.CategoricalDtype)
                else list(dict.fromkeys(results[tc1].dropna().tolist()))
            )
            c2 = (
                list(results[tc2].cat.categories)
                if isinstance(results[tc2].dtype, pd.CategoricalDtype)
                else list(dict.fromkeys(results[tc2].dropna().tolist()))
            )
            combos = [(v1, v2) for v2 in c2 for v1 in c1]
            labels = [f"{v1} | {v2}" for v1, v2 in combos]
            fig, axes_map, _ = create_facet_figure(
                panels=labels,
                nrow=len(c2),
                ncol=len(c1),
                theme=theme,
                key_position=key_position if prop_col is not None else "none",
                sharex=sharex,
                sharey=sharey,
                extra_args=extra_args,
                auto_text=auto_text,
            )
            panel_iter = [
                (results[(results[tc1] == v1) & (results[tc2] == v2)], axes_map[lbl])
                for lbl, (v1, v2) in zip(labels, combos)
            ]
    else:
        fig, axes_map, _ = create_facet_figure(
            panels=None,
            theme=theme,
            key_position=key_position if prop_col is not None else "none",
            extra_args=extra_args,
            auto_text=auto_text,
        )
        panel_iter = [(results, axes_map["default"])]

    tz_val = None
    xl_s = pd.to_datetime(results["xleft"])
    if xl_s.dt.tz is not None:
        tz_val = str(xl_s.dt.tz)

    for sub, ax in panel_iter:
        if not sub.empty:
            x0 = mdates.date2num(pd.to_datetime(sub["xleft"]))
            x1 = mdates.date2num(pd.to_datetime(sub["xright"]))
            y0 = sub["var2lag"].to_numpy(dtype=np.float64)
            y1 = sub["var2"].to_numpy(dtype=np.float64)
            cats = sub[prop_col].tolist() if prop_col is not None else [None] * len(sub)

            for lx, rx, by, ty, cat_val in zip(x0, x1, y0, y1, cats):
                h = ty - by
                if h <= 0 or math.isnan(h):
                    continue
                fc = color_map[cat_val] if prop_col is not None else single_col
                rect = Rectangle(
                    (lx, by),
                    rx - lx,
                    h,
                    facecolor=fc,
                    edgecolor=edge_col,
                    linewidth=edge_lw if edge_col != "none" else 0.0,
                    zorder=3,
                )
                ax.add_patch(rect)

            ax.set_xlim(float(np.min(x0)), float(np.max(x1)))
            ymax = float(np.nanmax(y1)) if len(y1) else 1.0
            if normalise:
                ax.set_ylim(0.0, 100.0)
            else:
                ax.set_ylim(0.0, max(1e-6, ymax * 1.1))

        if ref_x is not None:
            add_ref_lines(ax, ref_x, which="x", axis_type="datetime", tz=tz_val)
        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y", axis_type="numeric")

        _apply_date_axis(ax, date_breaks=date_breaks, date_format=date_format)
        if extra_args.get("xlim") is not None:
            ax.set_xlim(extra_args["xlim"])
        if extra_args.get("ylim") is not None:
            ax.set_ylim(extra_args["ylim"])

    ax_list = list(axes_map.values())
    default_ylab = f"% contribution to {pollutant}" if normalise else pollutant
    apply_openair_style(
        fig,
        ax_list,
        theme=theme,
        coord="cartesian",
        key_position=key_position if prop_col is not None else "none",
        extra_args=extra_args,
        xlab=extra_args.get("xlab", "date"),
        ylab=extra_args.get("ylab", default_ylab),
        caption=extra_args.get("caption", "contribution weighted by mean"),
        auto_text=auto_text,
    )

    if prop_col is not None and key_position != "none":
        handles = [
            Patch(
                facecolor=color_map[lvl],
                edgecolor=edge_col if edge_col != "none" else color_map[lvl],
                linewidth=edge_lw if edge_col != "none" else 0.0,
            )
            for lvl in prop_levels
        ]
        # Reverse legend order to match stacked bar bottom-to-top order (R guide_openair reverse=TRUE)
        add_openair_legend(
            fig,
            handles[::-1],
            [str(lvl) for lvl in prop_levels[::-1]],
            key_position=key_position,
            title=key_title_val,
            ncol=key_columns,
            theme=theme,
            auto_text=auto_text,
            loc=_LEGEND_LOC_MAP.get(key_position, "outside center right"),
        )

    if plot:
        fig.canvas.draw()

    return OpenairResult(
        plot=fig,
        data=results,
        call=f"timeProp(pollutant={pollutant!r}, proportion={proportion!r}, avg_time={avg_time!r})",
    )
