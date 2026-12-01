"""Port of ``openair/R/calendarPlot.R`` — calendar heatmap plot."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Sequence
import warnings

import matplotlib as mpl
from matplotlib.collections import PatchCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np
import pandas as pd

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import (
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
    create_facet_figure,
    get_theme_col_na,
    get_theme_cols,
    resolve_linetype,
)
from pytopenair.core.utilities import (
    check_key_position,
    check_numeric,
    check_prep,
    check_type,
    map_type,
    normalise_type,
)
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.select_by_date import selectByDate
from pytopenair.utils.time_average import timeAverage


class _Missing:
    """Sentinel distinguishing omitted arguments from explicit ``None``/defaults."""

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


def _prepare_calendar_data(
    mydata: pd.DataFrame,
    year: int | Sequence[int] | None,
    month: int | Sequence[int] | None,
    pollutant: str,
    other_type: list[str] | None,
    windflow: dict[str, Any],
    cut_kwargs: dict[str, Any],
) -> pd.DataFrame:
    df = mydata.copy()
    if year is not None:
        df = selectByDate(df, year=year)
    if month is not None:
        df = selectByDate(df, month=month)

    if len(df) == 0:
        raise ValueError("No data to plot. Check `year` and `month`.")

    vars_ = ["date", pollutant]
    if windflow["windflow"]:
        vars_.extend(["wd", "ws"])

    cut_names = ["wd_cuts"] if other_type == ["wd"] else None
    df = check_prep(df, vars_, other_type, require_data=True)
    df = check_numeric(df, [v for v in vars_ if v != "date"])
    df = cutData(df, type=other_type, names=cut_names, **cut_kwargs)
    return df


def _prepare_calendar_grid(mydata: pd.DataFrame, pollutant: str, w_shift: int) -> pd.DataFrame:
    first_date = pd.Timestamp(mydata["date"].iloc[0])
    # %w: Sunday=0..Saturday=6
    w_first = int(first_date.strftime("%w"))
    pad_start = (w_first - w_shift) % 7 + 1

    conc = mydata[pollutant].to_numpy(dtype=np.float64)[::-1]
    dates_ts = pd.to_datetime(mydata["date"]).reset_index(drop=True)
    actual_date = dates_ts.iloc[::-1].to_numpy()
    the_dates = dates_ts.dt.day.to_numpy(dtype=np.int64)[::-1]

    days_at_end = (7 * 6) - pad_start - len(mydata)

    if days_at_end > 0:
        last_d = pd.Timestamp(dates_ts.iloc[-1])
        end_seq = [last_d + pd.Timedelta(days=int(k)) for k in range(1, days_at_end + 1)]
        end_days = np.array([d.day for d in reversed(end_seq)], dtype=np.int64)
        conc = np.concatenate([np.full(days_at_end, np.nan), conc])
        actual_date = np.concatenate([np.full(days_at_end, np.datetime64("NaT", "ns"), dtype="datetime64[ns]"), actual_date])
        the_dates = np.concatenate([end_days, the_dates])

    if pad_start > 0:
        begin_seq = [first_date - pd.Timedelta(days=int(k)) for k in range(1, pad_start + 1)]
        begin_days = np.array([d.day for d in begin_seq], dtype=np.int64)
        conc = np.concatenate([conc, np.full(pad_start, np.nan)])
        actual_date = np.concatenate([actual_date, np.full(pad_start, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")])
        the_dates = np.concatenate([the_dates, begin_days])

    date_colour = np.array(
        ["grey70"] * max(0, days_at_end) + ["black"] * len(mydata) + ["grey70"] * max(0, pad_start),
        dtype=object,
    )

    def _rev_matrix(arr: np.ndarray) -> np.ndarray:
        mat = arr.reshape((6, 7))
        return mat[:, ::-1].reshape(-1)

    conc_mat = _rev_matrix(conc)
    date_mat = _rev_matrix(the_dates)
    actual_date_mat = _rev_matrix(actual_date)
    colour_mat = _rev_matrix(date_colour)

    xs = np.tile(np.arange(1, 8, dtype=np.int64), 6)
    ys = np.repeat(np.arange(1, 7, dtype=np.int64), 7)

    return pd.DataFrame(
        {
            "x": xs,
            "y": ys,
            "conc.mat": conc_mat,
            "date.mat": date_mat,
            "dateColour": colour_mat,
            "date": pd.to_datetime(actual_date_mat),
        }
    )


def _draw_windflow_arrows(
    ax: mpl.axes.Axes,
    df: pd.DataFrame,
    windflow: dict[str, Any],
    max_ws_global: float | None = None,
) -> None:
    sub = df.dropna(subset=["ws", "wd"]).copy()
    sub = sub[sub["ws"] > 0]
    if sub.empty:
        return

    ws = sub["ws"].to_numpy(dtype=np.float64)
    wd = sub["wd"].to_numpy(dtype=np.float64)
    xs = sub["x"].to_numpy(dtype=np.float64)
    ys = sub["y"].to_numpy(dtype=np.float64)

    lims = windflow.get("limits") or [None, None]
    ws_min = float(lims[0]) if lims[0] is not None else 0.0
    ws_max = float(lims[1]) if lims[1] is not None else (max_ws_global or float(np.nanmax(ws)))
    if ws_max <= ws_min:
        ws_max = ws_min + 1.0

    rng = windflow.get("range") or [0.01, 0.5]
    lo_r, hi_r = float(rng[0]), float(rng[1])
    norm = np.clip((ws - ws_min) / (ws_max - ws_min), 0.0, 1.0)
    lengths = (lo_r + norm * (hi_r - lo_r)) * 1.4

    angles_rad = np.deg2rad(-wd - 90.0)
    dx = lengths * np.cos(angles_rad)
    dy = lengths * np.sin(angles_rad)

    col = _r_color_to_mpl(windflow.get("colour", "black"))
    ls = resolve_linetype(windflow.get("linetype", 1))
    lw = float(windflow.get("linewidth", 0.75))
    alpha = float(windflow.get("alpha", 1.0))

    for x0, y0, ux, uy in zip(xs, ys, dx, dy):
        arr = FancyArrowPatch(
            (x0 - 0.5 * ux, y0 - 0.5 * uy),
            (x0 + 0.5 * ux, y0 + 0.5 * uy),
            arrowstyle="-|>,head_length=3.5,head_width=2.2",
            color=col,
            linewidth=lw,
            linestyle=ls,
            alpha=alpha,
            zorder=4,
        )
        ax.add_patch(arr)


def calendarPlot(
    mydata: pd.DataFrame,
    pollutant: str = "nox",
    year: int | Sequence[int] | None = _Missing(None),  # type: ignore[assignment]
    month: int | Sequence[int] | None = None,
    type: str | Sequence[str] = "month",
    statistic: str = "mean",
    data_thresh: float = 0.0,
    percentile: float | None = None,
    annotate: str = "date",
    windflow: bool | dict[str, Any] | None = None,
    cols: str | Sequence[str] | dict[str, Any] = _Missing("heat"),  # type: ignore[assignment]
    theme: str | ThemeConfig = "default",
    limits: Sequence[float] | None = None,
    breaks: int | float | Sequence[float] | dict[str, Any] | None = None,
    trans: bool | str = False,
    lim: float | None = None,
    col_lim: Sequence[str] = ("grey30", "black"),
    col_na: str = _Missing("white"),  # type: ignore[assignment]
    font_lim: Sequence[int] = (1, 2),
    cex_lim: Sequence[float] = (0.6, 0.9),
    cex_date: float = 0.6,
    digits: int = 0,
    w_shift: int = 0,
    w_abbr_len: int = 1,
    remove_empty: bool = True,
    show_year: bool = True,
    key_title: str | None = _Missing(None),  # type: ignore[assignment]
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Port of ``openair::calendarPlot`` — plot daily time series in calendar layout."""
    del cex_date  # accepted for 1:1 R signature compatibility

    extra_args = dict(kwargs)
    missing_cols = isinstance(cols, _Missing)
    cols_val: Any = cols.default if missing_cols else cols
    missing_col_na = isinstance(col_na, _Missing)
    col_na_val: str = col_na.default if missing_col_na else col_na
    missing_year = isinstance(year, _Missing)
    year_val: Any = year.default if missing_year else year
    missing_kt = isinstance(key_title, _Missing)
    kt_val: str | None = f"{statistic} {pollutant}" if missing_kt else key_title

    if annotate in ("ws", "wd"):
        warnings.warn(
            "`annotate` no longer supports 'ws' or 'wd'. Use `windflow=True` instead.",
            UserWarning,
            stacklevel=2,
        )
        annotate = "none"
        windflow = windflowOpts_compat = {"range": [0.01, 0.5], "linewidth": 0.75, "windflow": True}
        del windflowOpts_compat

    type_list = [type] if isinstance(type, str) else list(type)
    check_type(type_list, max_types=2)

    if len(type_list) == 2:
        if "month" not in type_list:
            raise ValueError("In `calendarPlot`, at least one `type` must be 'month'.")
        months_as_rows = type_list[0] == "month"
        other_type = normalise_type(list(dict.fromkeys(t for t in type_list if t != "month")))
    else:
        other_type = normalise_type([t for t in type_list if t != "month"])
        months_as_rows = False

    if annotate not in ("date", "value", "none"):
        raise ValueError(f"`annotate` must be 'date', 'value', or 'none', got {annotate!r}.")

    wf_opts = resolve_windflow_opts(windflow, range=[0.01, 0.5], linewidth=0.75)
    if wf_opts["windflow"]:
        annotate = "none"

    key_position = check_key_position(key_position, key)

    if missing_cols:
        cols_val = get_theme_cols(cols_val, theme, "seq")
    if missing_col_na:
        col_na_val = get_theme_col_na(col_na_val, theme)

    if w_shift < 0 or w_shift > 6:
        raise ValueError(f"`w_shift` should be between 0 and 6, got {w_shift!r}.")

    break_opts = resolve_break_opts(breaks, extra_args)
    kt_val = _check_key_header(kt_val, extra_args)

    col_arrow = extra_args.pop("col_arrow", extra_args.pop("col.arrow", None))
    if col_arrow is not None:
        warnings.warn(
            "`col.arrow` is deprecated; use `windflow=windflowOpts(colour=...)`.",
            UserWarning,
            stacklevel=2,
        )
        wf_opts["colour"] = col_arrow

    if missing_year and other_type != ["year"]:
        dt_years = pd.to_datetime(mydata["date"]).dt.year.dropna().unique()
        if len(dt_years) > 1:
            year_val = int(dt_years[0])
            warnings.warn(
                f"Multiple years of data detected. Setting `year` to {year_val}.",
                UserWarning,
                stacklevel=2,
            )

    if other_type == ["year"]:
        show_year = False

    cut_kwargs = {
        k: extra_args[k]
        for k in ("hemisphere", "n_levels", "wd_res", "start_day", "start_season", "local_tz", "latitude", "longitude", "drop")
        if k in extra_args
    }
    prep_df = _prepare_calendar_data(
        mydata,
        year=year_val,
        month=month,
        pollutant=pollutant,
        other_type=other_type,
        windflow=wf_opts,
        cut_kwargs=cut_kwargs,
    )

    if other_type == ["wd"]:
        other_type = ["wd_cuts"]

    # Date span from 1st of min month to last day of max month
    min_ts = pd.Timestamp(prep_df["date"].min())
    max_ts = pd.Timestamp(prep_df["date"].max())
    start_day = pd.Timestamp(year=min_ts.year, month=min_ts.month, day=1)
    if max_ts.hour == 0 and max_ts.minute == 0 and max_ts.second == 0 and max_ts.day == 1 and max_ts > start_day:
        end_day = max_ts - pd.Timedelta(days=1)
    else:
        end_day = (pd.Timestamp(year=max_ts.year, month=max_ts.month, day=1) + pd.DateOffset(months=1)) - pd.Timedelta(days=1)
    all_dates = pd.date_range(start_day, end_day, freq="D")

    if statistic in ("max", "min"):
        work = prep_df.copy()
        work["_day"] = pd.to_datetime(work["date"]).dt.tz_localize(None).dt.normalize()
        group_keys = ["_day"] + (other_type or [])
        valid_mask = work[pollutant].notna()
        valid_work = work.loc[valid_mask]
        if statistic == "max":
            idx = valid_work.groupby(group_keys, observed=True)[pollutant].idxmax()
        else:
            idx = valid_work.groupby(group_keys, observed=True)[pollutant].idxmin()
        maxes = work.loc[idx].copy()
        maxes["date"] = maxes["_day"]
        maxes = maxes.drop(columns=[c for c in ("_day", pollutant) if c in maxes.columns])

        daily = timeAverage(
            prep_df,
            avg_time="day",
            type=other_type,
            statistic=statistic,
            data_thresh=data_thresh,
        )
        daily["date"] = pd.to_datetime(daily["date"]).dt.tz_localize(None).dt.normalize()
        daily = daily.drop(columns=[c for c in ("ws", "wd") if c in daily.columns])
        join_cols = ["date"] + (other_type or [])
        daily = daily.merge(maxes, on=join_cols, how="left")
    else:
        daily = timeAverage(
            prep_df,
            avg_time="day",
            type=other_type,
            statistic=statistic,
            data_thresh=data_thresh,
            percentile=percentile,
        )
        daily["date"] = pd.to_datetime(daily["date"]).dt.tz_localize(None).dt.normalize()

    # Ensure all days in period exist
    if other_type == ["year"]:
        base_dates = cutData(pd.DataFrame({"date": all_dates}), type="year")
        daily = base_dates.merge(daily, on=["date", "year"], how="left")
    else:
        all_rows = pd.DataFrame({"date": all_dates})
        if other_type:
            t_col = other_type[0]
            uniq_lvls = daily[t_col].dropna().unique()
            all_rows = all_rows.merge(pd.DataFrame({t_col: uniq_lvls}), how="cross")
            daily = all_rows.merge(daily, on=["date", t_col], how="left")
        else:
            daily = all_rows.merge(daily, on="date", how="left")

    # Build cuts (month or Month-Year)
    if show_year:
        cuts_raw = daily["date"].dt.strftime("%B-%Y")
        cats = list(dict.fromkeys(cuts_raw.tolist()))
        daily["cuts"] = pd.Categorical(cuts_raw, categories=cats, ordered=True)
    else:
        cuts_raw = daily["date"].dt.strftime("%B")
        years_str = daily["date"].dt.strftime("%Y")
        tmp = pd.DataFrame({"cuts": cuts_raw, "years": years_str}).drop_duplicates()
        has_dup_months = tmp["cuts"].value_counts().gt(1).any() or tmp["years"].nunique() > 1
        if has_dup_months and other_type != ["year"]:
            cuts_raw = daily["date"].dt.strftime("%B-%Y")
        cats = list(dict.fromkeys(cuts_raw.tolist()))
        daily["cuts"] = pd.Categorical(cuts_raw, categories=cats, ordered=True)

    full_type = (["cuts"] + other_type) if months_as_rows else ((other_type or []) + ["cuts"])

    if remove_empty:
        non_empty_cuts = daily.groupby("cuts", observed=True)[pollutant].apply(lambda s: s.notna().any())
        keep_cuts = non_empty_cuts[non_empty_cuts].index
        daily = daily[daily["cuts"].isin(keep_cuts)].copy()
        daily["cuts"] = daily["cuts"].cat.remove_unused_categories()

    original_data = daily.copy()

    if month is not None:
        m_list = [month] if isinstance(month, (int, np.integer)) else list(month)
        daily = daily[daily["date"].dt.month.isin([int(m) for m in m_list])].copy()
        if isinstance(daily["cuts"].dtype, pd.CategoricalDtype):
            daily["cuts"] = daily["cuts"].cat.remove_unused_categories()

    grid_df = map_type(
        daily,
        type_cols=full_type,
        fun=lambda df: _prepare_calendar_grid(df, pollutant=pollutant, w_shift=w_shift),
        row_bind=True,
    )
    grid_df["value"] = grid_df["conc.mat"].to_numpy(dtype=np.float64)

    categorical = break_opts["breaks"] is not None
    conc_labs = grid_df["conc.mat"].copy()
    if categorical:
        grid_df["conc.mat"] = cut_plot_breaks(grid_df["conc.mat"], break_opts)

    extra_join_cols = [c for c in full_type if c != "cuts"]
    keep_orig = ["date"] + [c for c in ("ws", "wd", *extra_join_cols) if c in original_data.columns]
    orig_sub = original_data[keep_orig].drop_duplicates(subset=["date", *extra_join_cols])
    newdata = grid_df.merge(orig_sub, on=["date", *extra_join_cols], how="left")

    # Weekday abbreviations matching ISOdate(2000, 1, 2:8) (Sun..Sat)
    sun_to_sat = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    weekday_abb = [sun_to_sat[(k + w_shift) % 7][: max(1, int(w_abbr_len))] for k in range(6, 13)]

    # Build facet panels
    if len(full_type) == 1:
        t0 = full_type[0]
        if isinstance(newdata[t0].dtype, pd.CategoricalDtype):
            panels = list(newdata[t0].cat.categories)
        else:
            panels = list(dict.fromkeys(newdata[t0].tolist()))
        panel_keys = [(p,) for p in panels]
        panel_labels = [str(p) for p in panels]
        nrow = extra_args.get("nrow")
        ncol = extra_args.get("ncol")
    else:
        row_col, col_col = full_type[0], full_type[1]
        r_vals = (
            list(newdata[row_col].cat.categories)
            if isinstance(newdata[row_col].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(newdata[row_col].tolist()))
        )
        c_vals = (
            list(newdata[col_col].cat.categories)
            if isinstance(newdata[col_col].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(newdata[col_col].tolist()))
        )
        panel_keys = [(r, c) for r in r_vals for c in c_vals]
        panel_labels = [f"{r} | {c}" for r, c in panel_keys]
        nrow = extra_args.get("nrow", len(r_vals))
        ncol = extra_args.get("ncol", len(c_vals))

    fig, axes_map, cfg = create_facet_figure(
        panels=panel_labels,
        nrow=nrow,
        ncol=ncol,
        coord="cartesian",
        theme=theme,
        key_position=key_position,
        sharex=True,
        sharey=True,
        extra_args=extra_args,
        auto_text=auto_text,
    )

    border_col = _r_color_to_mpl(extra_args.get("border", "grey90"))
    na_text_col = _r_color_to_mpl(extra_args.get("border", "grey80"))
    col_na_mpl = _r_color_to_mpl(col_na_val)
    col_lim_mpl = [_r_color_to_mpl(c) for c in col_lim]

    # Color mapping setup
    if categorical:
        cats_lvl = list(newdata["conc.mat"].cat.categories)
        pal = resolve_colour_opts(cols_val, n=max(1, len(cats_lvl)))
        cat_to_color = {lv: pal[i] for i, lv in enumerate(cats_lvl)}
        mappable = None
        norm = None
    else:
        pal = resolve_colour_opts(cols_val, n=100)
        cmap = ListedColormap(pal)
        vals_num = newdata["conc.mat"].to_numpy(dtype=np.float64)
        finite_vals = vals_num[np.isfinite(vals_num)]
        if limits is not None:
            vmin, vmax = float(limits[0]), float(limits[1])
        elif len(finite_vals) > 0:
            vmin, vmax = float(np.min(finite_vals)), float(np.max(finite_vals))
        else:
            vmin, vmax = 0.0, 1.0
        if vmin == vmax:
            vmax = vmin + 1.0
        if trans is True or trans == "log10":
            norm = LogNorm(vmin=max(vmin, 1e-9), vmax=max(vmax, 1e-8), clip=True)
        else:
            norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
        mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])

    max_ws_global = (
        float(newdata["ws"].max()) if ("ws" in newdata.columns and newdata["ws"].notna().any()) else None
    )

    for key_tuple, plabel in zip(panel_keys, panel_labels):
        ax = axes_map[plabel]
        if len(full_type) == 1:
            sub = newdata[newdata[full_type[0]] == key_tuple[0]]
            sub_labs = conc_labs.loc[sub.index]
        else:
            sub = newdata[(newdata[full_type[0]] == key_tuple[0]) & (newdata[full_type[1]] == key_tuple[1])]
            sub_labs = conc_labs.loc[sub.index]

        patches = []
        facecolors = []
        for idx, row in sub.iterrows():
            val = row["conc.mat"]
            if pd.isna(val):
                fc = col_na_mpl
            elif categorical:
                fc = cat_to_color.get(val, col_na_mpl)
            else:
                fc = mappable.to_rgba(float(val))  # type: ignore[union-attr]
            patches.append(Rectangle((row["x"] - 0.5, row["y"] - 0.5), 1.0, 1.0))
            facecolors.append(fc)

        pc = PatchCollection(patches, facecolors=facecolors, edgecolors=border_col, linewidths=0.5, zorder=2)
        ax.add_collection(pc)

        # Annotations
        na_sub = sub[sub["conc.mat"].isna()]
        for _, row in na_sub.iterrows():
            ax.text(
                row["x"],
                row["y"],
                str(int(row["date.mat"])),
                ha="center",
                va="center",
                fontsize=float(cex_lim[0]) * 11.0,
                fontweight="bold" if font_lim[0] == 2 else "normal",
                color=na_text_col,
                zorder=3,
            )

        valid_sub = sub[sub["conc.mat"].notna()]
        if annotate == "date":
            for _, row in valid_sub.iterrows():
                ax.text(
                    row["x"],
                    row["y"],
                    str(int(row["date.mat"])),
                    ha="center",
                    va="center",
                    fontsize=float(cex_lim[0]) * 11.0,
                    fontweight="bold" if font_lim[0] == 2 else "normal",
                    color=col_lim_mpl[1],
                    zorder=3,
                )
        elif annotate == "value":
            thresh = float("inf") if lim is None else float(lim)
            for idx, row in valid_sub.iterrows():
                v_raw = float(sub_labs.loc[idx])
                is_hi = v_raw >= thresh
                c_txt = col_lim_mpl[1] if (math.isinf(thresh) or is_hi) else col_lim_mpl[0]
                f_sz = float(cex_lim[1] if is_hi else cex_lim[0]) * 11.0
                f_wt = "bold" if (font_lim[1] if is_hi else font_lim[0]) == 2 else "normal"
                lbl_txt = f"{round(v_raw, digits):.{max(0, int(digits))}f}"
                ax.text(row["x"], row["y"], lbl_txt, ha="center", va="center", fontsize=f_sz, fontweight=f_wt, color=c_txt, zorder=3)

        if wf_opts["windflow"] and "ws" in sub.columns and "wd" in sub.columns:
            _draw_windflow_arrows(ax, sub, wf_opts, max_ws_global=max_ws_global)

        ax.set_xlim(0.5, 7.5)
        ax.set_ylim(0.5, 6.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(range(1, 8))
        ax.set_xticklabels(weekday_abb)
        ax.set_yticks([])
        ax.tick_params(axis="both", length=0)
        ax.grid(False)

    if categorical:
        handles = [Patch(facecolor=cat_to_color[lv], edgecolor=border_col) for lv in cats_lvl]
        loc_map = {
            "right": "outside center right",
            "left": "outside center left",
            "top": "outside upper center",
            "bottom": "outside lower center",
        }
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
            loc=loc_map.get(key_position, "outside center right"),
        )
    elif mappable is not None:
        add_openair_colorbar(
            fig,
            mappable,
            axes=list(axes_map.values()),
            key_position=key_position,
            title=kt_val,
            theme=theme,
            auto_text=auto_text,
        )

    if plot:
        fig.canvas.draw()

    out_cols = [c for c in newdata.columns if c != "conc.labs"]
    return OpenairResult(plot=fig, data=newdata[out_cols].reset_index(drop=True), call="calendarPlot")
