"""Port of ``openair/R/timeAverage.R`` — flexible time-series aggregation and expansion."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pytopenair.core.kernels import date_aggregate
from pytopenair.core.utilities import (
    check_duplicate_rows,
    check_prep,
    date_formats,
    map_type,
    normalise_type,
)
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.date_pad import (
    _find_time_interval,
    _is_date_only_series,
    _make_date_seq,
    _parse_strict_datetime,
    datePad,
)

_VALID_STATS = (
    "mean",
    "median",
    "frequency",
    "max",
    "min",
    "sum",
    "sd",
    "percentile",
    "data.cap",
)

_UNIT_SECONDS: dict[str, float] = {
    "sec": 1.0,
    "min": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
    "DSTday": 86400.0,
    "week": 86400.0 * 7.0,
    "month": 86400.0 * 31.0,
    "quarter": 86400.0 * 31.0 * 3.0,
    "season": 86400.0 * 31.0 * 3.0,
    "year": 3600.0 * 8784.0,
}


def _is_missing_arg(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except Exception:
        return False


def _parse_avg_time(avg_time: str) -> tuple[float, str]:
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)?\s*([A-Za-z]+)\s*$", avg_time)
    if not m:
        raise ValueError(f"Date unit {avg_time!r} not recognised.")
    n = float(m.group(1)) if m.group(1) else 1.0
    raw_unit = m.group(2)
    unit = raw_unit.lower()
    if unit.endswith("s") and unit != "dstday":
        unit = unit[:-1]
    if unit == "dstday":
        unit = "DSTday"
    if unit not in _UNIT_SECONDS:
        opts = ("sec", "min", "hour", "day", "week", "month", "quarter", "season", "year")
        raise ValueError(f"Date unit {raw_unit!r} not recognised. Possible options: {opts}.")
    return n, unit


def _floor_date_lubridate(dates: pd.Series, avg_time: str, tz: Any) -> pd.Series:
    """Floor timestamps identically to ``lubridate::floor_date`` / R ``timeAverage``."""
    n_units, unit = _parse_avg_time(avg_time)
    date_dtype = dates.dtype

    fixed_secs = {
        "sec": 1.0,
        "min": 60.0,
        "hour": 3600.0,
        "day": 86400.0,
        "DSTday": 86400.0,
        "week": 604800.0,
    }
    if unit in fixed_secs and n_units > 1.0:
        period_secs = n_units * fixed_secs[unit]
        epoch_ns = pd.DatetimeIndex(dates).as_unit("ns").asi8
        epoch_secs = epoch_ns / 1e9
        floored_secs = np.floor(epoch_secs / period_secs) * period_secs
        idx = pd.to_datetime(floored_secs, unit="s", utc=True)
        if tz is not None:
            idx = idx.tz_convert(tz)
        else:
            idx = idx.tz_localize(None)
        return pd.Series(idx, index=dates.index).astype(date_dtype)

    if unit == "sec":
        return dates.dt.floor("s")
    if unit == "min":
        return dates.dt.floor("min")
    if unit == "hour":
        return dates.dt.floor("h")
    if unit in ("day", "DSTday"):
        return dates.dt.normalize()
    if unit == "week":
        days_since_sun = (dates.dt.day_of_week + 1) % 7
        return dates.dt.normalize() - pd.to_timedelta(days_since_sun, unit="D")

    n_int = int(round(n_units))
    yrs = dates.dt.year.to_numpy(dtype=np.int64)
    mns = dates.dt.month.to_numpy(dtype=np.int64)

    if unit == "month":
        out_y = yrs
        out_m = ((mns - 1) // n_int) * n_int + 1
    elif unit == "quarter":
        step = 3 * n_int
        out_y = yrs
        out_m = ((mns - 1) // step) * step + 1
    elif unit == "season":
        out_y = np.where(np.isin(mns, [1, 2]), yrs - 1, yrs)
        out_m = np.select(
            [np.isin(mns, [12, 1, 2]), np.isin(mns, [3, 4, 5]), np.isin(mns, [6, 7, 8])],
            [12, 3, 6],
            default=9,
        )
    else:  # year
        out_y = (yrs // n_int) * n_int
        out_m = np.ones_like(yrs)

    floored = pd.to_datetime(
        {"year": out_y, "month": out_m, "day": np.ones_like(out_y)}
    )
    if tz is not None:
        floored = floored.dt.tz_localize(tz)
    return floored.astype(date_dtype)


def _pad_dates_timeavg(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    s_dt = df["date"].min()
    e_dt = df["date"].max()
    all_dates = pd.DataFrame({"date": _make_date_seq(s_dt, e_dt, interval, df["date"].dtype)})
    out = pd.merge(df, all_dates, on="date", how="outer")
    return out.sort_values("date", kind="mergesort").reset_index(drop=True)


def _any_dst(dates: pd.Series) -> bool:
    if dates.dt.tz is None:
        return False
    return bool(dates.map(lambda ts: ts.dst() is not None and ts.dst().total_seconds() != 0 if pd.notna(ts) else False).any())


def timeAverage(
    mydata: pd.DataFrame,
    avg_time: str = "day",
    data_thresh: float = 0.0,
    statistic: str = "mean",
    type: str | Sequence[str] | None = None,
    percentile: float | None = None,
    start_date: Any = None,
    end_date: Any = None,
    interval: str | None = None,
    vector_ws: bool = False,
    fill: bool = False,
    progress: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    """Port of ``openair::timeAverage`` — aggregate or expand time-series data."""
    del progress  # accepted for 1:1 signature compatibility
    norm_type = normalise_type(type)

    pct_val = None if _is_missing_arg(percentile) else float(percentile)
    if pct_val is not None:
        if pct_val < 0.0 or pct_val > 100.0:
            raise ValueError(f"Percentile range, {pct_val}, outside 0-100.")
        pct_val = pct_val / 100.0

    if data_thresh < 0.0 or data_thresh > 100.0:
        raise ValueError(f"Data capture range, {data_thresh}, outside 0-100.")
    thresh_prop = float(data_thresh) / 100.0

    if statistic not in _VALID_STATS:
        raise ValueError(f"`statistic` must be one of {_VALID_STATS}, got {statistic!r}.")
    if statistic == "percentile" and pct_val is None:
        raise ValueError("No `percentile` value supplied.")

    df = mydata.copy()
    if "date" in df.columns and _is_date_only_series(df["date"]):
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("GMT")
    elif "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]) and df["date"].dt.tz is None:
        df["date"] = df["date"].dt.tz_localize("GMT")

    vars_all = list(dict.fromkeys(["date", *df.columns]))
    df = check_prep(df, vars_=vars_all, type_arg=None)

    tz = df["date"].dt.tz if df["date"].dt.tz is not None else "GMT"
    date_dtype = df["date"].dtype

    s_parsed: pd.Timestamp | None = None
    e_parsed: pd.Timestamp | None = None
    if not _is_missing_arg(start_date):
        s_parsed = _parse_strict_datetime(start_date, formats=date_formats, tz=tz, arg="start_date")
    if not _is_missing_arg(end_date):
        e_parsed = _parse_strict_datetime(end_date, formats=date_formats, tz=tz, arg="end_date")
    int_val = None if _is_missing_arg(interval) else str(interval)

    df = cutData(df, type=norm_type, **kwargs)
    check_duplicate_rows(df, norm_type, abort=False)

    keep_cols = list(dict.fromkeys(["date", *(norm_type or [])]))
    for col in df.columns:
        if col not in keep_cols and pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            keep_cols.append(col)
    df = df[keep_cols]

    def calc_mean(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.copy()
        if s_parsed is not None and not (grp["date"] == s_parsed).any():
            row = pd.DataFrame({"date": pd.Series([s_parsed], dtype=date_dtype)})
            for c in grp.columns:
                if c != "date":
                    row[c] = grp[c].iloc[0] if c in (norm_type or []) else np.nan
            grp = pd.concat([row, grp], ignore_index=True)

        if e_parsed is not None and not (grp["date"] == e_parsed).any():
            row = pd.DataFrame({"date": pd.Series([e_parsed], dtype=date_dtype)})
            for c in grp.columns:
                if c != "date":
                    row[c] = grp[c].iloc[0] if c in (norm_type or []) else np.nan
            grp = pd.concat([grp, row], ignore_index=True)

        grp["date"] = grp["date"].astype(date_dtype)

        seconds_data = float(_find_time_interval(grp["date"], return_seconds=True))
        n_units, unit = _parse_avg_time(avg_time)
        seconds_avg = n_units * _UNIT_SECONDS[unit]

        if seconds_avg < seconds_data:
            return datePad(grp, type=None, interval=avg_time, fill=fill)

        padded = False
        if int_val is not None:
            grp = _pad_dates_timeavg(grp, interval=int_val)
            padded = True

        has_wd = "wd" in grp.columns and pd.api.types.is_numeric_dtype(grp["wd"])
        if has_wd:
            rad = 2.0 * math.pi * grp["wd"].to_numpy(dtype=np.float64) / 360.0
            if "ws" in grp.columns and vector_ws:
                ws_arr = grp["ws"].to_numpy(dtype=np.float64)
                grp["Uu"] = ws_arr * np.sin(rad)
                grp["Vv"] = ws_arr * np.cos(rad)
            else:
                grp["Uu"] = np.sin(rad)
                grp["Vv"] = np.cos(rad)

        if thresh_prop != 0.0 and not padded:
            grp = datePad(grp, type=None)

        grp["date"] = _floor_date_lubridate(grp["date"], avg_time=avg_time, tz=tz)

        # Exclude type columns before date_aggregate if any numeric type column slipped in;
        # map_type re-attaches type columns cleanly.
        agg_input = grp.drop(columns=[c for c in (norm_type or []) if c in grp.columns])
        avmet = date_aggregate(
            agg_input,
            date_col="date",
            statistic=statistic,
            threshold=thresh_prop,
            probs=pct_val if pct_val is not None else 0.5,
        )
        avmet["date"] = pd.to_datetime(avmet["date"]).astype(date_dtype)

        if has_wd:
            if statistic not in ("data.cap", "max", "min", "sum", "frequency"):
                uu = avmet["Uu"].to_numpy(dtype=np.float64)
                vv = avmet["Vv"].to_numpy(dtype=np.float64)
                avmet["wd"] = np.mod(np.degrees(np.arctan2(uu, vv)), 360.0)
                if "ws" in grp.columns and vector_ws:
                    avmet["ws"] = np.sqrt(uu * uu + vv * vv)
            avmet = avmet.drop(columns=[c for c in ("Uu", "Vv") if c in avmet.columns])

        if unit != "season" and not _any_dst(avmet["date"]):
            avmet = _pad_dates_timeavg(avmet, interval=avg_time)
        else:
            avmet = avmet.sort_values("date", kind="mergesort").reset_index(drop=True)

        return avmet

    out = map_type(df, type_cols=norm_type, fun=calc_mean)
    return out.reset_index(drop=True)
