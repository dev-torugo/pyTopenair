"""Port of ``openair/R/datePad.R`` — time-series padding and shared date helpers."""

from __future__ import annotations

from datetime import date, datetime
import math
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pytopenair.core.utilities import (
    check_duplicate_rows,
    date_formats,
    map_type,
    normalise_type,
)
from pytopenair.utils.cut_data import cutData


def _is_date_only_series(s: pd.Series) -> bool:
    """Return True when ``s`` holds ``datetime.date`` objects (without time of day)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return False
    non_na = s.dropna()
    if len(non_na) == 0:
        return False
    return all(isinstance(v, date) and not isinstance(v, datetime) for v in non_na)


def _validate_date_column(mydata: pd.DataFrame) -> bool:
    """Validate ``mydata['date']`` exists and is datetime64 or Date; return ``is_date_only``."""
    if "date" not in mydata.columns:
        raise KeyError("`mydata` must contain a `date` column.")
    s = mydata["date"]
    if pd.api.types.is_datetime64_any_dtype(s):
        return False
    if _is_date_only_series(s):
        return True
    raise TypeError(
        f"`mydata['date']` must be in Date or datetime64 format, not {s.dtype}."
    )


def _format_resolution(fmt: str) -> str | None:
    cleaned = fmt.replace("%%", "")
    if re.search(r"%O?[HIMSTRXcpkl]", cleaned):
        return None
    if re.search(r"%O?[dejDFx]", cleaned):
        return "day"
    if re.search(r"%O?[mbBh]", cleaned):
        return "month"
    return "year"


def _parse_strict_datetime(
    x: Any,
    formats: str | Sequence[str] = date_formats,
    tz: str | Any | None = "GMT",
    end_of_period: bool = False,
    arg: str = "date",
) -> pd.Timestamp:
    """Strictly parse a single date/datetime in ``tz``."""
    if x is None or isinstance(x, (list, tuple, set, dict, pd.Series, pd.Index, np.ndarray)):
        raise ValueError(f"`{arg}` must be a single date.")
    try:
        if pd.isna(x):
            raise ValueError(f"`{arg}` must be a single date, not NA.")
    except (TypeError, ValueError) as exc:
        if "must be a single date" in str(exc):
            raise

    fmt_list = [formats] if isinstance(formats, str) else list(formats)
    period: str | None = None
    out: pd.Timestamp | None = None

    if isinstance(x, pd.Timestamp):
        out = x
        if tz is not None:
            out = out.tz_localize(tz) if out.tzinfo is None else out.tz_convert(tz)
        elif out.tzinfo is not None:
            out = out.tz_localize(None)
    elif isinstance(x, datetime):
        out = pd.Timestamp(x)
        if tz is not None:
            out = out.tz_localize(tz) if out.tzinfo is None else out.tz_convert(tz)
        elif out.tzinfo is not None:
            out = out.tz_localize(None)
    elif isinstance(x, date):
        out = pd.Timestamp(year=x.year, month=x.month, day=x.day, tz=tz)
        period = "day"
    elif isinstance(x, str):
        s = x.strip()
        for fmt in fmt_list:
            try:
                dt = datetime.strptime(s, fmt)
                out = pd.Timestamp(dt, tz=tz)
                period = _format_resolution(fmt)
                break
            except ValueError:
                continue

    if out is None:
        raise ValueError(
            f"Could not parse `{arg}` date {x!r}. "
            f"Use a Date, datetime, or a string in one of these formats: {fmt_list}."
        )

    if end_of_period and period is not None:
        if period == "day":
            out = out + pd.DateOffset(days=1) - pd.Timedelta(seconds=1)
        elif period == "month":
            out = out + pd.DateOffset(months=1) - pd.Timedelta(seconds=1)
        elif period == "year":
            out = out + pd.DateOffset(years=1) - pd.Timedelta(seconds=1)

    return out


def _find_time_interval(dates: pd.Series, return_seconds: bool = False) -> str | float:
    """Unit-safe port of ``openair:::find_time_interval`` supporting pandas 2 & 3."""
    s = pd.to_datetime(dates).dropna().sort_values().drop_duplicates()
    if len(s) < 2:
        return 1.0 if return_seconds else "1 sec"

    diffs = s.diff().dropna().dt.total_seconds().to_numpy(dtype=np.float64)
    diffs_rounded = np.round(diffs, 3)
    vals, counts = np.unique(diffs_rounded, return_counts=True)
    mode_seconds = float(vals[int(np.argmax(counts))])

    if return_seconds:
        return mode_seconds
    if abs(mode_seconds - 86400.0) < 10.0:
        return "1 day"
    if abs(mode_seconds - 3600.0) < 5.0:
        return "1 hour"
    if abs(mode_seconds - 60.0) < 1.0:
        return "1 min"
    days = mode_seconds / 86400.0
    if 28.0 <= days <= 31.0:
        return "1 month"
    if 365.0 <= days <= 366.0:
        return "1 year"
    return f"{mode_seconds:g} sec"


def _as_date_interval(interval: str) -> str:
    """Convert sub-day intervals to whole-day strings for ``Date`` columns, or abort."""
    m = re.match(r"^\s*([0-9.]+)?\s*(sec|min|hour)s?\s*$", interval, flags=re.IGNORECASE)
    if not m:
        return interval
    n = float(m.group(1)) if m.group(1) else 1.0
    unit = m.group(2).lower()
    mult = {"sec": 1.0, "min": 60.0, "hour": 3600.0}[unit]
    days = (n * mult) / 86400.0
    if days < 1.0 or not math.isclose(days, round(days), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"An interval of {interval!r} can't be used with a Date column. "
            "Intervals must be a whole number of days (e.g., '1 day', '2 days', '1 month')."
        )
    return f"{int(round(days))} days"


def _parse_interval_spec(interval: str) -> tuple[float, str]:
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)?\s*([A-Za-z]+)\s*$", interval)
    if not m:
        raise ValueError(f"Interval {interval!r} not recognised.")
    n = float(m.group(1)) if m.group(1) else 1.0
    raw_unit = m.group(2)
    unit = raw_unit.lower()
    if unit.endswith("s") and unit not in ("dstday",):
        unit = unit[:-1]
    if unit == "dstday":
        return n, "DSTday"
    if unit not in ("sec", "min", "hour", "day", "week", "month", "quarter", "year"):
        raise ValueError(f"Date unit {raw_unit!r} not recognised.")
    return n, unit


def _make_date_seq(
    start: pd.Timestamp,
    end: pd.Timestamp,
    interval: str,
    target_dtype: Any | None = None,
) -> pd.Series:
    """Generate a regular sequence from ``start`` to ``end`` matching R's ``seq.POSIXt``."""
    n, unit = _parse_interval_spec(interval)

    fixed_secs = {"sec": 1.0, "min": 60.0, "hour": 3600.0, "day": 86400.0, "week": 604800.0}
    if unit in fixed_secs:
        if start > end:
            idx = pd.DatetimeIndex([], tz=start.tz)
        else:
            step = pd.Timedelta(seconds=n * fixed_secs[unit])
            idx = pd.date_range(start=start, end=end, freq=step)
    else:
        n_int = int(round(n))
        pts: list[pd.Timestamp] = []
        i = 0
        while True:
            if unit == "DSTday":
                nxt = start + pd.DateOffset(days=i * n_int)
            elif unit == "month":
                nxt = start + pd.DateOffset(months=i * n_int)
            elif unit == "quarter":
                nxt = start + pd.DateOffset(months=3 * i * n_int)
            else:  # year
                nxt = start + pd.DateOffset(years=i * n_int)
            if nxt > end:
                break
            pts.append(nxt)
            i += 1
        idx = pd.DatetimeIndex(pts)

    s = pd.Series(idx)
    if target_dtype is not None:
        s = s.astype(target_dtype)
    return s


def datePad(
    mydata: pd.DataFrame,
    type: str | Sequence[str] | None = None,
    interval: str | None = None,
    start_date: Any = None,
    end_date: Any = None,
    fill: bool = False,
    print_int: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Port of ``openair::datePad`` — pad a time-series DataFrame to a regular interval."""
    norm_type = normalise_type(type)

    if len(mydata) < 2:
        return mydata.copy()

    is_date_only = _validate_date_column(mydata)
    df = mydata.copy()

    if is_date_only:
        df["date"] = pd.to_datetime(df["date"])
        tz_str: Any = None
    else:
        tz_str = df["date"].dt.tz

    native_interval = str(_find_time_interval(df["date"]))
    if interval is not None:
        target_interval = interval
        if print_int:
            print(f"Target interval (User): {target_interval}")
    else:
        target_interval = native_interval
        if print_int:
            print(f"Target interval (Auto): {target_interval}")

    if is_date_only:
        native_interval = _as_date_interval(native_interval)
        target_interval = _as_date_interval(target_interval)

    date_dtype = df["date"].dtype

    s_parsed: pd.Timestamp | None = None
    e_parsed: pd.Timestamp | None = None
    if start_date is not None:
        s_parsed = _parse_strict_datetime(start_date, formats=date_formats, tz=tz_str, arg="start_date")
        if is_date_only:
            s_parsed = s_parsed.normalize()
    if end_date is not None:
        e_parsed = _parse_strict_datetime(end_date, formats=date_formats, tz=tz_str, arg="end_date")
        if is_date_only:
            e_parsed = e_parsed.normalize()

    def process_group(grp: pd.DataFrame) -> pd.DataFrame:
        check_duplicate_rows(grp, norm_type, abort=True)

        s_dt = s_parsed if s_parsed is not None else grp["date"].min()
        e_dt = e_parsed if e_parsed is not None else grp["date"].max()

        if fill:
            native_seq = pd.DataFrame({"date": _make_date_seq(s_dt, e_dt, native_interval, date_dtype)})
            df_native = (
                pd.merge(native_seq, grp, on="date", how="outer")
                .sort_values("date", kind="mergesort")
                .reset_index(drop=True)
            )
            df_native["__block_id__"] = np.arange(1, len(df_native) + 1, dtype=np.int64)

            target_seq = pd.DataFrame({"date": _make_date_seq(s_dt, e_dt, target_interval, date_dtype)})
            df_exp = (
                pd.merge(target_seq, df_native[["date", "__block_id__"]], on="date", how="outer")
                .sort_values("date", kind="mergesort")
                .reset_index(drop=True)
            )
            df_exp["__block_id__"] = df_exp["__block_id__"].ffill()

            payload = df_native.drop(columns=["date"])
            df_out = pd.merge(df_exp, payload, on="__block_id__", how="left")
            df_out = df_out.drop(columns=["__block_id__"])
            return df_out

        target_seq = pd.DataFrame({"date": _make_date_seq(s_dt, e_dt, target_interval, date_dtype)})
        df_out = (
            pd.merge(target_seq, grp, on="date", how="outer")
            .sort_values("date", kind="mergesort")
            .reset_index(drop=True)
        )
        return df_out

    df = cutData(df, type=norm_type, **kwargs)
    out = map_type(df, type_cols=norm_type, fun=process_group)

    if is_date_only:
        out["date"] = out["date"].dt.date
    elif out["date"].dtype != date_dtype:
        out["date"] = out["date"].astype(date_dtype)

    return out.reset_index(drop=True)
