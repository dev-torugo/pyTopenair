"""Shared internal constants, validation helpers, date utilities, and ``check_prep``."""

from __future__ import annotations

from datetime import datetime, timedelta
import math
import re
from typing import Any, Callable, Iterable, Sequence
import warnings

import numpy as np
import pandas as pd


date_types: tuple[str, ...] = (
    "year",
    "hour",
    "weekday",
    "weekend",
    "week",
    "dst",
    "gmtbst",
    "bstgmt",
    "month",
    "monthyear",
    "yearmonth",
    "season",
    "seasonyear",
    "yearseason",
    "quarter",
    "quarteryear",
    "yearquarter",
    "daylight",
)

date_formats: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y",
)


def normalise_type(type_arg: str | Sequence[str] | None) -> list[str] | None:
    """Normalise ``type`` so ``'default'`` or ``None`` maps to ``None``."""
    if type_arg is None:
        return None
    items = [type_arg] if isinstance(type_arg, str) else list(type_arg)
    out = [t for t in items if t != "default"]
    return out if out else None


def check_type(type_arg: list[str] | None, max_types: int = 2) -> list[str] | None:
    if type_arg is not None and len(type_arg) > max_types:
        raise ValueError(f"`type` can have at most {max_types} value(s), not {len(type_arg)}: {type_arg}")
    return type_arg


def check_numeric(mydata: pd.DataFrame, vars_: Sequence[str]) -> pd.DataFrame:
    """Check variables are present and numeric, coercing if cleanly possible."""
    missing_vars = [v for v in vars_ if v not in mydata.columns]
    if missing_vars:
        raise KeyError(f"Can't find the variable(s) {missing_vars} in `mydata`.")

    df = mydata.copy()
    for var in vars_:
        s = df[var]
        if pd.api.types.is_numeric_dtype(s):
            continue
        s_num = pd.to_numeric(s, errors="coerce")
        failed = s_num.isna() & s.notna()
        if failed.any():
            bad_vals = s[failed].astype(str).unique()[:3].tolist()
            raise TypeError(
                f"{var!r} must be numeric, not {s.dtype}. Values such as {bad_vals} could not be converted."
            )
        warnings.warn(f"Converted {var!r} from {s.dtype} to numeric.", UserWarning, stacklevel=2)
        df[var] = s_num.astype("float64")
    return df


def check_has_data(mydata: pd.DataFrame, vars_: Sequence[str]) -> pd.DataFrame:
    if len(mydata) == 0:
        raise ValueError("`mydata` has no rows, so there is nothing to plot.")
    all_missing = [v for v in vars_ if mydata[v].isna().all()]
    if all_missing:
        raise ValueError(f"{all_missing} contain(s) only missing values, so there is nothing to plot.")
    return mydata


def check_duplicate_rows(mydata: pd.DataFrame, type_cols: Sequence[str] | None = None, abort: bool = False) -> None:
    cols = ["date"] + (list(type_cols) if type_cols else [])
    if mydata.duplicated(subset=cols).any():
        msg = (
            "Duplicate dates detected in `mydata['date']`. "
            "Are there multiple sites in `mydata`? Use the `type` argument to condition them separately."
        )
        if abort:
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)


def _is_datetime_series(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def check_prep(
    mydata: pd.DataFrame,
    vars_: Sequence[str],
    type_arg: str | Sequence[str] | None = None,
    remove_calms: bool = False,
    remove_negative_ws: bool = True,
    ws: str = "ws",
    wd: str = "wd",
    require_data: bool = False,
) -> pd.DataFrame:
    """Port of ``R/check_prep.R::check_prep``."""
    type_list = normalise_type(type_arg) or []
    data_vars = [v for v in vars_ if v != "date"]

    conds = set(["default", *date_types])
    all_vars = set(mydata.columns) | conds
    req_names = list(vars_) + type_list
    missing = [v for v in req_names if v not in all_vars]
    if missing:
        raise KeyError(f"Can't find the variable(s): {missing}.")

    keep_cols = list(dict.fromkeys(list(vars_) + [t for t in type_list if t in mydata.columns]))
    df = mydata[keep_cols].copy()

    if "site" in df.columns:
        df = df[df["site"].notna()].copy()

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            arr = df[col].to_numpy(dtype=np.float64, copy=True)
            arr[np.isinf(arr)] = np.nan
            df[col] = arr

    if remove_negative_ws and ws in df.columns and pd.api.types.is_numeric_dtype(df[ws]):
        if (df[ws] < 0).any():
            warnings.warn("Wind speed < 0; removing negative data", UserWarning, stacklevel=2)
            df.loc[df[ws] < 0, ws] = np.nan

    if wd in df.columns and pd.api.types.is_numeric_dtype(df[wd]):
        bad_wd = (df[wd] < 0) | (df[wd] > 360)
        if bad_wd.any():
            warnings.warn("Wind direction < 0 or > 360; removing these data.", UserWarning, stacklevel=2)
            df.loc[bad_wd, wd] = np.nan

        if remove_calms:
            if ws in df.columns:
                calm = df[ws] == 0
                df.loc[calm, wd] = np.nan
                df.loc[calm, ws] = np.nan
            df[wd] = 10.0 * np.ceil(df[wd] / 10.0 - 0.5)

        df.loc[df[wd] == 0, wd] = 360.0

    if "date" in df.columns:
        if not _is_datetime_series(df["date"]):
            raise TypeError(f"`mydata['date']` must be datetime64, not {df['date'].dtype}.")
        df = df.sort_values("date", kind="mergesort")
        cols = ["date"] + [c for c in df.columns if c != "date"]
        df = df[cols]
        n_na = int(df["date"].isna().sum())
        if n_na > 0:
            df = df[df["date"].notna()].copy()
            warnings.warn(f"Missing dates detected, removing {n_na} lines.", UserWarning, stacklevel=2)

    if require_data:
        check_has_data(df, data_vars)

    return df.reset_index(drop=True)


def find_time_interval(dates: pd.Series | Sequence[pd.Timestamp], return_seconds: bool = False) -> str | float:
    s = pd.to_datetime(pd.Series(dates)).dropna().sort_values().drop_duplicates()
    if len(s) < 2:
        return 1.0 if return_seconds else "1 sec"

    diffs = np.diff(s.astype("int64").to_numpy()) / 1e9
    diffs_rounded = np.round(diffs, 3)
    vals, counts = np.unique(diffs_rounded, return_counts=True)
    mode_seconds = float(vals[int(np.argmax(counts))])

    if return_seconds:
        return mode_seconds
    if abs(mode_seconds - 86400) < 10:
        return "1 day"
    if abs(mode_seconds - 3600) < 5:
        return "1 hour"
    if abs(mode_seconds - 60) < 1:
        return "1 min"
    days = mode_seconds / 86400.0
    if 28 <= days <= 31:
        return "1 month"
    if 365 <= days <= 366:
        return "1 year"
    return f"{mode_seconds:g} sec"


def _format_resolution(fmt: str) -> str | None:
    cleaned = fmt.replace("%%", "")
    if re.search(r"%O?[HIMSTRXcpkl]", cleaned):
        return None
    if re.search(r"%O?[dejDFx]", cleaned):
        return "day"
    if re.search(r"%O?[mbBh]", cleaned):
        return "month"
    return "year"


def as_strict_datetime(
    x: Any,
    formats: Sequence[str] = date_formats,
    tz: str | None = "GMT",
    end_of_period: bool = False,
    arg: str = "date",
) -> pd.Timestamp:
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        raise ValueError(f"`{arg}` must be a single valid date, not missing.")

    period: str | None = None
    out: pd.Timestamp | None = None

    if isinstance(x, pd.Timestamp):
        out = x
        if out.tzinfo is None and tz is not None:
            out = out.tz_localize(tz)
    elif isinstance(x, datetime):
        out = pd.Timestamp(x)
        if out.tzinfo is None and tz is not None:
            out = out.tz_localize(tz)
    elif hasattr(x, "year") and hasattr(x, "month") and hasattr(x, "day"):
        out = pd.Timestamp(year=x.year, month=x.month, day=x.day, tz=tz)
        period = "day"
    elif isinstance(x, str):
        s = x.strip()
        for fmt in formats:
            try:
                dt = datetime.strptime(s, fmt)
                out = pd.Timestamp(dt, tz=tz)
                period = _format_resolution(fmt)
                break
            except ValueError:
                continue

    if out is None:
        raise ValueError(f"Could not parse `{arg}` date {x!r} using formats {list(formats)}.")

    if end_of_period and period is not None:
        if period == "day":
            out = out + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        elif period == "month":
            out = out + pd.DateOffset(months=1) - pd.Timedelta(seconds=1)
        elif period == "year":
            out = out + pd.DateOffset(years=1) - pd.Timedelta(seconds=1)

    return out


def map_type(
    mydata: pd.DataFrame,
    type_cols: Sequence[str] | None,
    fun: Callable[[pd.DataFrame], Any],
    row_bind: bool = True,
) -> Any:
    """Split ``mydata`` by ``type_cols``, apply ``fun``, and re-attach ``type_cols``."""
    if not type_cols:
        out = fun(mydata)
        return out if row_bind else [out]

    type_list = list(type_cols)
    results_list: list[Any] = []

    for keys, grp in mydata.groupby(type_list, observed=True, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        out = fun(grp.copy())
        if isinstance(out, pd.DataFrame):
            for col, val in zip(type_list, keys):
                out[col] = val
        results_list.append(out)

    if row_bind:
        if not results_list:
            return pd.DataFrame()
        combined = pd.concat(results_list, ignore_index=True)
        front = [c for c in type_list if c in combined.columns]
        rest = [c for c in combined.columns if c not in front]
        return combined[front + rest]
    return results_list


def round_any(x: np.ndarray | float, accuracy: float, f: Callable = np.round) -> np.ndarray | float:
    return f(np.asarray(x) / accuracy) * accuracy


def pad_string(y: Sequence[Any], n: int | None = None) -> list[str]:
    strs = [str(v) for v in y]
    width = max(len(s) for s in strs) if n is None else n
    return [s.zfill(width) for s in strs]


def check_key_position(key_position: str = "right", key: bool | None = None) -> str:
    if key is not None:
        warnings.warn(
            "The `key` argument is deprecated. Use `key_position='none'` to remove a legend.",
            UserWarning,
            stacklevel=2,
        )
        if key is False:
            key_position = "none"
    valid = {"top", "bottom", "left", "right", "none"}
    if key_position not in valid:
        raise ValueError(f"`key_position` must be one of {sorted(valid)}, got {key_position!r}.")
    return key_position
