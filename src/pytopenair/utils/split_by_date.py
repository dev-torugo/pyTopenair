"""Port of ``openair/R/splitByDate.R`` — partition a DataFrame by split dates."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pytopenair.core.utilities import date_formats
from pytopenair.utils.date_pad import _parse_strict_datetime, _validate_date_column


def _sbd_labels(breaks: list[pd.Timestamp], right: bool) -> list[str]:
    """Generate ``splitByDate`` labels from split timestamps in the data's time zone."""
    if any(b.second != 0 for b in breaks):
        fmt = "%Y-%m-%d %H:%M:%S"
    elif any(b.hour != 0 or b.minute != 0 for b in breaks):
        fmt = "%Y-%m-%d %H:%M"
    else:
        fmt = "%Y-%m-%d"

    txt = [b.strftime(fmt) for b in breaks]
    if len(txt) == 1:
        return [f"before {txt[0]}", f"after {txt[0]}"]

    first = f"{'<=' if right else '<'} {txt[0]}"
    last = f"{'>' if right else '>='} {txt[-1]}"
    middle = [f"{txt[i]} to {txt[i + 1]}" for i in range(len(txt) - 1)]
    return [first, *middle, last]


def splitByDate(
    mydata: pd.DataFrame,
    dates: Any = "1/1/2003",
    labels: Sequence[str] | None = None,
    right: bool = True,
    name: str = "split.by",
    format: str | Sequence[str] = date_formats,
) -> pd.DataFrame:
    """Port of ``openair::splitByDate`` — partition a DataFrame into time segments."""
    is_date_only = _validate_date_column(mydata)

    if not isinstance(name, str) or name == "date":
        raise ValueError("`name` must be a single string other than 'date'.")

    if not isinstance(right, bool):
        raise TypeError(f"`right` must be True or False, not {type(right).__name__}.")

    if dates is None or isinstance(dates, (str, bytes, date, datetime, pd.Timestamp)):
        date_list = [dates]
    else:
        date_list = list(dates)

    if len(date_list) == 0:
        raise ValueError("`dates` must contain at least one date.")

    labels_list: list[str] | None = None
    if labels is not None:
        labels_list = [labels] if isinstance(labels, str) else list(labels)
        if len(date_list) != len(labels_list) - 1:
            raise ValueError(
                f"There is a mismatch between the number of `dates` ({len(date_list)}) "
                f"and `labels` ({len(labels_list)}). `labels` should be one longer than `dates`."
            )
        if len(set(labels_list)) != len(labels_list):
            raise ValueError("`labels` must be unique.")

    dt = pd.to_datetime(mydata["date"])
    if is_date_only:
        data_tz: Any = "UTC"
        dt = dt.dt.tz_localize("UTC")
    else:
        data_tz = dt.dt.tz

    breaks = [
        _parse_strict_datetime(d, formats=format, tz=data_tz, arg="dates")
        for d in date_list
    ]

    for i in range(len(breaks) - 1):
        if breaks[i] >= breaks[i + 1]:
            raise ValueError("`dates` must be unique and in increasing order.")

    if labels_list is None:
        labels_list = _sbd_labels(breaks, right=right)

    breaks_ns = pd.DatetimeIndex(breaks).as_unit("ns").asi8
    valid_mask = dt.notna().to_numpy()
    codes = np.full(len(mydata), -1, dtype=np.int64)

    if np.any(valid_mask):
        valid_ns = pd.DatetimeIndex(dt[valid_mask]).as_unit("ns").asi8
        side = "left" if right else "right"
        codes[valid_mask] = np.searchsorted(breaks_ns, valid_ns, side=side)

    out = mydata.copy()
    out[name] = pd.Categorical.from_codes(codes, categories=labels_list, ordered=True)
    return out
