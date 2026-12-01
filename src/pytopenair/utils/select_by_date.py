"""Port of ``openair/R/selectByDate.R`` — date-based DataFrame subsetting."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import pandas as pd

from pytopenair.utils.date_pad import _parse_strict_datetime, _validate_date_column

_DEFAULT_SELECT_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y",
)

_MONTH_ABBR_TO_INT: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

# Python datetime.weekday(): Monday=0..Sunday=6
_WDAY_ABBR_TO_INT: dict[str, int] = {
    "mon": 0,
    "tue": 1,
    "wed": 2,
    "thu": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}


def _to_list(x: Any) -> list[Any]:
    if isinstance(x, (str, bytes)):
        return [x]
    if isinstance(x, Iterable):
        return list(x)
    return [x]


def _check_sbd_range(x: Any, valid: range, arg: str) -> None:
    if x is None:
        return
    vals = _to_list(x)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return
    valid_set = set(valid)
    bad = [v for v in vals if v not in valid_set]
    if bad:
        raise ValueError(
            f"`{arg}` must be between {valid.start} and {valid.stop - 1}, not {bad}."
        )


def selectByDate(
    mydata: pd.DataFrame,
    start: Any = None,
    end: Any = None,
    year: int | Iterable[int] | None = None,
    month: int | str | Iterable[int | str] | None = None,
    day: int | str | Iterable[int | str] | None = None,
    hour: int | Iterable[int] | None = None,
    format: str | Sequence[str] = _DEFAULT_SELECT_FORMATS,
) -> pd.DataFrame:
    """Port of ``openair::selectByDate`` — subset a DataFrame by date range and calendar fields."""
    is_date_only = _validate_date_column(mydata)

    _check_sbd_range(month, range(1, 13), "month")
    _check_sbd_range(hour, range(0, 24), "hour")
    _check_sbd_range(day, range(1, 32), "day")

    if hour is not None and is_date_only:
        raise ValueError(
            "`hour` can't be used when `mydata['date']` is a Date, as it has no time of day."
        )

    dt = pd.to_datetime(mydata["date"])
    data_tz = None if is_date_only else dt.dt.tz
    mask = pd.Series(True, index=mydata.index)

    if start is not None:
        start_dt = _parse_strict_datetime(start, formats=format, tz=data_tz, arg="start")
        mask &= dt >= start_dt

    if end is not None:
        end_dt = _parse_strict_datetime(end, formats=format, tz=data_tz, end_of_period=True, arg="end")
        mask &= dt <= end_dt

    if year is not None:
        years = [int(y) for y in _to_list(year)]
        mask &= dt.dt.year.isin(years)

    if month is not None:
        m_list = _to_list(month)
        if all(isinstance(m, str) for m in m_list):
            target_months: list[int] = []
            bad_m: list[str] = []
            for m in m_list:
                key = m.strip().lower()[:3]
                if key in _MONTH_ABBR_TO_INT:
                    target_months.append(_MONTH_ABBR_TO_INT[key])
                else:
                    bad_m.append(m)
            if bad_m:
                raise ValueError(f"Invalid `month` name(s): {bad_m}.")
        else:
            target_months = [int(m) for m in m_list]
        mask &= dt.dt.month.isin(target_months)

    if hour is not None:
        hours = [int(h) for h in _to_list(hour)]
        mask &= dt.dt.hour.isin(hours)

    if day is not None:
        d_list = _to_list(day)
        if all(isinstance(d, (int, float)) and not isinstance(d, bool) for d in d_list):
            mask &= dt.dt.day.isin([int(d) for d in d_list])
        else:
            target_wdays: list[int] = []
            bad_d: list[str] = []
            for d in d_list:
                dl = str(d).strip().lower()
                if dl == "weekday":
                    target_wdays.extend([0, 1, 2, 3, 4])
                elif dl == "weekend":
                    target_wdays.extend([5, 6])
                else:
                    key = dl[:3]
                    if key in _WDAY_ABBR_TO_INT:
                        target_wdays.append(_WDAY_ABBR_TO_INT[key])
                    else:
                        bad_d.append(str(d))
            if bad_d:
                raise ValueError(f"Invalid `day` name(s): {bad_d}.")
            mask &= dt.dt.day_of_week.isin(sorted(set(target_wdays)))

    return mydata.loc[mask].reset_index(drop=True)
