"""Port of ``openair/R/selectRunning.R`` — extract or flag contiguous threshold runs."""

from __future__ import annotations

import operator
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from pytopenair.core.utilities import (
    check_duplicate_rows,
    check_numeric,
    check_prep,
    map_type,
    normalise_type,
)
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.date_pad import datePad

_CRITERIA: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
_VALID_MODES = ("flag", "filter")


def _compute_run_flags(
    vals: pd.Series,
    criterion: str,
    threshold: float,
    run_len: int,
) -> np.ndarray:
    arr = vals.to_numpy(dtype=np.float64)
    is_na = np.isnan(arr)
    cond = _CRITERIA[criterion](arr, float(threshold))
    state = np.where(is_na, -1, np.where(cond, 1, 0))
    if len(state) == 0:
        return np.empty(0, dtype=bool)
    run_change = np.empty(len(state), dtype=bool)
    run_change[0] = True
    run_change[1:] = state[1:] != state[:-1]
    run_id = np.cumsum(run_change)
    _, inv, counts = np.unique(run_id, return_inverse=True, return_counts=True)
    lengths = counts[inv]
    return (state == 1) & (lengths >= int(run_len))


def selectRunning(
    mydata: pd.DataFrame,
    pollutant: str = "nox",
    criterion: str = ">",
    run_len: int = 5,
    threshold: float = 500.0,
    type: str | Sequence[str] | None = None,
    name: str = "criterion",
    result: Sequence[str] = ("yes", "no"),
    mode: str = "flag",
    **kwargs: Any,
) -> pd.DataFrame:
    """Port of ``openair::selectRunning`` — flag or filter contiguous runs meeting a threshold."""
    norm_type = normalise_type(type)

    if mode not in _VALID_MODES:
        raise ValueError(f"`mode` must be one of {_VALID_MODES}, got {mode!r}.")
    if criterion not in _CRITERIA:
        raise ValueError(
            f"`criterion` must be one of {tuple(_CRITERIA)}, got {criterion!r}."
        )
    if len(result) != 2:
        raise ValueError("`result` must have length 2.")

    df = cutData(mydata, type=norm_type, **kwargs)
    check_duplicate_rows(df, norm_type, abort=True)

    padded = map_type(
        df,
        type_cols=norm_type,
        fun=lambda grp: datePad(grp, type=None),
    )

    vars_needed = list(dict.fromkeys(["date", *padded.columns]))
    thedata = check_prep(padded, vars_=vars_needed, type_arg=norm_type)
    thedata = check_numeric(thedata, vars_=[pollutant])

    if norm_type:
        flag_parts: list[pd.DataFrame] = []
        for keys, grp in thedata.groupby(norm_type, observed=True, sort=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            part = grp[["date", *norm_type]].copy()
            part["__flag__"] = _compute_run_flags(grp[pollutant], criterion, threshold, run_len)
            flag_parts.append(part)
        flags_df = pd.concat(flag_parts, ignore_index=True) if flag_parts else pd.DataFrame(columns=["date", *norm_type, "__flag__"])
    else:
        flags_df = pd.DataFrame(
            {
                "date": thedata["date"],
                "__flag__": _compute_run_flags(thedata[pollutant], criterion, threshold, run_len),
            }
        )

    join_cols = ["date", *(norm_type or [])]
    merged = pd.merge(padded, flags_df, on=join_cols, how="left")
    merged["__flag__"] = merged["__flag__"].fillna(False).astype(bool)

    if mode == "filter":
        return merged.loc[merged["__flag__"]].drop(columns=["__flag__"]).reset_index(drop=True)

    out = merged.drop(columns=["__flag__"])
    out[name] = np.where(merged["__flag__"], result[0], result[1])
    return out.reset_index(drop=True)
