"""Port of ``openair/R/rollingMean.R`` and ``openair/R/rollingQuantile.R``."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from pytopenair.core.kernels import rolling_average_cpp
from pytopenair.core.utilities import (
    check_duplicate_rows,
    check_numeric,
    map_type,
    normalise_type,
)
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.date_pad import datePad

_VALID_ALIGN = ("centre", "center", "left", "right")

__all__ = ["rollingMean", "rollingQuantile"]


def _normalise_align(align: str) -> str:
    if not isinstance(align, str) or align not in _VALID_ALIGN:
        raise ValueError(
            f"`align` must be one of {_VALID_ALIGN}, got {align!r}."
        )
    return "centre" if align == "center" else align


def _validate_data_thresh(data_thresh: float) -> float:
    if data_thresh < 0 or data_thresh > 100:
        raise ValueError(
            f"`data_thresh` must be between 0 and 100, got {data_thresh!r}."
        )
    return float(data_thresh)


def _run_rolling(
    mydata: pd.DataFrame,
    pollutant: str,
    width: int,
    type_arg: str | Sequence[str] | None,
    date_pad: bool,
    calc_fn: Callable[[pd.DataFrame], dict[str, np.ndarray]],
    cut_kwargs: dict[str, Any],
) -> pd.DataFrame:
    norm_type = normalise_type(type_arg)
    df = check_numeric(mydata, vars_=[pollutant])
    df = cutData(df, type=norm_type, **cut_kwargs)
    check_duplicate_rows(df, norm_type, abort=True)

    eff_width = max(1, int(width))

    def _apply(grp: pd.DataFrame) -> pd.DataFrame:
        orig_dates = grp["date"]
        work = datePad(grp) if date_pad else grp.copy()

        if eff_width > len(work):
            return work

        new_cols = calc_fn(work)
        for col_name, values in new_cols.items():
            work[col_name] = values

        if len(orig_dates) != len(work):
            work = work[work["date"].isin(orig_dates)].copy()
        return work

    out = map_type(df, type_cols=norm_type, fun=_apply)
    return out.reset_index(drop=True)


def rollingMean(
    mydata: pd.DataFrame,
    pollutant: str = "o3",
    width: int = 8,
    type: str | Sequence[str] | None = None,
    data_thresh: float = 75,
    align: str = "centre",
    new_name: str | None = None,
    date_pad: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Calculate rolling mean pollutant values.

    Port of ``openair::rollingMean``.
    """
    align_norm = _normalise_align(align)
    thresh = _validate_data_thresh(data_thresh)

    width_int = int(width)
    target_name = f"rolling{width_int}{pollutant}" if new_name is None else new_name
    eff_width = max(1, width_int)
    thresh_scaled = thresh / 100.0

    def _calc(work: pd.DataFrame) -> dict[str, np.ndarray]:
        arr = work[pollutant].to_numpy(dtype=np.float64, na_value=np.nan)
        res = rolling_average_cpp(arr, eff_width, align_norm, thresh_scaled)
        return {
            target_name: np.asarray(res["values"], dtype=np.float64),
            f"n_{pollutant}": np.asarray(res["counts"], dtype=np.int64),
        }

    return _run_rolling(
        mydata=mydata,
        pollutant=pollutant,
        width=eff_width,
        type_arg=type,
        date_pad=date_pad,
        calc_fn=_calc,
        cut_kwargs=kwargs,
    )


def _normalise_probs(probs: float | Sequence[float]) -> list[float]:
    if isinstance(probs, (bool, str)):
        raise ValueError("`probs` must be numeric between 0 and 1.")
    if np.isscalar(probs):
        probs_list = [float(probs)]
    else:
        probs_list = [float(p) for p in probs]
    if not probs_list or any(np.isnan(p) or p < 0.0 or p > 1.0 for p in probs_list):
        raise ValueError("`probs` must be between 0 and 1.")
    return probs_list


def _normalise_quantile_names(
    new_name: str | Sequence[str] | None,
    pollutant: str,
    probs_list: list[float],
) -> list[str]:
    if new_name is None:
        return [f"q_{pollutant}_{p:g}" for p in probs_list]

    if isinstance(new_name, str):
        names = [new_name]
    elif isinstance(new_name, Sequence):
        names = list(new_name)
    else:
        raise ValueError(
            "`new_name` must be a character vector of unique names, one for each value of `probs`."
        )

    if (
        len(names) != len(probs_list)
        or any(not isinstance(n, str) or n == "" for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(
            f"`new_name` must be a character vector of unique names, one for each value of `probs` "
            f"(`probs` has length {len(probs_list)})."
        )
    return names


def rollingQuantile(
    mydata: pd.DataFrame,
    pollutant: str = "o3",
    width: int = 8,
    type: str | Sequence[str] | None = None,
    data_thresh: float = 75,
    align: str = "centre",
    probs: float | Sequence[float] = 0.5,
    new_name: str | Sequence[str] | None = None,
    date_pad: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Calculate rolling quantile pollutant values.

    Port of ``openair::rollingQuantile``.
    """
    align_norm = _normalise_align(align)
    thresh = _validate_data_thresh(data_thresh)
    probs_list = _normalise_probs(probs)
    target_names = _normalise_quantile_names(new_name, pollutant, probs_list)

    eff_width = max(1, int(width))
    thresh_scaled = thresh / 100.0

    def _calc(work: pd.DataFrame) -> dict[str, np.ndarray]:
        arr = work[pollutant].to_numpy(dtype=np.float64, na_value=np.nan)
        res = rolling_average_cpp(
            arr,
            eff_width,
            align_norm,
            thresh_scaled,
            statistic="quantile",
            probs=probs_list,
        )
        q_mat = np.asarray(res["quantiles"], dtype=np.float64)
        out: dict[str, np.ndarray] = {}
        for idx, col_name in enumerate(target_names):
            out[col_name] = q_mat[:, idx]
        out[f"n_{pollutant}"] = np.asarray(res["counts"], dtype=np.int64)
        return out

    return _run_rolling(
        mydata=mydata,
        pollutant=pollutant,
        width=eff_width,
        type_arg=type,
        date_pad=date_pad,
        calc_fn=_calc,
        cut_kwargs=kwargs,
    )
