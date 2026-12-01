"""Ports of ``openair/R/GaussianSmooth.R``, ``WhittakerSmooth.R``, and ``kzFilter.R``."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence
import warnings

import numpy as np
import pandas as pd

from pytopenair.core.kernels import (
    kz_cpp,
    kza_cpp,
    rolling_gaussian_cpp,
    whittaker_baseline,
    whittaker_smooth,
)
from pytopenair.core.utilities import (
    check_duplicate_rows,
    check_numeric,
    map_type,
    normalise_type,
)
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.date_pad import datePad

_DEFAULT_COMP_NAMES = (
    "sub_day",
    "diurnal",
    "synoptic",
    "intermediate",
    "seasonal",
    "trend",
)

__all__ = [
    "GaussianSmooth",
    "WhittakerSmooth",
    "kzFilter",
    "kzaFilter",
]


def _as_str_list(val: str | Sequence[str]) -> list[str]:
    return [val] if isinstance(val, str) else list(val)


def _resolve_smooth_names(
    new_name: str | Sequence[str] | None,
    pollutants: list[str],
) -> list[str]:
    names = _as_str_list(new_name) if new_name is not None else None
    if names is None or len(names) != len(pollutants):
        if names is not None and len(pollutants) > 1:
            warnings.warn(
                "Length of `new_name` does not match length of `pollutant`. Using generated names.",
                UserWarning,
                stacklevel=3,
            )
        return [f"smooth_{p}" for p in pollutants]
    return names


def GaussianSmooth(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "o3",
    sigma: float = 24,
    type: str | Sequence[str] | None = None,
    data_thresh: float = 0,
    new_name: str | Sequence[str] | None = None,
    date_pad: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Calculate rolling Gaussian smooth of pollutant values.

    Port of ``openair::GaussianSmooth``.
    """
    norm_type = normalise_type(type)
    if data_thresh < 0 or data_thresh > 100:
        raise ValueError(
            f"`data_thresh` must be between 0 and 100, got {data_thresh!r}."
        )

    pollutants = _as_str_list(pollutant)
    df = check_numeric(mydata, vars_=pollutants)
    target_names = _resolve_smooth_names(new_name, pollutants)

    df = cutData(df, type=norm_type, **kwargs)
    check_duplicate_rows(df, norm_type, abort=True)

    dt_scaled = float(data_thresh) / 100.0
    sigma_val = float(sigma)

    def _calc(grp: pd.DataFrame) -> pd.DataFrame:
        orig_dates = grp["date"]
        work = datePad(grp) if date_pad else grp.copy()

        for curr_poll, curr_name in zip(pollutants, target_names):
            arr = work[curr_poll].to_numpy(dtype=np.float64, na_value=np.nan)
            res = rolling_gaussian_cpp(arr, sigma_val, dt_scaled)
            work[curr_name] = np.asarray(res["values"], dtype=np.float64)
            work[f"n_{curr_poll}"] = np.asarray(res["counts"], dtype=np.int64)

        if len(orig_dates) != len(work):
            work = work[work["date"].isin(orig_dates)].copy()
        return work

    out = map_type(df, type_cols=norm_type, fun=_calc)
    return out.reset_index(drop=True)


def _normalise_p_arg(
    p: float | Sequence[float] | None,
    n_pollutants: int,
    new_name: str | Sequence[str] | None,
) -> list[float] | None:
    if p is None:
        return None
    if isinstance(p, (bool, str)):
        raise ValueError("`p` must be numeric in [0, 1].")
    if np.isscalar(p):
        p_list = [float(p)]
    else:
        raw = list(p)
        if any(isinstance(v, (bool, str)) for v in raw):
            raise ValueError("`p` must be numeric in [0, 1].")
        p_list = [float(v) for v in raw]

    if not p_list or any(math.isnan(v) or v < 0.0 or v > 1.0 for v in p_list):
        raise ValueError("`p` values must be between 0 and 1.")
    if len(p_list) not in (1, n_pollutants):
        raise ValueError("`p` must be length 1 or the same length as `pollutant`.")
    if new_name is not None:
        warnings.warn(
            "`new_name` is ignored when `p` is provided; baseline/corrected names "
            "will be generated from pollutant names.",
            UserWarning,
            stacklevel=3,
        )
    return p_list


def WhittakerSmooth(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "o3",
    lambda_: float | None = 24,
    d: int = 2,
    type: str | Sequence[str] | None = None,
    new_name: str | Sequence[str] | None = None,
    date_pad: bool = False,
    p: float | Sequence[float] | None = None,
    lam: float | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Calculate Whittaker-Eilers smoothing, interpolation, and ALS baseline.

    Port of ``openair::WhittakerSmooth``. Accepts ``lambda_`` (matching R's
    ``lambda``), ``lam``, or ``**{"lambda": ...}``; passing ``None`` or ``NaN``
    selects ``lambda`` via GCV when ``p is None``.
    """
    if lam is not None:
        lam_input: float | None = lam
    elif "lambda" in kwargs:
        lam_input = kwargs.pop("lambda")
    else:
        lam_input = lambda_

    norm_type = normalise_type(type)
    pollutants = _as_str_list(pollutant)
    df = check_numeric(mydata, vars_=pollutants)

    p_list = _normalise_p_arg(p, len(pollutants), new_name)
    target_names = _resolve_smooth_names(new_name, pollutants) if p_list is None else []

    df = cutData(df, type=norm_type, **kwargs)
    check_duplicate_rows(df, norm_type, abort=True)

    # Replace Inf/-Inf with NaN across numeric columns to match R !is.finite(x) -> NA
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            arr = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
            if np.isinf(arr).any():
                arr = arr.copy()
                arr[np.isinf(arr)] = np.nan
                df[col] = arr

    is_gcv = lam_input is None or (isinstance(lam_input, float) and math.isnan(lam_input))
    if p_list is not None and is_gcv:
        raise ValueError("`lambda_` must be a finite number when `p` is provided.")
    lam_val = -1.0 if is_gcv else float(lam_input)
    d_int = int(d)

    def _calc(grp: pd.DataFrame) -> pd.DataFrame:
        orig_dates = grp["date"]
        work = datePad(grp) if date_pad else grp.copy()

        for idx, curr_poll in enumerate(pollutants):
            y = work[curr_poll].to_numpy(dtype=np.float64, na_value=np.nan)

            if p_list is None:
                res = whittaker_smooth(y, lam=lam_val, d=d_int)
                if "error" in res:
                    warnings.warn(str(res["error"]), UserWarning, stacklevel=2)
                    work[target_names[idx]] = np.full(len(y), np.nan, dtype=np.float64)
                else:
                    work[target_names[idx]] = np.asarray(res["smoothed"], dtype=np.float64)
            else:
                p_val = p_list[0] if len(p_list) == 1 else p_list[idx]
                valid_idx = np.flatnonzero(~np.isnan(y))
                base_name = f"{curr_poll}_baseline"
                corr_name = f"{curr_poll}_increment"

                n_full = len(y)
                baseline_full = np.full(n_full, np.nan, dtype=np.float64)
                increment_full = np.full(n_full, np.nan, dtype=np.float64)

                if len(valid_idx) > 0:
                    i_start = int(valid_idx[0])
                    i_end = int(valid_idx[-1]) + 1
                    y_trimmed = y[i_start:i_end]
                    out_bl = whittaker_baseline(
                        y_trimmed, lam=lam_val, d=d_int, p=p_val
                    )
                    baseline_full[i_start:i_end] = np.asarray(
                        out_bl["baseline"], dtype=np.float64
                    )
                    increment_full[i_start:i_end] = np.asarray(
                        out_bl["corrected"], dtype=np.float64
                    )

                work[base_name] = baseline_full
                work[corr_name] = increment_full

        if len(orig_dates) != len(work):
            work = work[work["date"].isin(orig_dates)].copy()
        return work

    out = map_type(df, type_cols=norm_type, fun=_calc)
    return out.reset_index(drop=True)


def _normalise_m_and_k(
    m: int | Sequence[int],
    k: int | Sequence[int] | None,
    min_m: int | None,
) -> tuple[list[int], list[int]]:
    m_list = [int(m)] if isinstance(m, (int, np.integer)) else [int(v) for v in m]
    if min_m is not None and any(v < min_m for v in m_list):
        raise ValueError(f"All values of `m` must be at least {min_m}.")

    if k is None:
        k_list = [3 if v == 8761 else 5 for v in m_list]
    elif isinstance(k, (int, np.integer)):
        k_list = [int(k)] * len(m_list)
    else:
        k_list = [int(v) for v in k]

    if len(k_list) != len(m_list):
        raise ValueError(
            f"`k` must have length 1 or {len(m_list)} (the length of `m`), not {len(k_list)}."
        )
    if any(v < 1 for v in k_list):
        raise ValueError("All values of `k` must be at least 1.")
    return m_list, k_list


def _kz_decompose(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str],
    m: int | Sequence[int],
    k: int | Sequence[int] | None,
    data_thresh: float,
    type_arg: str | Sequence[str] | None,
    components: bool,
    comp_names: Sequence[str],
    to_narrow: bool,
    prefix: str,
    min_m: int | None,
    kernel_fn: Callable[[np.ndarray, int, int], np.ndarray],
    cut_kwargs: dict[str, Any],
) -> pd.DataFrame:
    norm_type = normalise_type(type_arg)
    m_list, k_list = _normalise_m_and_k(m, k, min_m=min_m)

    pollutants = _as_str_list(pollutant)
    df = check_numeric(mydata, vars_=pollutants)
    multi_poll = len(pollutants) > 1

    comp_list = _as_str_list(comp_names) if isinstance(comp_names, str) else list(comp_names)
    n_comp = len(m_list) + 1
    if len(comp_list) != n_comp:
        warnings.warn(
            f"`comp_names` has length {len(comp_list)} but {n_comp} components will be "
            "produced. Using numbered names.",
            UserWarning,
            stacklevel=3,
        )
        comp_list = [f"comp_{i}" for i in range(1, n_comp + 1)]

    df = cutData(df, type=norm_type, **cut_kwargs)
    check_duplicate_rows(df, norm_type, abort=True)

    def _calc(grp: pd.DataFrame) -> pd.DataFrame:
        work = grp.copy()
        for p_col in pollutants:
            arr = work[p_col].to_numpy(dtype=np.float64, na_value=np.nan)
            filt_cols: list[str] = []
            for m_val, k_val in zip(m_list, k_list):
                col_name = f"{prefix}_{m_val}_{p_col}" if multi_poll else f"{prefix}_{m_val}"
                work[col_name] = kernel_fn(arr, m_val, k_val)
                filt_cols.append(col_name)

            if components:
                n = len(m_list)
                for j in range(n + 1):
                    comp_name = f"{comp_list[j]}_{p_col}" if multi_poll else comp_list[j]
                    if j == 0:
                        work[comp_name] = arr - work[filt_cols[0]].to_numpy(dtype=np.float64)
                    elif j < n:
                        work[comp_name] = (
                            work[filt_cols[j - 1]].to_numpy(dtype=np.float64)
                            - work[filt_cols[j]].to_numpy(dtype=np.float64)
                        )
                    else:
                        work[comp_name] = work[filt_cols[n - 1]].to_numpy(dtype=np.float64)
        return work

    out = map_type(df, type_cols=norm_type, fun=_calc).reset_index(drop=True)

    if to_narrow and components:
        actual_comp_cols = (
            [f"{c}_{p_col}" for p_col in pollutants for c in comp_list]
            if multi_poll
            else comp_list
        )
        drop_pattern = re.compile(rf"^{re.escape(prefix)}_\d+")
        keep_cols = [
            c
            for c in out.columns
            if not drop_pattern.match(c) and c not in actual_comp_cols
        ]
        # Preserve tidyr::pivot_longer row-major ordering (row 0 across components, etc.)
        out = out[keep_cols + actual_comp_cols].copy()
        out["__row_id__"] = np.arange(len(out), dtype=np.int64)
        melted = out.melt(
            id_vars=[*keep_cols, "__row_id__"],
            value_vars=actual_comp_cols,
            var_name="component",
            value_name="value",
        )
        melted["component"] = pd.Categorical(
            melted["component"], categories=actual_comp_cols, ordered=False
        )
        melted = melted.sort_values(
            ["__row_id__", "component"], kind="mergesort"
        ).drop(columns=["__row_id__"])
        return melted.reset_index(drop=True)

    return out


def kzFilter(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "o3",
    m: int | Sequence[int] = (3, 13, 107, 721, 8761),
    k: int | Sequence[int] | None = None,
    data_thresh: float = 0.25,
    type: str | Sequence[str] | None = None,
    components: bool = True,
    comp_names: Sequence[str] = _DEFAULT_COMP_NAMES,
    to_narrow: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Apply a Kolmogorov-Zurbenko (KZ) low-pass filter and optional decomposition.

    Port of ``openair::kzFilter``.
    """
    dt = float(data_thresh)
    return _kz_decompose(
        mydata=mydata,
        pollutant=pollutant,
        m=m,
        k=k,
        data_thresh=dt,
        type_arg=type,
        components=components,
        comp_names=comp_names,
        to_narrow=to_narrow,
        prefix="kz",
        min_m=3,
        kernel_fn=lambda arr, mv, kv: kz_cpp(arr, mv, kv, dt),
        cut_kwargs=kwargs,
    )


def kzaFilter(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "o3",
    m: int | Sequence[int] = (3, 13, 107, 721, 8761),
    k: int | Sequence[int] | None = None,
    sensitivity: float = 1.0,
    data_thresh: float = 0.5,
    type: str | Sequence[str] | None = None,
    components: bool = True,
    comp_names: Sequence[str] = _DEFAULT_COMP_NAMES,
    to_narrow: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Apply an adaptive Kolmogorov-Zurbenko (KZA) filter and optional decomposition.

    Port of ``openair::kzaFilter``.
    """
    dt = float(data_thresh)
    sens = float(sensitivity)
    return _kz_decompose(
        mydata=mydata,
        pollutant=pollutant,
        m=m,
        k=k,
        data_thresh=dt,
        type_arg=type,
        components=components,
        comp_names=comp_names,
        to_narrow=to_narrow,
        prefix="kza",
        min_m=None,
        kernel_fn=lambda arr, mv, kv: kza_cpp(arr, mv, kv, sens, dt),
        cut_kwargs=kwargs,
    )
