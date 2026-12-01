"""Port of ``openair/R/bootMeans.R`` — interval binning and bootstrap CI in the mean."""

from __future__ import annotations

from datetime import date, datetime
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from pytopenair.core.utilities import check_numeric, normalise_type, round_any
from pytopenair.utils.cut_data import _r_cut, cutData


def _boot_mean(
    x: np.ndarray,
    conf_int: float = 0.95,
    B: int = 500,
    switch_point: int = 1000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    valid = x[~np.isnan(x)]
    n = len(valid)
    if n == 0:
        return (math.nan, math.nan, math.nan)
    if n == 1:
        return (float(valid[0]), math.nan, math.nan)

    mean_val = float(np.mean(valid))
    alpha_half = (1.0 - conf_int) / 2.0

    if n >= switch_point:
        sem = float(np.std(valid, ddof=1)) / math.sqrt(n)
        t_score = float(stats.t.ppf(1.0 - alpha_half, df=n - 1))
        margin = t_score * sem
        return (mean_val, mean_val - margin, mean_val + margin)

    gen = rng if rng is not None else np.random.default_rng()
    boot_matrix = gen.choice(valid, size=(n, int(B)), replace=True)
    boot_means = np.mean(boot_matrix, axis=0)
    ci = np.quantile(boot_means, [alpha_half, 1.0 - alpha_half])
    return (mean_val, float(ci[0]), float(ci[1]))


def bootMeanDF(
    x: Sequence[float] | np.ndarray | pd.Series,
    conf_int: float = 0.95,
    B: int = 1000,
    rng: np.random.Generator | int | None = None,
) -> pd.DataFrame:
    """Port of ``openair::bootMeanDF`` — mean and bootstrap/CLT CI for a vector."""
    if isinstance(x, (pd.DataFrame, dict)):
        raise TypeError("`x` should be a 1D vector, not a DataFrame or dict.")
    if isinstance(x, (list, tuple)) and any(isinstance(el, (list, tuple, dict)) for el in x):
        raise TypeError("`x` should be a flat 1D vector.")

    s = pd.Series(x)
    if pd.api.types.is_datetime64_any_dtype(s) or any(
        isinstance(v, (date, datetime)) for v in s.dropna().iloc[:10]
    ):
        raise TypeError("`x` must be numeric, not Date/datetime.")

    num_s = check_numeric(pd.DataFrame({"x": s}), vars_=["x"])["x"]
    arr = num_s.to_numpy(dtype=np.float64)
    n_valid = int(np.sum(~np.isnan(arr)))

    gen = np.random.default_rng(rng) if isinstance(rng, (int, np.integer)) else rng
    mean_val, lo, hi = _boot_mean(arr, conf_int=conf_int, B=B, rng=gen)
    return pd.DataFrame({"mean": [mean_val], "min": [lo], "max": [hi], "n": [n_valid]})


def _is_missing_scalar_or_has_na(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(math.isnan(float(val)))
    if isinstance(val, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        arr = list(val)
        return len(arr) == 0 or any(pd.isna(v) for v in arr)
    return bool(pd.isna(val))


def binData(
    mydata: pd.DataFrame,
    bin: str = "nox",
    uncer: str = "no2",
    type: str | Sequence[str] | None = None,
    n: int = 40,
    interval: float | None = None,
    breaks: Sequence[float] | np.ndarray | None = None,
    conf_int: float = 0.95,
    B: int = 250,
    rng: np.random.Generator | int | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Port of ``openair::binData`` — summarise data by bin intervals with mean & CI."""
    norm_type = normalise_type(type)
    df = check_numeric(mydata, vars_=[bin, uncer])

    if interval is not None and not (isinstance(interval, float) and math.isnan(interval)):
        valid_bin = df[bin].dropna().to_numpy(dtype=np.float64)
        brks = np.sort(np.unique(round_any(valid_bin, float(interval))))
        df["interval"] = _r_cut(df[bin], breaks=brks, include_lowest=True, right=True)
    elif not _is_missing_scalar_or_has_na(breaks):
        df["interval"] = _r_cut(df[bin], breaks=breaks, include_lowest=True, right=True)
    else:
        df["interval"] = _r_cut(df[bin], breaks=int(n), include_lowest=False, right=True)

    df = cutData(df, type=norm_type, **kwargs)
    df = df[df["interval"].notna()].copy()

    gen = np.random.default_rng(rng) if isinstance(rng, (int, np.integer)) else rng
    group_cols = ["interval", *(norm_type or [])]
    num_cols = [
        c
        for c in df.columns
        if c not in group_cols
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]

    rows: list[dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols, observed=True, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))
        for col in num_cols:
            arr = grp[col].to_numpy(dtype=np.float64)
            valid = arr[~np.isnan(arr)]
            row[col] = float(np.mean(valid)) if len(valid) > 0 else math.nan

        uncer_arr = grp[uncer].to_numpy(dtype=np.float64)
        mean_val, lo, hi = _boot_mean(uncer_arr, conf_int=conf_int, B=B, rng=gen)
        row["mean"] = mean_val
        row["min"] = lo
        row["max"] = hi
        row["n"] = int(np.sum(~np.isnan(uncer_arr)))
        rows.append(row)

    if not rows:
        cols = [*group_cols, *num_cols, "mean", "min", "max", "n"]
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(rows)
    out["interval"] = pd.Categorical(
        out["interval"],
        categories=df["interval"].cat.categories,
        ordered=df["interval"].cat.ordered,
    )
    return out.reset_index(drop=True)
