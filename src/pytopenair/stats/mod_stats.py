"""Port of ``openair/R/modStats.R`` — model evaluation statistics."""

from __future__ import annotations

import difflib
import math
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from pytopenair.core.utilities import (
    check_numeric,
    check_prep,
    date_types,
    map_type,
    normalise_type,
)
from pytopenair.utils.cut_data import cutData


def _complete_pairs(x: pd.DataFrame, mod: str, obs: str) -> pd.DataFrame:
    return x[[mod, obs]].dropna()


def _divide_or_na(num: float, den: float) -> float:
    if den == 0.0:
        return math.nan
    out = float(num) / float(den)
    return out if math.isfinite(out) else math.nan


def _mean_or_na(arr: np.ndarray) -> float:
    return math.nan if len(arr) == 0 else float(np.mean(arr))


def stat_n(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Number of complete pairs of ``mod`` and ``obs``."""
    return pd.DataFrame({"n": [int(len(_complete_pairs(x, mod, obs)))]})


def stat_fac2(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Fraction of predictions within a factor of two of observations."""
    pairs = _complete_pairs(x, mod, obs)
    if len(pairs) == 0:
        return pd.DataFrame({"FAC2": [math.nan]})
    m = pairs[mod].to_numpy(dtype=np.float64)
    o = pairs[obs].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = m / o
    ratio = ratio[~np.isnan(ratio)]
    if len(ratio) == 0:
        return pd.DataFrame({"FAC2": [math.nan]})
    within = float(np.sum((ratio >= 0.5) & (ratio <= 2.0)))
    return pd.DataFrame({"FAC2": [_divide_or_na(within, float(len(ratio)))]})


def stat_mb(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Mean bias."""
    pairs = _complete_pairs(x, mod, obs)
    diff = pairs[mod].to_numpy(dtype=np.float64) - pairs[obs].to_numpy(dtype=np.float64)
    return pd.DataFrame({"MB": [_mean_or_na(diff)]})


def stat_mge(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Mean gross error."""
    pairs = _complete_pairs(x, mod, obs)
    err = np.abs(pairs[mod].to_numpy(dtype=np.float64) - pairs[obs].to_numpy(dtype=np.float64))
    return pd.DataFrame({"MGE": [_mean_or_na(err)]})


def stat_nmb(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Normalised mean bias."""
    pairs = _complete_pairs(x, mod, obs)
    m = pairs[mod].to_numpy(dtype=np.float64)
    o = pairs[obs].to_numpy(dtype=np.float64)
    return pd.DataFrame({"NMB": [_divide_or_na(float(np.sum(m - o)), float(np.sum(o)))]})


def stat_nmge(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Normalised mean gross error."""
    pairs = _complete_pairs(x, mod, obs)
    m = pairs[mod].to_numpy(dtype=np.float64)
    o = pairs[obs].to_numpy(dtype=np.float64)
    return pd.DataFrame({"NMGE": [_divide_or_na(float(np.sum(np.abs(m - o))), float(np.sum(o)))]})


def stat_rmse(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Root mean square error."""
    pairs = _complete_pairs(x, mod, obs)
    sq = (pairs[mod].to_numpy(dtype=np.float64) - pairs[obs].to_numpy(dtype=np.float64)) ** 2
    mse = _mean_or_na(sq)
    return pd.DataFrame({"RMSE": [math.nan if math.isnan(mse) else math.sqrt(mse)]})


def stat_r(
    x: pd.DataFrame,
    mod: str = "mod",
    obs: str = "obs",
    method: str = "pearson",
    alternative: str = "two.sided",
    **kwargs: Any,
) -> pd.DataFrame:
    """Correlation coefficient and its P value (requires at least 3 complete pairs)."""
    del kwargs
    pairs = _complete_pairs(x, mod, obs)
    if len(pairs) < 3:
        return pd.DataFrame({"r": [math.nan], "P": [math.nan]})

    m = pairs[mod].to_numpy(dtype=np.float64)
    o = pairs[obs].to_numpy(dtype=np.float64)
    if np.ptp(m) == 0.0 or np.ptp(o) == 0.0:
        return pd.DataFrame({"r": [math.nan], "P": [math.nan]})

    alt = "two-sided" if alternative in ("two.sided", "two-sided") else alternative
    m_low = method.lower()
    if m_low == "pearson":
        res = stats.pearsonr(m, o, alternative=alt)
        r_val, p_val = float(res.statistic), float(res.pvalue)
    elif m_low == "spearman":
        res = stats.spearmanr(m, o, alternative=alt)
        r_val, p_val = float(res.statistic), float(res.pvalue)
    elif m_low == "kendall":
        res = stats.kendalltau(m, o, alternative=alt)
        r_val, p_val = float(res.statistic), float(res.pvalue)
    else:
        raise ValueError(f"`method` must be 'pearson', 'spearman', or 'kendall', got {method!r}.")

    return pd.DataFrame({"r": [r_val], "P": [p_val]})


def stat_coe(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Coefficient of Efficiency (Legates & McCabe 1999, 2012)."""
    pairs = _complete_pairs(x, mod, obs)
    if len(pairs) == 0:
        return pd.DataFrame({"COE": [math.nan]})
    m = pairs[mod].to_numpy(dtype=np.float64)
    o = pairs[obs].to_numpy(dtype=np.float64)
    error = float(np.sum(np.abs(m - o)))
    spread = float(np.sum(np.abs(o - np.mean(o))))
    return pd.DataFrame({"COE": [1.0 - _divide_or_na(error, spread)]})


def stat_ioa(x: pd.DataFrame, mod: str = "mod", obs: str = "obs") -> pd.DataFrame:
    """Index of Agreement (Willmott et al., 2011)."""
    pairs = _complete_pairs(x, mod, obs)
    if len(pairs) == 0:
        return pd.DataFrame({"IOA": [math.nan]})
    m = pairs[mod].to_numpy(dtype=np.float64)
    o = pairs[obs].to_numpy(dtype=np.float64)
    error = float(np.sum(np.abs(m - o)))
    spread = 2.0 * float(np.sum(np.abs(o - np.mean(o))))
    if spread == 0.0:
        res = math.nan
    elif error <= spread:
        res = 1.0 - error / spread
    else:
        res = spread / error - 1.0
    return pd.DataFrame({"IOA": [res]})


STAT_FUNCTIONS: dict[str, Callable[..., pd.DataFrame]] = {
    "n": stat_n,
    "FAC2": stat_fac2,
    "MB": stat_mb,
    "MGE": stat_mge,
    "NMB": stat_nmb,
    "NMGE": stat_nmge,
    "RMSE": stat_rmse,
    "r": stat_r,
    "COE": stat_coe,
    "IOA": stat_ioa,
}


def modStats(
    mydata: pd.DataFrame,
    mod: str = "mod",
    obs: str = "obs",
    statistic: str | Sequence[str] = (
        "n",
        "FAC2",
        "MB",
        "MGE",
        "NMB",
        "NMGE",
        "RMSE",
        "r",
        "COE",
        "IOA",
    ),
    type: str | Sequence[str] | None = None,
    rank_name: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Port of ``openair::modStats`` — calculate model evaluation statistics."""
    norm_type = normalise_type(type)

    raw_stats = [statistic] if isinstance(statistic, str) else list(statistic)
    lower_map = {k.lower(): k for k in STAT_FUNCTIONS}
    matched_stats: list[str] = []
    for s in raw_stats:
        canonical = lower_map.get(str(s).lower())
        if canonical is None:
            close = difflib.get_close_matches(str(s).upper(), list(STAT_FUNCTIONS.keys()), n=1, cutoff=0.5)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(
                f"Invalid `statistic` {s!r}; must be one of {list(STAT_FUNCTIONS.keys())}.{hint}"
            )
        if canonical not in matched_stats:
            matched_stats.append(canonical)

    if rank_name is not None:
        if not isinstance(rank_name, str):
            raise TypeError(f"`rank_name` must be a single column name string, not {rank_name!r}.")
        if norm_type is None:
            norm_type = [rank_name]
        elif rank_name not in norm_type:
            norm_type = [*norm_type, rank_name]
        if "COE" not in matched_stats:
            matched_stats.append("COE")

    ordered_stats = [k for k in STAT_FUNCTIONS if k in matched_stats]

    cor_keys = {"method", "alternative", "exact", "conf_level", "continuity"}
    cor_args = {k: kwargs[k] for k in cor_keys if k in kwargs}
    cut_kwargs = {k: v for k, v in kwargs.items() if k not in cor_keys}

    vars_req = [mod, obs]
    if norm_type and any(t in date_types for t in norm_type):
        vars_req = ["date", *vars_req]

    df = check_prep(mydata, vars_=vars_req, type_arg=norm_type)
    df = check_numeric(df, vars_=[mod, obs])
    df = cutData(df, type=norm_type, **cut_kwargs)

    def _compute(grp: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for stat in ordered_stats:
            if stat == "r":
                parts.append(stat_r(grp, mod=mod, obs=obs, **cor_args))
            else:
                parts.append(STAT_FUNCTIONS[stat](grp, mod=mod, obs=obs))
        return pd.concat(parts, axis=1)

    results = map_type(df, type_cols=norm_type, fun=_compute)

    if norm_type and len(results) > 0:
        for col in norm_type:
            if col in df.columns and isinstance(df[col].dtype, pd.CategoricalDtype):
                results[col] = pd.Categorical(
                    results[col],
                    categories=df[col].cat.categories,
                    ordered=df[col].cat.ordered,
                )
        results = results.sort_values(norm_type, kind="mergesort")
    if rank_name is not None and len(results) > 0:
        other_types = [t for t in (norm_type or []) if t != rank_name]
        sort_cols = [*other_types, "COE"]
        ascending = [True] * len(other_types) + [False]
        results = results.sort_values(sort_cols, ascending=ascending, kind="mergesort")

    return results.reset_index(drop=True)
