"""Ports of ``openair/R/runRegression.R`` and ``openair/R/senTheil.R``."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from pytopenair.core.utilities import check_numeric, check_prep
from pytopenair.utils.date_pad import datePad


def runRegression(
    mydata: pd.DataFrame,
    x: str = "nox",
    y: str = "pm10",
    run_len: int = 3,
    date_pad: bool = True,
) -> pd.DataFrame:
    """Port of ``openair::runRegression`` — rolling OLS regression for dilution lines."""
    run_len = int(run_len)
    if run_len < 1:
        raise ValueError(f"`run_len` must be a positive integer, got {run_len}.")

    df = check_prep(mydata, vars_=["date", x, y], type_arg=None, remove_calms=True)
    df = check_numeric(df, vars_=[x, y])

    if date_pad:
        df = datePad(df)

    x_vec = df[x].to_numpy(dtype=np.float64)
    y_vec = df[y].to_numpy(dtype=np.float64)
    d_vec = df["date"].reset_index(drop=True)
    n = len(x_vec)

    col_names = [
        "date",
        "date_start",
        "date_end",
        "intercept",
        "slope",
        "r_squared",
        f"{x}_1",
        f"{x}_2",
        f"{y}_1",
        f"{y}_2",
        f"delta_{x}",
        f"delta_{y}",
    ]
    if n < run_len:
        return pd.DataFrame(columns=col_names)

    xw = sliding_window_view(x_vec, run_len)
    yw = sliding_window_view(y_vec, run_len)

    sum_x = np.sum(xw, axis=1)
    sum_y = np.sum(yw, axis=1)
    sum_xx = np.sum(xw * xw, axis=1)
    sum_yy = np.sum(yw * yw, axis=1)
    sum_xy = np.sum(xw * yw, axis=1)

    N = float(run_len)
    Sxx_N = N * sum_xx - sum_x ** 2
    Syy_N = N * sum_yy - sum_y ** 2
    Sxy_N = N * sum_xy - sum_x * sum_y

    with np.errstate(divide="ignore", invalid="ignore"):
        slope = Sxy_N / Sxx_N
        intercept = (sum_y - slope * sum_x) / N
        r_squared = (Sxy_N ** 2) / (Sxx_N * Syy_N)

    r_squared = np.where(np.isnan(r_squared) & (np.abs(Syy_N) < 1e-9), 1.0, r_squared)

    x1_vec = np.min(xw, axis=1)
    x2_vec = np.max(xw, axis=1)

    d_start = d_vec.iloc[: n - run_len + 1].reset_index(drop=True)
    d_end = d_vec.iloc[run_len - 1 :].reset_index(drop=True)
    d_median = d_start + (d_end - d_start) / 2

    results = pd.DataFrame(
        {
            "date": d_median,
            "date_start": d_start,
            "date_end": d_end,
            "intercept": intercept,
            "slope": slope,
            "r_squared": r_squared,
            "x1": x1_vec,
            "x2": x2_vec,
        }
    ).dropna().reset_index(drop=True)

    results["y1"] = results["slope"] * results["x1"] + results["intercept"]
    results["y2"] = results["slope"] * results["x2"] + results["intercept"]
    results["delta_x"] = results["x2"] - results["x1"]
    results["delta_y"] = results["y2"] - results["y1"]

    results = results.rename(
        columns={
            "x1": f"{x}_1",
            "x2": f"{x}_2",
            "y1": f"{y}_1",
            "y2": f"{y}_2",
            "delta_x": f"delta_{x}",
            "delta_y": f"delta_{y}",
        }
    )
    return results[col_names]


# -----------------------------------------------------------------------------
# Theil-Sen regression & block bootstrap CI helpers (senTheil.R)
# -----------------------------------------------------------------------------


def _elimna(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_mat = np.asarray(x, dtype=np.float64)
    if x_mat.ndim == 1:
        x_mat = x_mat[:, None]
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    valid = (~np.isnan(x_mat).any(axis=1)) & (~np.isnan(y_arr))
    return x_mat[valid], y_arr[valid]


def samp_boot_block(
    n: int,
    b: int,
    block_length: int = 20,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Port of ``openair:::samp_boot_block`` — overlapping block bootstrap index matrix (n x b)."""
    block_length = max(1, min(int(block_length), n))
    nblocks = math.ceil(n / block_length)
    gen = rng if rng is not None else np.random.default_rng()
    starts = gen.integers(0, n - block_length + 1, size=(nblocks, b))
    offsets = np.tile(np.arange(block_length, dtype=np.int64), nblocks)[:, None]
    idx = np.repeat(starts, block_length, axis=0) + offsets
    return idx[:n, :]


def tsp1reg(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Port of ``senTheil.R::tsp1reg`` — single-predictor Theil-Sen estimator."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    valid = (~np.isnan(x_arr)) & (~np.isnan(y_arr))
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]

    dx = x_arr[:, None] - x_arr[None, :]
    keep = dx > 0.0
    if not np.any(keep):
        return {
            "coef": np.array([math.nan, math.nan], dtype=np.float64),
            "residuals": np.full(len(x_arr), math.nan, dtype=np.float64),
        }

    dy = y_arr[:, None] - y_arr[None, :]
    slopes = dy[keep] / dx[keep]
    slope = float(np.median(slopes))
    intercept = float(np.median(y_arr - slope * x_arr))
    coef = np.array([intercept, slope], dtype=np.float64)
    residuals = y_arr - (slope * x_arr + intercept)
    return {"coef": coef, "residuals": residuals}


def tsreg(x: np.ndarray, y: np.ndarray, iter: int = 10) -> dict[str, Any]:
    """Port of ``senTheil.R::tsreg`` — Theil-Sen estimator (univariate or Gauss-Seidel multivariate)."""
    x_mat, y_arr = _elimna(x, y)
    p = x_mat.shape[1]

    if p == 1:
        return tsp1reg(x_mat[:, 0], y_arr)

    temp = np.array([tsp1reg(x_mat[:, j], y_arr)["coef"][1] for j in range(p)], dtype=np.float64)
    alpha = float(np.median(y_arr - x_mat @ temp))
    for _ in range(iter):
        for j in range(p):
            r_j = y_arr - x_mat @ temp - alpha + temp[j] * x_mat[:, j]
            temp[j] = tsp1reg(x_mat[:, j], r_j)["coef"][1]
        alpha = float(np.median(y_arr - x_mat @ temp))

    coef = np.concatenate(([alpha], temp))
    residuals = y_arr - x_mat @ temp - alpha
    return {"coef": coef, "residuals": residuals}


def regci(
    x: np.ndarray,
    y: np.ndarray,
    regfun: Callable[[np.ndarray, np.ndarray], dict[str, Any]] = tsreg,
    nboot: int = 599,
    alpha: float = 0.05,
    autocor: bool = False,
    seed: int | bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, pd.DataFrame]:
    """Port of ``senTheil.R::regci`` — bootstrap confidence intervals & p-values."""
    x_mat, y_arr = _elimna(x, y)
    n, p = x_mat.shape
    p1 = p + 1

    if rng is not None:
        gen = rng
    elif seed is True:
        gen = np.random.default_rng(2)
    elif isinstance(seed, int) and not isinstance(seed, bool):
        gen = np.random.default_rng(seed)
    else:
        gen = np.random.default_rng()

    block_length = max(1, round(n ** (1.0 / 3.0))) if autocor else 1
    boot_idx = samp_boot_block(n, nboot, block_length, rng=gen)

    bvec = np.empty((p1, nboot), dtype=np.float64)
    for b in range(nboot):
        idx = boot_idx[:, b]
        bvec[:, b] = regfun(x_mat[idx, :], y_arr[idx])["coef"]

    ilow = int(round((alpha / 2.0) * nboot))
    ihi = int(nboot - round((alpha / 2.0) * nboot) - 1)
    ilow = max(0, min(ilow, nboot - 1))
    ihi = max(0, min(ihi, nboot - 1))

    bvec_sorted = np.sort(bvec, axis=1)
    pvec = np.empty(p1, dtype=np.float64)
    for i in range(p1):
        row_b = bvec[i, :]
        p_val = (np.sum(row_b < 0.0) + 0.5 * np.sum(row_b == 0.0)) / float(nboot)
        pvec[i] = 2.0 * min(float(p_val), 1.0 - float(p_val))

    est = regfun(x_mat, y_arr)["coef"]
    se = np.std(bvec, axis=1, ddof=1)

    table = pd.DataFrame(
        {
            "ci.low": bvec_sorted[:, ilow],
            "ci.up": bvec_sorted[:, ihi],
            "Estimate": est,
            "S.E.": se,
            "p-value": pvec,
        },
        index=["intercept", *(["X"] * p)],
    )
    return {"regci": table}


def _p_stars(p: float) -> str:
    if math.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.1:
        return "+"
    return ""


def sen_theil(
    x: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    nboot: int = 599,
    alpha: float = 0.05,
    autocor: bool = False,
    seed: int | bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Theil-Sen slope/intercept estimator with bootstrap CI & p-value for ``TheilSen``."""
    ci_df = regci(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        regfun=tsreg,
        nboot=nboot,
        alpha=alpha,
        autocor=autocor,
        seed=seed,
        rng=rng,
    )["regci"]

    p_val = float(ci_df.iloc[1]["p-value"])
    return {
        "a": float(ci_df.iloc[0]["Estimate"]),
        "b": float(ci_df.iloc[1]["Estimate"]),
        "upper.a": float(ci_df.iloc[0]["ci.low"]),
        "upper.b": float(ci_df.iloc[1]["ci.up"]),
        "lower.a": float(ci_df.iloc[0]["ci.up"]),
        "lower.b": float(ci_df.iloc[1]["ci.low"]),
        "p": p_val,
        "p.stars": _p_stars(p_val),
        "regci": ci_df,
    }
