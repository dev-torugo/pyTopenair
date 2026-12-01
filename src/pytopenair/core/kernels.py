"""Exact Python/NumPy ports of openair's C++ Rcpp kernels (src/*.cpp)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd


def rolling_gaussian_cpp(
    x: Sequence[float] | np.ndarray,
    sigma: float,
    threshold: float = 0.5,
) -> dict[str, np.ndarray]:
    """Port of ``src/Gaus_smooth.cpp::rolling_gaussian_cpp``."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if sigma <= 0:
        raise ValueError("Sigma must be positive.")

    radius = int(math.ceil(3.0 * sigma))
    width = 2 * radius + 1
    dist = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (dist * dist) / (sigma * sigma))

    smoothed = np.full(n, np.nan, dtype=np.float64)
    counts = np.zeros(n, dtype=np.int64)

    valid = ~np.isnan(arr)
    arr_clean = np.where(valid, arr, 0.0)

    # Vectorized convolution via padded sliding windows for large arrays; exact match
    # to the C++ boundary semantics (divisor for threshold is always `width`).
    if n == 0:
        return {"values": smoothed, "counts": counts}

    pad_arr = np.pad(arr_clean, (radius, radius), mode="constant", constant_values=0.0)
    pad_valid = np.pad(valid.astype(np.float64), (radius, radius), mode="constant", constant_values=0.0)

    weighted_sum = np.convolve(pad_arr, weights[::-1], mode="valid")
    weight_norm = np.convolve(pad_valid, weights[::-1], mode="valid")
    valid_counts = np.rint(np.convolve(pad_valid, np.ones(width, dtype=np.float64), mode="valid")).astype(np.int64)

    mask = (valid_counts / float(width) >= threshold) & (weight_norm > 0.0)
    smoothed[mask] = weighted_sum[mask] / weight_norm[mask]
    counts[:] = valid_counts
    return {"values": smoothed, "counts": counts}


def rolling_average_cpp(
    x: Sequence[float] | np.ndarray,
    width: int,
    alignment: str,
    threshold: float,
    statistic: str = "mean",
    probs: Sequence[float] | None = None,
) -> dict[str, np.ndarray | list[str]]:
    """Port of ``src/rolling.cpp::rolling_average_cpp``."""
    if width <= 0:
        raise ValueError("Width must be a positive integer.")
    if alignment not in {"left", "centre", "right"}:
        raise ValueError("Alignment must be 'left', 'centre', or 'right'")

    do_mean = statistic in {"mean", "both"}
    do_quant = statistic in {"quantile", "both"}
    if do_quant:
        if probs is None:
            raise ValueError("probs must be provided when statistic is 'quantile' or 'both'")
        p_arr = np.asarray(probs, dtype=np.float64)
    else:
        p_arr = np.empty(0, dtype=np.float64)

    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    counts = np.zeros(n, dtype=np.int64)
    averages = np.full(n, np.nan, dtype=np.float64)
    quant_mat = np.full((n, len(p_arr)), np.nan, dtype=np.float64) if do_quant else None

    for i in range(n):
        if alignment == "right":
            start = i - width + 1
            end = i
        elif alignment == "left":
            start = i
            end = i + width - 1
        else:
            offset = (width - 1) // 2
            start = i - offset
            end = start + width - 1

        s_clamped = max(0, start)
        e_clamped = min(n - 1, end)
        if s_clamped <= e_clamped:
            win = arr[s_clamped : e_clamped + 1]
            win_valid = win[~np.isnan(win)]
        else:
            win_valid = np.empty(0, dtype=np.float64)

        valid_count = len(win_valid)
        counts[i] = valid_count
        fraction = valid_count / float(width)

        if fraction >= threshold and valid_count > 0:
            if do_mean:
                averages[i] = float(np.sum(win_valid) / valid_count)
            if do_quant and quant_mat is not None:
                win_sorted = np.sort(win_valid)
                for k, pk in enumerate(p_arr):
                    index = pk * (valid_count - 1)
                    lhs = int(math.floor(index))
                    rhs = int(math.ceil(index))
                    if lhs == rhs:
                        quant_mat[i, k] = win_sorted[lhs]
                    else:
                        weight = index - lhs
                        quant_mat[i, k] = (1.0 - weight) * win_sorted[lhs] + weight * win_sorted[rhs]

    res: dict[str, np.ndarray | list[str]] = {}
    if do_mean:
        res["values"] = averages
    if do_quant and quant_mat is not None:
        res["quantiles"] = quant_mat
        res["prob_names"] = [f"{p * 100:g}%" for p in p_arr]
    res["counts"] = counts
    return res


def kz_cpp(
    x: Sequence[float] | np.ndarray,
    m: int,
    k: int,
    data_thresh: float = 0.5,
) -> np.ndarray:
    """Port of ``src/kz_filters.cpp::kz_cpp``."""
    buf_a = np.asarray(x, dtype=np.float64).copy()
    n = len(buf_a)
    if n == 0 or k <= 0:
        return buf_a
    buf_b = np.empty(n, dtype=np.float64)
    half_m = m // 2

    for _ in range(k):
        cur_left = 0
        cur_right = min(n - 1, half_m)
        s = 0.0
        cnt = 0
        for j in range(cur_left, cur_right + 1):
            v = buf_a[j]
            if not math.isnan(v):
                s += v
                cnt += 1

        for i in range(n):
            window_size = cur_right - cur_left + 1
            buf_b[i] = (s / cnt) if (cnt >= data_thresh * window_size and cnt > 0) else math.nan
            if i < n - 1:
                new_left = max(0, i + 1 - half_m)
                if new_left > cur_left:
                    v_old = buf_a[cur_left]
                    if not math.isnan(v_old):
                        s -= v_old
                        cnt -= 1
                    cur_left = new_left
                new_right = min(n - 1, i + 1 + half_m)
                if new_right > cur_right:
                    v_new = buf_a[new_right]
                    if not math.isnan(v_new):
                        s += v_new
                        cnt += 1
                    cur_right = new_right
        buf_a, buf_b = buf_b, buf_a
    return buf_a


def kza_cpp(
    x: Sequence[float] | np.ndarray,
    m: int,
    k: int,
    sensitivity: float = 1.0,
    data_thresh: float = 0.5,
) -> np.ndarray:
    """Port of ``src/kz_filters.cpp::kza_cpp``."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return arr.copy()

    kz_base = kz_cpp(arr, m, k, data_thresh)
    diff = np.zeros(n, dtype=np.float64)
    max_diff = 0.0001
    for i in range(1, n - 1):
        if not math.isnan(kz_base[i + 1]) and not math.isnan(kz_base[i - 1]):
            d = abs(kz_base[i + 1] - kz_base[i - 1])
            diff[i] = d
            if d > max_diff:
                max_diff = d

    valid = ~np.isnan(arr)
    prefix_sum = np.zeros(n + 1, dtype=np.float64)
    prefix_count = np.zeros(n + 1, dtype=np.int64)
    prefix_sum[1:] = np.cumsum(np.where(valid, arr, 0.0))
    prefix_count[1:] = np.cumsum(valid.astype(np.int64))

    result = np.empty(n, dtype=np.float64)
    for i in range(n):
        norm_diff = diff[i] / max_diff
        dynamic_m = m * (1.0 - min(1.0, norm_diff * sensitivity))
        half_dyn = max(0, int(dynamic_m / 2.0))
        start = max(0, i - half_dyn)
        end = min(n - 1, i + half_dyn)
        window_size = end - start + 1
        cnt = int(prefix_count[end + 1] - prefix_count[start])
        s = float(prefix_sum[end + 1] - prefix_sum[start])
        result[i] = (s / cnt) if (cnt >= data_thresh * window_size and cnt > 0) else math.nan
    return result


def _solve_tridiagonal(w: np.ndarray, b: np.ndarray, lam: float, n: int) -> np.ndarray:
    diag = w.copy()
    diag[0] += lam
    diag[-1] += lam
    if n > 2:
        diag[1:-1] += 2.0 * lam
    upper = np.full(n - 1, -lam, dtype=np.float64)
    lower = np.full(n - 1, -lam, dtype=np.float64)
    x = b.copy()

    for i in range(n - 1):
        if diag[i] < 1e-12:
            diag[i] = 1e-12
        m = lower[i] / diag[i]
        diag[i + 1] -= m * upper[i]
        x[i + 1] -= m * x[i]

    if diag[n - 1] < 1e-12:
        diag[n - 1] = 1e-12
    x[n - 1] /= diag[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (x[i] - upper[i] * x[i + 1]) / diag[i]
    return x


def _solve_pentadiagonal(w: np.ndarray, b: np.ndarray, lam: float, n: int) -> np.ndarray:
    d0 = w.copy()
    for i in range(n):
        if i < 2 or i >= n - 2:
            d0[i] += lam * (1.0 if (i == 0 or i == n - 1) else 5.0)
        else:
            d0[i] += lam * 6.0

    d1 = np.empty(max(0, n - 1), dtype=np.float64)
    for i in range(n - 1):
        d1[i] = lam * (-2.0 if (i == 0 or i == n - 2) else -4.0)

    d2 = np.full(max(0, n - 2), lam, dtype=np.float64)

    for i in range(n - 2):
        if d0[i] < 1e-12:
            d0[i] = 1e-12
        div1 = d1[i] / d0[i]
        div2 = d2[i] / d0[i]
        d1[i] = div1
        d2[i] = div2
        d0[i + 1] -= d0[i] * div1 * div1
        d1[i + 1] -= d0[i] * div1 * div2
        d0[i + 2] -= d0[i] * div2 * div2

    if n > 1:
        if d0[n - 2] < 1e-12:
            d0[n - 2] = 1e-12
        div = d1[n - 2] / d0[n - 2]
        d1[n - 2] = div
        d0[n - 1] -= d0[n - 2] * div * div
    if d0[n - 1] < 1e-12:
        d0[n - 1] = 1e-12

    x = b.copy()
    for i in range(n):
        if i > 0:
            x[i] -= d1[i - 1] * x[i - 1]
        if i > 1:
            x[i] -= d2[i - 2] * x[i - 2]
    for i in range(n - 1, -1, -1):
        x[i] /= d0[i]
        if i < n - 1:
            x[i] -= d1[i] * x[i + 1]
        if i < n - 2:
            x[i] -= d2[i] * x[i + 2]
    return x


def whittaker_smooth(
    y_in: Sequence[float] | np.ndarray,
    lam: float = -1.0,
    d: int = 2,
    seed: int = 42,
) -> dict[str, np.ndarray | float | int | str]:
    """Port of ``src/whittaker_gcv.cpp::whittaker_smooth``."""
    y_arr = np.asarray(y_in, dtype=np.float64)
    n = len(y_arr)
    valid = ~np.isnan(y_arr)
    n_obs = int(np.sum(valid))
    if n_obs < 3:
        return {"error": "Not enough data points"}

    w = np.where(valid, 1.0, 0.0)
    y_clean = np.where(valid, y_arr, 0.0)
    b = w * y_clean

    if lam >= 0:
        res = _solve_tridiagonal(w, b, lam, n) if d == 1 else _solve_pentadiagonal(w, b, lam, n)
        return {"smoothed": res, "lambda": float(lam), "d": int(d)}

    rng = np.random.default_rng(seed)
    n_probes = 10
    probes = np.where(rng.random((n_probes, n)) > 0.5, 1.0, -1.0)

    best_gcv = 1e20
    best_lam = 1.0
    best_fit = y_clean.copy()

    log_lams = np.arange(-1.0, 8.0 + 1e-9, 0.25)
    for log_lam in log_lams:
        current_lam = float(10.0 ** log_lam)
        z = _solve_tridiagonal(w, b, current_lam, n) if d == 1 else _solve_pentadiagonal(w, b, current_lam, n)

        rss = float(np.sum(w * (y_clean - z) ** 2))
        trace_sum = 0.0
        for k in range(n_probes):
            probe_rhs = w * probes[k]
            u = (
                _solve_tridiagonal(w, probe_rhs, current_lam, n)
                if d == 1
                else _solve_pentadiagonal(w, probe_rhs, current_lam, n)
            )
            trace_sum += float(np.dot(probes[k], u))
        eff_params = trace_sum / n_probes
        denom = n_obs - eff_params
        gcv = 1e20 if denom <= 0.1 else (rss / n_obs) / ((denom / n_obs) ** 2)

        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = current_lam
            best_fit = z

    return {"smoothed": best_fit, "lambda": best_lam, "d": int(d), "gcv": best_gcv}


def _solve_ldlt_general(d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, b: np.ndarray, n: int, d: int) -> np.ndarray:
    d0 = d0.copy()
    d1 = d1.copy()
    d2 = d2.copy()
    for i in range(n):
        if d0[i] < 1e-12:
            d0[i] = 1e-12
        if i < n - 1:
            div1 = d1[i] / d0[i]
            d1[i] = div1
            d0[i + 1] -= d0[i] * div1 * div1
            if d == 2 and i < n - 2:
                d1[i + 1] -= d0[i] * div1 * (d2[i] / d0[i])
        if d == 2 and i < n - 2:
            div2 = d2[i] / d0[i]
            d2[i] = div2
            d0[i + 2] -= d0[i] * div2 * div2

    x = b.copy()
    for i in range(n):
        if i > 0:
            x[i] -= d1[i - 1] * x[i - 1]
        if d == 2 and i > 1:
            x[i] -= d2[i - 2] * x[i - 2]
    for i in range(n - 1, -1, -1):
        x[i] /= d0[i]
        if i < n - 1:
            x[i] -= d1[i] * x[i + 1]
        if d == 2 and i < n - 2:
            x[i] -= d2[i] * x[i + 2]
    return x


def whittaker_baseline(
    y_in: Sequence[float] | np.ndarray,
    x_in: Sequence[float] | np.ndarray | None = None,
    lam: float = 1000.0,
    p: float = 0.001,
    d: int = 2,
    n_iter: int = 10,
) -> dict[str, np.ndarray | float]:
    """Port of ``src/whittaker_baseline.cpp::whittaker_baseline``."""
    y_raw = np.asarray(y_in, dtype=np.float64)
    n = len(y_raw)
    x = np.arange(n, dtype=np.float64) if x_in is None else np.asarray(x_in, dtype=np.float64)

    is_missing = np.isnan(y_raw)
    y_clean = np.where(is_missing, 0.0, y_raw)
    w = np.where(is_missing, 0.0, 1.0)
    z = np.zeros(n, dtype=np.float64)

    for _ in range(n_iter):
        b = w * y_clean
        d0 = w.copy()
        d1 = np.zeros(max(0, n - 1), dtype=np.float64)
        d2 = np.zeros(max(0, n - 2), dtype=np.float64)

        if d == 1:
            for i in range(n - 1):
                h = x[i + 1] - x[i]
                if h <= 0:
                    h = 1e-6
                c0 = -1.0 / h
                c1 = 1.0 / h
                d0[i] += lam * c0 * c0
                d0[i + 1] += lam * c1 * c1
                d1[i] += lam * c0 * c1
        else:
            for i in range(n - 2):
                h0 = x[i + 1] - x[i]
                h1 = x[i + 2] - x[i + 1]
                H = x[i + 2] - x[i]
                if h0 <= 0:
                    h0 = 1e-6
                if h1 <= 0:
                    h1 = 1e-6
                c0 = (2.0 / H) * (1.0 / h0)
                c1 = (2.0 / H) * (-1.0 / h0 - 1.0 / h1)
                c2 = (2.0 / H) * (1.0 / h1)
                d0[i] += lam * c0 * c0
                d0[i + 1] += lam * c1 * c1
                d0[i + 2] += lam * c2 * c2
                d1[i] += lam * c0 * c1
                d1[i + 1] += lam * c1 * c2
                d2[i] += lam * c0 * c2

        z = _solve_ldlt_general(d0, d1, d2, b, n, d)
        w = np.where(is_missing, 0.0, np.where(y_raw > z, p, 1.0 - p))

    corrected = np.where(is_missing, np.nan, y_raw - z)
    return {"baseline": z, "corrected": corrected, "lambda": float(lam)}


def _calc_stat(
    vals: np.ndarray,
    statistic: str,
    probs: float,
    threshold: float,
    group_size: int,
) -> float:
    valid = vals[~np.isnan(vals)]
    n = len(valid)
    if group_size == 0:
        return math.nan
    prop = n / float(group_size)
    if prop < threshold:
        return math.nan

    if statistic in {"frequency", "count"}:
        return float(n)
    if statistic == "data.cap":
        return float(prop)
    if n == 0:
        return math.nan
    if statistic == "mean":
        return float(np.mean(valid))
    if statistic == "sum":
        return float(np.sum(valid))
    if statistic == "sd":
        if n < 2:
            return math.nan
        return float(np.std(valid, ddof=1))

    sorted_v = np.sort(valid)
    if statistic == "median":
        if n % 2 == 1:
            return float(sorted_v[n // 2])
        return float((sorted_v[n // 2 - 1] + sorted_v[n // 2]) / 2.0)
    if statistic == "min":
        return float(sorted_v[0])
    if statistic == "max":
        return float(sorted_v[-1])
    if statistic == "percentile":
        if n == 1 or probs <= 0.0:
            return float(sorted_v[0])
        if probs >= 1.0:
            return float(sorted_v[-1])
        h = (n - 1) * probs + 1.0
        hf = int(math.floor(h))
        frac = h - hf
        if hf >= n:
            return float(sorted_v[-1])
        return float(sorted_v[hf - 1] + frac * (sorted_v[hf] - sorted_v[hf - 1]))
    raise ValueError(f"Unknown statistic: {statistic}")


def date_aggregate(
    df: pd.DataFrame,
    date_col: str = "date",
    statistic: str = "mean",
    threshold: float = 0.0,
    probs: float = 0.5,
) -> pd.DataFrame:
    """Port of ``src/time_average.cpp::dateAggregate``."""
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    num_cols = [
        c for c in df.columns if c != date_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not num_cols:
        raise ValueError("No numeric columns found.")

    valid_dates = df[date_col].notna()
    sub = df.loc[valid_dates]
    grouped = sub.groupby(date_col, sort=False)

    out_rows: dict[str, list[Any]] = {date_col: []}
    for col in num_cols:
        out_rows[col] = []

    for dt_key, grp in grouped:
        out_rows[date_col].append(dt_key)
        g_size = len(grp)
        for col in num_cols:
            arr = grp[col].to_numpy(dtype=np.float64)
            out_rows[col].append(_calc_stat(arr, statistic, probs, threshold, g_size))

    return pd.DataFrame(out_rows)


def distEuclid(Am: np.ndarray, Bm: np.ndarray) -> np.ndarray:
    """Port of ``src/cluster.cpp::distEuclid`` (trajectory Euclidean distance matrix)."""
    Am = np.asarray(Am, dtype=np.float64)
    Bm = np.asarray(Bm, dtype=np.float64)
    nrows, ncolumns = Am.shape
    Zm = np.zeros((ncolumns, ncolumns), dtype=np.float64)
    deg2rad = math.pi / 180.0

    for i in range(ncolumns):
        cos_lats = np.cos(Am[:, i] * deg2rad)
        d_lat = Am[:, i : i + 1] - Am[:, i:]
        d_lon = (Bm[:, i : i + 1] - Bm[:, i:]) * cos_lats[:, None]
        dists = np.sum(np.sqrt(d_lat * d_lat + d_lon * d_lon), axis=0) * 110.0
        Zm[i:, i] = dists
    return Zm


def distAngle(Lonm: np.ndarray, Latm: np.ndarray) -> np.ndarray:
    """Port of ``src/cluster.cpp::distAngle`` (trajectory angle distance matrix)."""
    Lonm = np.asarray(Lonm, dtype=np.float64)
    Latm = np.asarray(Latm, dtype=np.float64)
    nrows, ncolumns = Lonm.shape
    n_points = nrows - 1
    Zm = np.zeros((ncolumns, ncolumns), dtype=np.float64)
    if n_points <= 0 or ncolumns == 0:
        return Zm

    x0 = Lonm[nrows - 1, 0]
    y0 = Latm[nrows - 1, 0]

    dx = Lonm[:n_points, :] - x0
    dy = Latm[:n_points, :] - y0
    mag = np.sqrt(dx * dx + dy * dy)
    ux = np.where(mag > 0, dx / np.where(mag > 0, mag, 1.0), 0.0)
    uy = np.where(mag > 0, dy / np.where(mag > 0, mag, 1.0), 0.0)

    for i in range(ncolumns):
        if i + 1 >= ncolumns:
            break
        dots = ux[:, i : i + 1].T @ ux[:, i + 1 :] + uy[:, i : i + 1].T @ uy[:, i + 1 :]
        # Compute per-point dot products
        dot_pts = ux[:, i : i + 1] * ux[:, i + 1 :] + uy[:, i : i + 1] * uy[:, i + 1 :]
        dot_pts = np.clip(dot_pts, -1.0, 1.0)
        angles = np.arccos(dot_pts)
        Zm[i + 1 :, i] = np.sum(angles, axis=0) / float(n_points)
    return Zm


def calc_sqtba_cpp(
    traj_lat: Sequence[float] | np.ndarray,
    traj_lon: Sequence[float] | np.ndarray,
    traj_sigma: Sequence[float] | np.ndarray,
    traj_pollutant: Sequence[float] | np.ndarray,
    traj_weight: Sequence[float] | np.ndarray,
    grid_lat: Sequence[float] | np.ndarray,
    grid_lon: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Port of ``src/sqtba.cpp::calc_sqtba_cpp``."""
    t_lat = np.asarray(traj_lat, dtype=np.float64)
    t_lon = np.asarray(traj_lon, dtype=np.float64)
    t_sig = np.asarray(traj_sigma, dtype=np.float64)
    t_pol = np.asarray(traj_pollutant, dtype=np.float64)
    t_wt = np.asarray(traj_weight, dtype=np.float64)
    g_lat = np.asarray(grid_lat, dtype=np.float64)
    g_lon = np.asarray(grid_lon, dtype=np.float64)

    n_grid = len(g_lat)
    deg_to_rad = math.pi / 180.0
    earth_radius = 6378.137
    km_per_deg = 111.32
    sigma_cutoff = 5.0

    g_lat_rad = g_lat * deg_to_rad
    g_lon_rad = g_lon * deg_to_rad
    sin_glat = np.sin(g_lat_rad)
    cos_glat = np.cos(g_lat_rad)

    Q = np.zeros(n_grid, dtype=np.float64)
    Q_c = np.zeros(n_grid, dtype=np.float64)

    for t in range(len(t_lat)):
        sigma_t = t_sig[t]
        inv_sig2 = 1.0 / (sigma_t * sigma_t)
        cutoff_deg = sigma_cutoff * sigma_t / km_per_deg

        lat_t = t_lat[t]
        lon_t = t_lon[t]
        lat_lo = lat_t - cutoff_deg
        lat_hi = lat_t + cutoff_deg
        lon_lo = lon_t - cutoff_deg
        lon_hi = lon_t + cutoff_deg

        g_start = int(np.searchsorted(g_lat, lat_lo, side="left"))
        g_end = int(np.searchsorted(g_lat, lat_hi, side="right"))
        if g_start >= g_end:
            continue

        glon_band = g_lon[g_start:g_end]
        lon_mask = (glon_band >= lon_lo) & (glon_band <= lon_hi)
        if not np.any(lon_mask):
            continue

        idx = np.nonzero(lon_mask)[0] + g_start
        sin_t = math.sin(lat_t * deg_to_rad)
        cos_t = math.cos(lat_t * deg_to_rad)
        lon_tr = lon_t * deg_to_rad

        cos_angle = sin_t * sin_glat[idx] + cos_t * cos_glat[idx] * np.cos(g_lon_rad[idx] - lon_tr)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        d_km = np.arccos(cos_angle) * earth_radius
        q = inv_sig2 * np.exp(-0.5 * d_km * d_km * inv_sig2)

        Q[idx] += q * t_wt[t]
        Q_c[idx] += q * t_pol[t] * t_wt[t]

    return {"Q": Q, "Q_c": Q_c}
