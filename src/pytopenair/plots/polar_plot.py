"""1:1 Python port of ``openair/R/polarPlot.R`` — bivariate polar plots with GAM/kernel smoothing."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence
import warnings

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import statsmodels.api as sm

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import (
    _r_pretty,
    cut_plot_breaks,
    resolve_break_opts,
    resolve_colour_opts,
)
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    add_openair_colorbar,
    add_openair_legend,
    annotate_compass_points,
    create_facet_figure,
    get_theme_col_na,
    get_theme_cols,
    labs_openair,
    resolve_compass_points,
)
from pytopenair.core.utilities import (
    check_key_position,
    check_numeric,
    check_prep,
    check_type,
    date_types,
    map_type,
    normalise_type,
)
from pytopenair.plots.wind_rose import _check_key_header, _groupby_cols, _is_na_scalar, _legend_loc_kw
from pytopenair.utils.cut_data import cutData

_CORRELATION_STATS = (
    "r",
    "slope",
    "intercept",
    "robust_slope",
    "robust_intercept",
    "quantile_slope",
    "quantile_intercept",
    "Pearson",
    "Spearman",
    "york_slope",
)

_SCALAR_STATS = (
    "mean",
    "median",
    "frequency",
    "max",
    "stdev",
    "weighted_mean",
    "percentile",
    "cpf",
    "nwr",
)


def exclude_too_far(
    g1: np.ndarray,
    g2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    dist: float,
) -> np.ndarray:
    """Exact port of ``mgcv::exclude.too.far``."""
    g1 = np.asarray(g1, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    d1 = np.asarray(d1, dtype=float)
    d2 = np.asarray(d2, dtype=float)

    mig1 = float(np.min(g1))
    mag1 = float(np.max(g1 - mig1))
    g1_s = (g1 - mig1) / mag1 if mag1 > 0 else np.zeros_like(g1)
    d1_s = (d1 - mig1) / mag1 if mag1 > 0 else np.zeros_like(d1)

    mig2 = float(np.min(g2))
    mag2 = float(np.max(g2 - mig2))
    g2_s = (g2 - mig2) / mag2 if mag2 > 0 else np.zeros_like(g2)
    d2_s = (d2 - mig2) / mag2 if mag2 > 0 else np.zeros_like(d2)

    tree = cKDTree(np.column_stack([d1_s, d2_s]))
    dists, _ = tree.query(np.column_stack([g1_s, g2_s]))
    return dists > dist


def _tps_eta(r: np.ndarray) -> np.ndarray:
    out = np.zeros_like(r, dtype=float)
    nz = r > 0.0
    out[nz] = (r[nz] ** 2) * np.log(r[nz]) / (8.0 * math.pi)
    return out


def fit_tprs_2d(
    u: np.ndarray,
    v: np.ndarray,
    y: np.ndarray,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    weights: np.ndarray | None = None,
    k: int = 100,
    se_fit: bool = False,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Fit Wood (2003) low-rank 2D Thin Plate Regression Spline with GCV."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n <= 6:
        return None

    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    valid = np.isfinite(u) & np.isfinite(v) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    u, v, y, w = u[valid], v[valid], y[valid], w[valid]
    n = len(y)
    if n <= 6:
        return None

    k_eff = min(int(k), n)
    if k_eff <= 5:
        return None

    pts = np.column_stack([u, v])
    E = _tps_eta(cdist(pts, pts))
    T = np.column_stack([np.ones(n), pts])

    eigvals, eigvecs = np.linalg.eigh(E)
    m_k = min(k_eff, n)
    idx = np.argsort(np.abs(eigvals))[::-1][:m_k]
    U_k = eigvecs[:, idx]
    D_k = np.diag(eigvals[idx])

    if U_k.shape[1] <= 3:
        return None

    Q_t, _ = np.linalg.qr(U_k.T @ T, mode="complete")
    Z = Q_t[:, 3:]
    if Z.shape[1] == 0:
        return None

    X_mat = np.column_stack([U_k @ D_k @ Z, T])
    S_sub = Z.T @ D_k @ Z
    S_sub = 0.5 * (S_sub + S_sub.T)
    p = X_mat.shape[1]
    S = np.zeros((p, p), dtype=float)
    S[: Z.shape[1], : Z.shape[1]] = S_sub

    sq_w = np.sqrt(w)
    Xw = X_mat * sq_w[:, None]
    yw = y * sq_w
    XtWX = Xw.T @ Xw
    XtWy = Xw.T @ yw
    eye_p = 1e-11 * np.eye(p)

    def _gcv(log_lam: float) -> float:
        lam = 10.0 ** log_lam
        M = XtWX + lam * S + eye_p
        try:
            L = np.linalg.cholesky(M)
            beta = np.linalg.solve(L.T, np.linalg.solve(L, XtWy))
            edf = float(np.trace(np.linalg.solve(L.T, np.linalg.solve(L, XtWX))))
        except np.linalg.LinAlgError:
            M_pinv = np.linalg.pinv(M)
            beta = M_pinv @ XtWy
            edf = float(np.trace(M_pinv @ XtWX))
        rss = float(np.sum((yw - Xw @ beta) ** 2))
        denom = max(n - edf, 1e-6)
        return (n * rss) / (denom ** 2)

    opt = minimize_scalar(_gcv, bounds=(-8.0, 8.0), method="bounded")
    lam_opt = 10.0 ** float(opt.x)
    M_opt = XtWX + lam_opt * S + eye_p
    try:
        L = np.linalg.cholesky(M_opt)
        M_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(p)))
    except np.linalg.LinAlgError:
        M_inv = np.linalg.pinv(M_opt)

    beta = M_inv @ XtWy
    pred_pts = np.column_stack([pred_u, pred_v])
    E_pred = _tps_eta(cdist(pred_pts, pts))
    T_pred = np.column_stack([np.ones(len(pred_u)), pred_pts])
    X_pred = np.column_stack([E_pred @ U_k @ Z, T_pred])
    pred = X_pred @ beta

    if not se_fit:
        return pred, None

    edf = float(np.trace(M_inv @ XtWX))
    rss = float(np.sum((yw - Xw @ beta) ** 2))
    sigma2 = rss / max(n - edf, 1.0)
    V_b = sigma2 * M_inv
    var_pred = np.sum((X_pred @ V_b) * X_pred, axis=1)
    se = np.sqrt(np.maximum(var_pred, 0.0))
    return pred, se


def interp_grid(
    input_u: np.ndarray,
    input_v: np.ndarray,
    z: np.ndarray,
    n: int = 201,
) -> pd.DataFrame:
    """Bilinear interpolation from coarse ``51 x 51`` GAM grid to ``n x n``."""
    u_uniq = np.sort(np.unique(input_u))
    v_uniq = np.sort(np.unique(input_v))
    nu, nv = len(u_uniq), len(v_uniq)
    Z_mat = np.asarray(z, dtype=float).reshape(nu, nv, order="F")

    rgi = RegularGridInterpolator((u_uniq, v_uniq), Z_mat, method="linear", bounds_error=False, fill_value=np.nan)
    gu = np.linspace(u_uniq[0], u_uniq[-1], n)
    gv = np.linspace(v_uniq[0], v_uniq[-1], n)
    uu = np.tile(gu, n)
    vv = np.repeat(gv, n)
    res_interp = rgi(np.column_stack([uu, vv]))
    return pd.DataFrame({"u": uu, "v": vv, "z": res_interp})


def _gauss_dens(x: np.ndarray, y: np.ndarray, mx: float, my: float, sx: float, sy: float) -> np.ndarray:
    return (1.0 / (2.0 * math.pi * sx * sy)) * np.exp(
        -0.5 * (((x - mx) ** 2) / (sx ** 2) + ((y - my) ** 2) / (sy ** 2))
    )


def _wrank(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    n = len(x)
    ord_idx = np.argsort(x, kind="mergesort")
    rord = np.argsort(ord_idx, kind="mergesort")
    xp = x[ord_idx]
    wp = w[ord_idx]
    rnk = np.empty(n, dtype=float)
    t1 = 0.0
    t2 = 0.0
    cnt = 0
    for i in range(n - 1):
        t2 += wp[i]
        cnt += 1
        if xp[i + 1] != xp[i]:
            rnki = t1 + (cnt + 1) / (2.0 * cnt) * t2
            rnk[i - cnt + 1 : i + 1] = rnki
            t1 += t2
            t2 = 0.0
            cnt = 0
    cnt += 1
    t2 += wp[n - 1]
    rnki = t1 + (cnt + 1) / (2.0 * cnt) * t2
    rnk[n - cnt : n] = rnki
    return rnk[rord]


def _cont_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray, method: str = "Pearson") -> float:
    if method.lower() == "spearman":
        x = _wrank(x, w)
        y = _wrank(y, w)
    w_sum = float(np.sum(w))
    if w_sum == 0:
        return np.nan
    xb = float(np.sum(w * x) / w_sum)
    yb = float(np.sum(w * y) / w_sum)
    num = float(np.sum(w * (x - xb) * (y - yb)))
    den = math.sqrt(float(np.sum(w * (x - xb) ** 2) * np.sum(w * (y - yb) ** 2)))
    return num / den if den > 0 else np.nan


def _weighted_huber_rlm(x: np.ndarray, y: np.ndarray, w: np.ndarray, k_huber: float = 1.345, max_iter: int = 25) -> tuple[float, float]:
    X = np.column_stack([np.ones(len(x)), x])
    sqw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sqw[:, None], y * sqw, rcond=None)
    for _ in range(max_iter):
        resid = y - X @ beta
        med = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med))) / 0.6745
        if mad <= 1e-12:
            break
        u = np.abs(resid) / (k_huber * mad)
        psi_w = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
        tot_sqw = np.sqrt(w * psi_w)
        beta_new, *_ = np.linalg.lstsq(X * tot_sqw[:, None], y * tot_sqw, rcond=None)
        if np.max(np.abs(beta_new - beta)) < 1e-7:
            beta = beta_new
            break
        beta = beta_new
    return float(beta[0]), float(beta[1])


def _york_fit(x: np.ndarray, y: np.ndarray, x_std: np.ndarray, y_std: np.ndarray, w: np.ndarray) -> float:
    if np.sum(~np.isnan(x)) < 3 or np.sum(~np.isnan(y)) < 3:
        return np.nan
    X = np.column_stack([np.ones(len(x)), x])
    b0 = float(np.linalg.lstsq(X, y, rcond=None)[0][1])
    xs = x_std / w
    ys = y_std / w
    Xw = 1.0 / (xs ** 2)
    Yw = 1.0 / (ys ** 2)
    b = b0
    tol = 1e-7
    for _ in range(100):
        b_old = b
        Wi = (Xw * Yw) / ((b ** 2) * Yw + Xw)
        sum_wi = float(np.nansum(Wi))
        if sum_wi == 0 or not np.isfinite(sum_wi):
            return np.nan
        Xbar = float(np.nansum(Wi * x) / sum_wi)
        Ybar = float(np.nansum(Wi * y) / sum_wi)
        Ui = x - Xbar
        Vi = y - Ybar
        Bi = Wi * ((Ui / Yw) + (b * Vi / Xw))
        sum_top = float(np.nansum(Bi * Wi * Vi))
        sum_bot = float(np.nansum(Bi * Wi * Ui))
        if sum_bot == 0 or not np.isfinite(sum_top / sum_bot):
            return np.nan
        b = sum_top / sum_bot
        if abs(b - b_old) <= tol:
            break
    return float(b)


def _calc_weighted_stat(
    ws1: float,
    wd1: float,
    df: pd.DataFrame,
    statistic: str,
    x_col: str,
    wd_col: str,
    pol1: str,
    pol2: str,
    ws_spread: float,
    wd_spread: float,
    tau: float,
    x_error: str | None,
    y_error: str | None,
) -> float:
    ws_cent = df[x_col].to_numpy(dtype=float) - ws1
    wd_cent = df[wd_col].to_numpy(dtype=float) - wd1
    wd_cent = np.where(wd_cent < -180.0, wd_cent + 360.0, wd_cent)
    w = _gauss_dens(ws_cent, wd_cent, 0.0, 0.0, ws_spread, wd_spread)
    w_max = float(np.max(w)) if len(w) else 0.0
    if w_max <= 0:
        return np.nan
    w = w / w_max
    keep = w > 0.001
    if int(np.sum(keep)) < 100:
        return np.nan

    y = df[pol1].to_numpy(dtype=float)[keep]
    x = df[pol2].to_numpy(dtype=float)[keep]
    wk = w[keep]

    if statistic in ("r", "Pearson", "Spearman"):
        meth = "Pearson" if statistic == "r" else statistic
        return _cont_corr(y, x, wk, method=meth)
    if statistic in ("slope", "intercept"):
        X = np.column_stack([np.ones(len(x)), x])
        sqw = np.sqrt(wk)
        beta, *_ = np.linalg.lstsq(X * sqw[:, None], y * sqw, rcond=None)
        return float(beta[1] if statistic == "slope" else beta[0])
    if statistic in ("robust_slope", "robust_intercept"):
        inter, slp = _weighted_huber_rlm(x, y, wk)
        return slp if statistic == "robust_slope" else inter
    if statistic in ("quantile_slope", "quantile_intercept"):
        try:
            X = np.column_stack([np.ones(len(x)), x])
            res = sm.QuantReg(y * wk, X * wk[:, None]).fit(q=tau, max_iter=1000)
            return float(res.params[1] if statistic == "quantile_slope" else res.params[0])
        except Exception:
            return np.nan
    if statistic == "york_slope":
        if x_error is None or y_error is None:
            return np.nan
        xs = df[x_error].to_numpy(dtype=float)[keep]
        ys = df[y_error].to_numpy(dtype=float)[keep]
        return _york_fit(x, y, xs, ys, wk)
    return np.nan


def _build_color_norm(trans: bool | str, limits: Sequence[float] | None, vals: np.ndarray) -> mcolors.Normalize:
    vmin = float(limits[0]) if limits is not None else float(np.nanmin(vals))
    vmax = float(limits[1]) if limits is not None else float(np.nanmax(vals))
    if vmin == vmax:
        vmax = vmin + 1e-6

    if trans is True or (isinstance(trans, str) and trans in ("log", "log10")):
        vmin_pos = max(vmin, 1e-6)
        vmax_pos = max(vmax, vmin_pos * 10.0)
        return mcolors.LogNorm(vmin=vmin_pos, vmax=vmax_pos, clip=True)
    if isinstance(trans, str) and trans == "sqrt":
        return mcolors.PowerNorm(gamma=0.5, vmin=max(0.0, vmin), vmax=max(vmax, 1e-6), clip=True)
    return mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)


def polarPlot(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    x: str = "ws",
    wd: str = "wd",
    type: str | Sequence[str] | None = None,
    statistic: str = "mean",
    limits: Sequence[float] | None = None,
    breaks: int | float | Sequence[float] | dict[str, Any] | None = None,
    trans: bool | str = False,
    exclude_missing: bool = True,
    uncertainty: bool = False,
    percentile: float | Sequence[float] | None = None,
    cols: Any = "default",
    theme: str | ThemeConfig | None = "default",
    weights: Sequence[float] = (0.25, 0.5, 0.75),
    min_bin: int = 1,
    col_na: str = "grey",
    upper: float | None = None,
    angle_scale: float = 315,
    compass_points: int = 4,
    units: str | None = None,
    force_positive: bool = True,
    k: int = 100,
    normalise: bool = False,
    key_title: str | None = None,
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    auto_text: bool = True,
    ws_spread: float = 1.5,
    wd_spread: float = 5.0,
    x_error: str | None = None,
    y_error: str | None = None,
    kernel: str = "gaussian",
    formula_label: bool = True,
    tau: float = 0.5,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Bivariate polar plot with thin-plate spline / kernel smoothing (port of ``openair::polarPlot``)."""
    del kernel, units
    type_list = normalise_type(type)
    resolve_compass_points(compass_points)
    pol_list = [pollutant] if isinstance(pollutant, str) else list(pollutant)

    if statistic == "percentile" and (percentile is None or _is_na_scalar(percentile[0] if isinstance(percentile, (list, tuple, np.ndarray)) else percentile)):
        warnings.warn("`percentile` value missing, using 50.", UserWarning, stacklevel=2)
        percentile = 50.0
    if statistic == "cpf" and (percentile is None or _is_na_scalar(percentile[0] if isinstance(percentile, (list, tuple, np.ndarray)) else percentile)):
        warnings.warn("`percentile` value missing, using 75.", UserWarning, stacklevel=2)
        percentile = 75.0

    stat_norm = re.sub(r"[. ]", "_", statistic)
    if stat_norm == "std":
        stat_norm = "stdev"
    elif stat_norm == "robust":
        stat_norm = "robust_slope"

    if stat_norm in _CORRELATION_STATS and len(pol_list) != 2:
        raise ValueError(f"Correlation `statistic` {statistic!r} requires two pollutants.")

    check_type(type_list, max_types=2)

    if uncertainty:
        type_list = None
    if uncertainty and len(pol_list) > 1:
        raise ValueError("Can only have one `pollutant` when `uncertainty = True`.")

    if stat_norm not in (*_SCALAR_STATS, *_CORRELATION_STATS):
        raise ValueError(f"`statistic` {statistic!r} not recognised.")

    if len(weights) != 3:
        raise ValueError("`weights` should be of length 3.")

    key_position = check_key_position(key_position, key)

    if cols == "default":
        cols = get_theme_cols(cols, theme, "seq")
    if col_na == "grey":
        col_na = get_theme_col_na(col_na, theme)

    extra_args = dict(kwargs)
    col_na = extra_args.get("mis_col", extra_args.get("mis.col", col_na))
    annotate = bool(extra_args.get("annotate", True))
    break_opts = resolve_break_opts(breaks, extra_args)
    cluster_mode = bool(extra_args.get("cluster", False))

    key_header = stat_norm
    key_footer = ", ".join(pol_list)

    vars_req = [wd, x] + pol_list
    if stat_norm == "york_slope":
        if x_error is None or y_error is None:
            raise ValueError("`x_error` and `y_error` must be supplied for `york_slope`.")
        vars_req.extend([x_error, y_error])
    if type_list and any(t in date_types for t in type_list):
        vars_req.append("date")

    mydata = check_prep(
        mydata,
        vars_req,
        type_list,
        remove_negative_ws=(x == "ws"),
        ws=x,
        wd=wd,
        require_data=True,
    )
    mydata = check_numeric(mydata, [v for v in vars_req if v != "date"])
    mydata = mydata.dropna().reset_index(drop=True)

    neg_prop = float((mydata[pol_list].to_numpy() < 0).sum()) / max(len(mydata), 1)
    if neg_prop > 0.1 and force_positive:
        warnings.warn(">10% negative data detected, set `force_positive = False`?", UserWarning, stacklevel=2)

    radial_scale = (float(mydata[x].min()), float(mydata[x].max()))
    mydata[x] = mydata[x] - radial_scale[0]

    if len(pol_list) > 1 and stat_norm not in _CORRELATION_STATS:
        if type_list and len(type_list) > 1:
            warnings.warn(f"Only `type` {type_list[0]!r} will be used.", UserWarning, stacklevel=2)
            type_list = [type_list[0]]
        id_vars = [c for c in mydata.columns if c not in pol_list]
        mydata = mydata.melt(id_vars=id_vars, value_vars=pol_list, var_name="variable", value_name="value")
        mydata["variable"] = pd.Categorical(mydata["variable"], categories=pol_list, ordered=True)
        pol_use: str | list[str] = "value"
        type_list = (type_list or []) + ["variable"]
    else:
        pol_use = pol_list[0] if len(pol_list) == 1 else pol_list

    cut_kwargs = {k2: v2 for k2, v2 in extra_args.items() if k2 in ("hemisphere", "latitude", "longitude", "local_tz", "wd_res", "start_day", "start_season", "n_levels")}
    mydata = cutData(mydata, type_list, **cut_kwargs)

    max_ws = float(mydata[x].max())
    min_ws = float(mydata[x].min())
    if _is_na_scalar(upper):
        upper_val = max_ws
        clip_circle = False
    else:
        upper_val = float(upper)  # type: ignore[arg-type]
        clip_circle = True

    int_n = 51
    wd_vals = mydata[wd].to_numpy(dtype=float)
    if np.all(np.round(wd_vals) % 10 == 0):
        wd_int = 10.0
    elif stat_norm.upper() == "NWR":
        wd_int = 2.0
    else:
        wd_int = 5.0

    ws_bins = 40 if stat_norm.upper() == "NWR" else 30
    k_use = 200 if stat_norm == "nwr" else int(k)

    ws_seq = np.linspace(min_ws, max_ws, ws_bins)
    wd_seq = np.arange(wd_int, 360.0 + 1e-9, wd_int)
    ws_grid = np.tile(ws_seq, len(wd_seq))
    wd_grid = np.repeat(wd_seq, len(ws_seq))
    u_vec = ws_grid * np.sin(np.pi * wd_grid / 180.0)
    v_vec = ws_grid * np.cos(np.pi * wd_grid / 180.0)

    g_uv = np.linspace(-upper_val, upper_val, int_n)
    input_u = np.tile(g_uv, int_n)
    input_v = np.repeat(g_uv, int_n)

    Pval: Any = None
    sub_caption: str | None = None
    stat_eff = stat_norm

    if stat_norm == "cpf":
        pct_seq = [float(p) for p in percentile] if isinstance(percentile, (list, tuple, np.ndarray)) else [float(percentile)]  # type: ignore[union-attr]
        pol_vals = mydata[pol_use].to_numpy(dtype=float)  # type: ignore[index]
        if len(pct_seq) > 1:
            stat_eff = "cpfi"
            if len(pct_seq) == 3:
                mean_v = float(np.nanmean(pol_vals))
                if pct_seq[2] < 0:
                    Pval = pct_seq[:2]
                else:
                    sub_vals = pol_vals[pol_vals >= mean_v * pct_seq[2]]
                    Pval = np.nanquantile(sub_vals, [pct_seq[0] / 100.0, pct_seq[1] / 100.0])
            else:
                Pval = np.nanquantile(pol_vals, [pct_seq[0] / 100.0, pct_seq[1] / 100.0])
            sub_caption = f"CPF ({Pval[0]:.2g} to {Pval[1]:.2g})"
        else:
            Pval = float(np.nanquantile(pol_vals, pct_seq[0] / 100.0))
            sub_caption = f"CPF at the {pct_seq[0]:g}th percentile (={Pval:.2g})"
            if not formula_label:
                sub_caption = None
    elif formula_label and ("slope" in stat_norm or "intercept" in stat_norm) and len(pol_list) == 2:
        sub_caption = f"Formula: {pol_list[0]} = m.{pol_list[1]} + c"

    if annotate:
        sub_caption = f"Radial axis shows {x}" + (f"\n{sub_caption}" if sub_caption else "")

    wd_brks = np.arange(0.0, 360.0 + 1e-9, wd_int)
    ws_brks = np.linspace(0.0, max_ws, ws_bins + 1)

    def _prepare_grid(df_sub: pd.DataFrame, min_bin_use: int) -> pd.DataFrame:
        wd_cat = pd.cut(
            wd_int * np.ceil(df_sub[wd].to_numpy(dtype=float) / wd_int - 0.5),
            bins=wd_brks,
            include_lowest=True,
        )
        x_cat = pd.cut(df_sub[x].to_numpy(dtype=float), bins=ws_brks, include_lowest=True)

        if stat_eff not in (*_CORRELATION_STATS, "nwr"):
            p_col = str(pol_use)
            if stat_eff == "frequency":
                agg_fn = lambda s: float(s.notna().sum())
            elif stat_eff == "mean":
                agg_fn = lambda s: float(np.nanmean(s)) if len(s.dropna()) else np.nan
            elif stat_eff == "median":
                agg_fn = lambda s: float(np.nanmedian(s)) if len(s.dropna()) else np.nan
            elif stat_eff == "max":
                agg_fn = lambda s: float(np.nanmax(s)) if len(s.dropna()) else np.nan
            elif stat_eff == "stdev":
                agg_fn = lambda s: float(np.nanstd(s, ddof=1)) if len(s.dropna()) > 1 else np.nan
            elif stat_eff == "cpf":
                agg_fn = lambda s: float(np.sum(s > Pval) / len(s)) if len(s) else np.nan
            elif stat_eff == "cpfi":
                agg_fn = lambda s: float(np.sum((s > Pval[0]) & (s <= Pval[1])) / len(s)) if len(s) else np.nan
            elif stat_eff == "weighted_mean":
                n_tot = len(df_sub)
                agg_fn = lambda s: float(np.mean(s) * len(s) / n_tot) if len(s) else np.nan
            elif stat_eff == "percentile":
                pct_val = float(percentile[0] if isinstance(percentile, (list, tuple, np.ndarray)) else percentile)  # type: ignore[index]
                agg_fn = lambda s: float(np.nanquantile(s, pct_val / 100.0)) if len(s.dropna()) else np.nan
            else:
                agg_fn = lambda s: np.nan

            grp = df_sub.groupby([wd_cat, x_cat], observed=False)[p_col]
            binned = grp.apply(agg_fn).to_numpy(dtype=float, copy=True)
        elif stat_eff.upper() == "NWR":
            p_col = str(pol_use)
            ws_d = ws_grid[:, None] - df_sub[x].to_numpy(dtype=float)[None, :]
            wd_d = wd_grid[:, None] - df_sub[wd].to_numpy(dtype=float)[None, :]
            wd_d = np.where(wd_d < -180.0, wd_d + 360.0, wd_d)
            W_nwr = _gauss_dens(ws_d, wd_d, 0.0, 0.0, ws_spread, wd_spread)
            row_sums = np.sum(W_nwr, axis=1)
            binned = np.where(row_sums > 0, (W_nwr @ df_sub[p_col].to_numpy(dtype=float)) / row_sums, np.nan)
        else:
            p1, p2 = pol_list[0], pol_list[1]
            binned = np.array(
                [
                    _calc_weighted_stat(
                        ws1, wd1, df_sub, stat_eff, x, wd, p1, p2, ws_spread, wd_spread, tau, x_error, y_error
                    )
                    for ws1, wd1 in zip(ws_grid, wd_grid)
                ],
                dtype=float,
            )
            binned[np.isinf(binned)] = np.nan

        p1_col = pol_list[0] if isinstance(pol_use, list) else str(pol_use)
        binned_len = df_sub.groupby([wd_cat, x_cat], observed=False)[p1_col].count().to_numpy(dtype=float, copy=True)

        W = np.ones_like(binned, dtype=float)
        W[binned_len == 1] *= float(weights[0])
        W[binned_len == 2] *= float(weights[1])
        W[binned_len == 3] *= float(weights[2])

        low_mask = binned_len < min_bin_use
        binned[low_mask] = np.nan
        binned_len[low_mask] = np.nan

        n_pow = 0.5 if force_positive else 1.0
        y_fit = np.where(binned >= 0, binned ** n_pow, np.nan) if n_pow == 0.5 else binned.copy()
        n_out = 101 if cluster_mode else 201
        local_excl = exclude_missing

        if not uncertainty:
            fit_res = fit_tprs_2d(u_vec, v_vec, y_fit, input_u, input_v, weights=W, k=k_use, se_fit=False)
            if fit_res is not None:
                pred_raw, _ = fit_res
                pred = pred_raw ** (1.0 / n_pow)
                res_df = interp_grid(input_u, input_v, pred, n=n_out)
            else:
                res_df = pd.DataFrame({"u": u_vec, "v": v_vec, "z": binned})
                local_excl = False
                warnings.warn(
                    f"Not enough data to fit surface. Try reducing `k` (< {k_use}) or using `statistic='nwr'`.",
                    UserWarning,
                    stacklevel=3,
                )
        else:
            fit_se = fit_tprs_2d(u_vec, v_vec, y_fit, input_u, input_v, weights=binned_len, k=k_use, se_fit=True)
            fit_unw = fit_tprs_2d(u_vec, v_vec, y_fit, input_u, input_v, weights=None, k=k_use, se_fit=False)
            if fit_se is None or fit_unw is None:
                raise ValueError("Not enough data to fit uncertainty surface.")
            _, se_vals = fit_se
            pred_c, _ = fit_unw
            uncer = 2.0 * se_vals  # type: ignore[operator]
            lower_p = (pred_c - uncer) ** (1.0 / n_pow)
            upper_p = (pred_c + uncer) ** (1.0 / n_pow)
            pred_p = pred_c ** (1.0 / n_pow)
            df_pred = interp_grid(input_u, input_v, pred_p, n=n_out).assign(uncertainty="prediction")
            df_lo = interp_grid(input_u, input_v, lower_p, n=n_out).assign(uncertainty="lower uncertainty")
            df_hi = interp_grid(input_u, input_v, upper_p, n=n_out).assign(uncertainty="upper uncertainty")
            res_df = pd.concat([df_pred, df_lo, df_hi], ignore_index=True)

        if local_excl:
            g_out = np.linspace(-upper_val, upper_val, n_out)
            uu_out = np.tile(g_out, n_out)
            vv_out = np.repeat(g_out, n_out)
            valid_pts = np.isfinite(u_vec) & np.isfinite(v_vec) & np.isfinite(binned_len)
            ind = exclude_too_far(uu_out, vv_out, u_vec[valid_pts], v_vec[valid_pts], dist=0.05)
            if "uncertainty" in res_df.columns:
                ind_full = np.tile(ind, 3)
                res_df.loc[ind_full, "z"] = np.nan
            else:
                res_df.loc[ind, "z"] = np.nan

        return res_df

    if min_bin > 1:
        res1 = map_type(mydata, type_list, lambda df_s: _prepare_grid(df_s, 0), row_bind=True)
        res = map_type(mydata, type_list, lambda df_s: _prepare_grid(df_s, min_bin), row_bind=True)
        res["miss"] = res1["z"]
    else:
        res = map_type(mydata, type_list, lambda df_s: _prepare_grid(df_s, min_bin), row_bind=True)

    if stat_eff in ("cpf", "cpfi"):
        res.loc[res["z"] > 1.0, "z"] = 1.0

    if clip_circle:
        r_dist = np.sqrt(res["u"].to_numpy(dtype=float) ** 2 + res["v"].to_numpy(dtype=float) ** 2)
        res.loc[r_dist > upper_val, "z"] = np.nan

    if normalise:
        if type_list:
            res["z"] = res["z"] / res.groupby(_groupby_cols(type_list), observed=True)["z"].transform("mean")
        else:
            res["z"] = res["z"] / float(res["z"].mean())
        key_footer = "normalised level"

    if stat_eff in ("r", "Pearson", "Spearman"):
        key_footer = f"corr({pol_list[0]}, {pol_list[1]})"
        res.loc[res["z"] > 1.0, "z"] = 1.0
        res.loc[res["z"] < -1.0, "z"] = -1.0

    if ("slope" in stat_eff or "intercept" in stat_eff) and len(pol_list) == 2:
        key_footer = "m"

    if key_title is None:
        header_map = {
            "nwr": "NWR",
            "weighted_mean": "weighted mean",
            "percentile": f"{percentile}th percentile",
            "cpf": "CPF probability",
            "cpfi": "CPF probability",
            "r": "Pearson correlation",
            "Pearson": "Pearson correlation",
            "Spearman": "Spearman correlation",
            "robust_slope": "robust slope",
            "robust_intercept": "robust intercept",
            "york_slope": "York regression slope",
            "quantile_slope": f"quantile slope (tau: {tau})",
            "quantile_intercept": f"quantile intercept (tau: {tau})",
        }
        key_header = header_map.get(key_header, key_header)
        sep_kt = " " if key_position in ("top", "bottom") else "\n"
        key_title = f"{key_header}{sep_kt}{key_footer}"

    key_title = _check_key_header(key_title, extra_args)

    if uncertainty:
        type_list = ["uncertainty"]
        if "nrow" not in extra_args and "ncol" not in extra_args:
            extra_args["ncol"] = 3
            extra_args["nrow"] = 1

    # Restore polar coordinates
    plot_data = res.copy()
    plot_data["x"] = np.sqrt(plot_data["u"].to_numpy(dtype=float) ** 2 + plot_data["v"].to_numpy(dtype=float) ** 2)
    wd_calc = 270.0 - np.degrees(np.arctan2(plot_data["v"].to_numpy(dtype=float), plot_data["u"].to_numpy(dtype=float)))
    plot_data["wd"] = (wd_calc + 180.0) % 360.0

    if not exclude_missing:
        plot_data = plot_data[plot_data["x"] <= upper_val].copy()

    if "miss" in plot_data.columns:
        plot_data = plot_data[~(plot_data["z"].isna() & plot_data["miss"].isna())].drop(columns=["miss"]).copy()
    else:
        plot_data = plot_data[plot_data["z"].notna()].copy()

    span_old = radial_scale[1] - radial_scale[0]
    if span_old > 0:
        plot_data["x"] = radial_scale[0] + plot_data["x"] * (radial_scale[1] - radial_scale[0]) / span_old
    else:
        plot_data["x"] = radial_scale[0] + plot_data["x"]

    if limits is not None and not (isinstance(limits, (list, tuple, np.ndarray)) and len(limits) == 2):
        limits = None

    categorical = break_opts["breaks"] is not None
    if categorical:
        plot_data["z"] = cut_plot_breaks(plot_data["z"], break_opts)

    plot_data = plot_data.reset_index(drop=True)
    plot_data.attrs["radial_scale"] = list(radial_scale)

    # Render Matplotlib Figure
    panels = None
    if type_list:
        panel_keys = list(plot_data.groupby(_groupby_cols(type_list), observed=True, sort=True).groups.keys())
        panels = [str(pk) if not isinstance(pk, tuple) else " | ".join(map(str, pk)) for pk in panel_keys]

    wd_res = int(extra_args.get("wd_res", extra_args.get("wd.res", 8)))
    wd_layout = bool(type_list and "wd" in type_list)
    fig, axes_map, cfg = create_facet_figure(
        panels=panels,
        nrow=extra_args.get("nrow"),
        ncol=extra_args.get("ncol"),
        wd_layout=wd_layout,
        wd_res=wd_res,
        coord="radial",
        theme=theme,
        key_position=key_position,
        extra_args=extra_args,
        auto_text=auto_text,
    )

    x_vals = plot_data["x"].to_numpy(dtype=float)
    r_pretty = _r_pretty(float(np.nanmin(x_vals)), float(np.nanmax(x_vals)), n=6) if len(x_vals) else np.array([0.0, 1.0])
    r_lim_max = float(upper_val + radial_scale[0]) if clip_circle else float(np.max(r_pretty))
    r_lim_min = float(np.min(r_pretty))

    if categorical:
        cats = list(plot_data["z"].cat.categories)
        pal_cols = resolve_colour_opts(cols, n=len(cats))
        col_map = {c: pal_cols[i] for i, c in enumerate(cats)}
        na_mpl = _r_color_to_mpl(col_na)
    else:
        pal_cols = resolve_colour_opts(cols, n=100)
        cmap = mcolors.LinearSegmentedColormap.from_list("openair_polar", pal_cols).with_extremes(
            bad=_r_color_to_mpl(col_na)
        )
        z_valid = plot_data["z"].dropna().to_numpy(dtype=float)
        norm_c = _build_color_norm(trans, limits, z_valid if len(z_valid) else np.array([0.0, 1.0]))

    for p_key, ax in axes_map.items():
        if type_list:
            mask = (
                plot_data[type_list[0]].astype(str) == p_key
                if len(type_list) == 1
                else plot_data[type_list].astype(str).agg(" | ".join, axis=1) == p_key
            )
            sub = plot_data[mask]
        else:
            sub = plot_data

        thetas = np.deg2rad(sub["wd"].to_numpy(dtype=float))
        radii = sub["x"].to_numpy(dtype=float)

        if categorical:
            c_arr = [col_map.get(v, na_mpl) if pd.notna(v) else na_mpl for v in sub["z"]]
            ax.scatter(thetas, radii, c=c_arr, s=9, marker="o", edgecolors="none", zorder=2)
        else:
            z_arr = sub["z"].to_numpy(dtype=float)
            na_mask = np.isnan(z_arr)
            if na_mask.any():
                ax.scatter(thetas[na_mask], radii[na_mask], c=_r_color_to_mpl(col_na), s=9, marker="o", edgecolors="none", zorder=2)
            ok = ~na_mask
            if ok.any():
                ax.scatter(thetas[ok], radii[ok], c=z_arr[ok], cmap=cmap, norm=norm_c, s=9, marker="o", edgecolors="none", zorder=2)

        ax.set_ylim(r_lim_min, r_lim_max)
        ax.set_yticks(r_pretty[(r_pretty >= r_lim_min) & (r_pretty <= r_lim_max)])
        ax.set_rlabel_position(angle_scale)
        ax.tick_params(axis="y", labelsize=cfg.base_size * 0.78)
        if annotate:
            annotate_compass_points(ax, size=cfg.base_size * 0.9, theme=theme, points=compass_points)
        else:
            ax.set_xticks([])

    if categorical:
        handles = [mpatches.Patch(facecolor=pal_cols[i], edgecolor="none") for i in range(len(cats))]
        add_openair_legend(
            fig,
            handles,
            cats,
            key_position=key_position,
            title=key_title,
            reverse=True,
            ncol=key_columns,
            theme=theme,
            auto_text=auto_text,
            **_legend_loc_kw(key_position),
        )
    else:
        sm_bar = plt.cm.ScalarMappable(cmap=cmap, norm=norm_c)
        sm_bar.set_array([])
        add_openair_colorbar(
            fig,
            sm_bar,
            axes=list(axes_map.values()),
            key_position=key_position,
            title=key_title,
            theme=theme,
            auto_text=auto_text,
        )

    labs = labs_openair(extra_args, auto_text=auto_text, caption=sub_caption)
    if labs["caption"] is not None:
        fig.text(0.5, 0.01, labs["caption"], ha="center", va="bottom", fontsize=cfg.base_size * 0.8, color=cfg.caption_color)

    return OpenairResult(plot=fig, data=plot_data, call="polarPlot")


__all__ = ["polarPlot", "exclude_too_far", "interp_grid", "fit_tprs_2d"]
