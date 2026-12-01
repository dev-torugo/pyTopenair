"""1:1 Python ports of ``polarFreq.R``, ``polarAnnulus.R``, ``polarCluster.R``, ``polarDiff.R``, and ``percentileRose.R``."""

from __future__ import annotations

import math
from typing import Any, Sequence
import warnings

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline, CubicSpline
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from pytopenair.core.colors import openColors
from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import (
    _r_pretty,
    cut_plot_breaks,
    get_labels_from_breaks,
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
    resolve_linetype,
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
from pytopenair.plots.polar_plot import _build_color_norm, exclude_too_far, polarPlot
from pytopenair.plots.wind_rose import (
    _apply_offset_rorigin,
    _check_key_header,
    _groupby_cols,
    _is_na_scalar,
    _legend_loc_kw,
)
from pytopenair.utils.cut_data import cutData


# =============================================================================
# polarFreq
# =============================================================================

def polarFreq(
    mydata: pd.DataFrame,
    pollutant: str | None = None,
    ws: str = "ws",
    wd: str = "wd",
    statistic: str = "frequency",
    ws_int: float = 1.0,
    wd_nint: int = 36,
    grid_line: float = 5.0,
    limits: Sequence[float] | None = None,
    breaks: int | float | Sequence[float] | dict[str, Any] | None = None,
    trans: bool | str = "sqrt",
    cols: Any = "default",
    theme: str | ThemeConfig | None = "default",
    type: str | Sequence[str] | None = None,
    min_bin: int = 1,
    ws_upper: float | None = None,
    angle_scale: float = 45.0,
    compass_points: int = 4,
    offset: float = 10.0,
    border_col: str = "transparent",
    key_title: str | None = None,
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Plot wind speed/direction frequencies and pollutant statistics in polar bins."""
    type_list = normalise_type(type)
    key_position = check_key_position(key_position, key)
    resolve_compass_points(compass_points)

    if cols == "default":
        cols = get_theme_cols(cols, theme, "seq")

    vars_req = [wd, ws]
    if type_list and any(t in date_types for t in type_list):
        vars_req.append("date")

    wd_int = 360.0 / round(wd_nint)
    check_type(type_list, max_types=2)
    extra_args = dict(kwargs)
    break_opts = resolve_break_opts(breaks, extra_args)

    if pollutant is not None:
        vars_req.append(pollutant)

    mydata = check_prep(mydata, vars_req, type_list, ws=ws, wd=wd, require_data=True)
    mydata = check_numeric(mydata, [wd, ws] + ([pollutant] if pollutant is not None else []))

    mydata = mydata.copy()
    mydata.loc[mydata[ws] == 0, ws] = mydata.loc[mydata[ws] == 0, ws] + 0.0001
    mydata = mydata.dropna().reset_index(drop=True)

    cut_kwargs = {k2: v2 for k2, v2 in extra_args.items() if k2 in ("hemisphere", "latitude", "longitude", "local_tz", "wd_res", "start_day", "start_season", "n_levels")}
    mydata = cutData(mydata, type_list, **cut_kwargs)

    if statistic == "frequency" and pollutant is not None:
        warnings.warn(
            "`statistic = 'frequency'` is incompatible with a defined `pollutant`. Setting `statistic` to 'mean'.",
            UserWarning,
            stacklevel=2,
        )
        statistic = "mean"

    if statistic != "frequency" and pollutant is None:
        raise ValueError("No `pollutant` chosen. Please choose a `pollutant`, e.g., `pollutant='nox'`.")

    if key_title is None:
        key_title = f"{statistic} {pollutant}" if pollutant is not None else statistic
    key_title = _check_key_header(key_title, extra_args)
    key_title = str(key_title).replace("weighted.mean", "contribution (%)")

    mydata["wd"] = wd_int * np.ceil(mydata[wd].to_numpy(dtype=float) / wd_int - 0.5)

    def _prepare_grid(df_sub: pd.DataFrame) -> pd.DataFrame:
        df_s = df_sub.copy()
        df_s.loc[df_s["wd"] == 360, "wd"] = 0.0
        wd_vals = np.sort(df_s["wd"].unique())
        ws_b = ws_int * np.ceil(df_s[ws].to_numpy(dtype=float) / ws_int)
        df_s["_ws_bin"] = ws_b
        ws_vals = np.sort(np.unique(ws_b))

        target_col = ws if statistic == "frequency" else str(pollutant)
        grp = df_s.groupby(["wd", "_ws_bin"], observed=True)[target_col]

        if statistic == "frequency":
            agg_s = grp.apply(lambda s: float(s.notna().sum()))
        elif statistic == "mean":
            agg_s = grp.apply(lambda s: float(np.nanmean(s)) if len(s.dropna()) else np.nan)
        elif statistic == "median":
            agg_s = grp.apply(lambda s: float(np.nanmedian(s)) if len(s.dropna()) else np.nan)
        elif statistic == "max":
            agg_s = grp.apply(lambda s: float(np.nanmax(s)) if len(s.dropna()) else np.nan)
        elif statistic == "stdev":
            agg_s = grp.apply(lambda s: float(np.nanstd(s, ddof=1)) if len(s.dropna()) > 1 else np.nan)
        elif statistic == "weighted.mean":
            n_tot = len(df_s)
            agg_s = grp.apply(lambda s: float(np.mean(s) * len(s) / n_tot) if len(s) else np.nan)
            tot_w = float(agg_s.sum(skipna=True))
            if tot_w > 0:
                agg_s = 100.0 * agg_s / tot_w
        else:
            raise ValueError(f"`statistic` {statistic!r} not recognised.")

        cnt_s = df_s.groupby(["wd", "_ws_bin"], observed=True)[ws].apply(lambda s: float(s.notna().sum()))
        full_idx = pd.MultiIndex.from_product([wd_vals, ws_vals], names=["wd", "ws"])
        w_series = agg_s.reindex(full_idx)
        c_series = cnt_s.reindex(full_idx)
        w_series[c_series < min_bin] = np.nan

        out = w_series.reset_index(name="weights")
        return out[["ws", "wd", "weights"]]

    results_grid = map_type(mydata, type_list, _prepare_grid, row_bind=True)
    results_grid = results_grid.dropna().reset_index(drop=True)

    categorical = break_opts["breaks"] is not None
    if categorical:
        results_grid["weights"] = cut_plot_breaks(results_grid["weights"], break_opts)

    max_ws = float(results_grid["ws"].max()) if _is_na_scalar(ws_upper) else float(ws_upper)  # type: ignore[arg-type]

    panels = None
    if type_list:
        panel_keys = list(results_grid.groupby(_groupby_cols(type_list), observed=True, sort=True).groups.keys())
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

    edge_c = _r_color_to_mpl(border_col)
    bar_w = math.radians(wd_int)
    if categorical:
        cats = list(results_grid["weights"].cat.categories)
        pal_cols = resolve_colour_opts(cols, n=len(cats))
        col_map = {c: pal_cols[i] for i, c in enumerate(cats)}
    else:
        pal_cols = resolve_colour_opts(cols, n=100)
        cmap = mcolors.LinearSegmentedColormap.from_list("openair_pf", pal_cols)
        w_vals = results_grid["weights"].to_numpy(dtype=float)
        norm_c = _build_color_norm(trans, limits, w_vals if len(w_vals) else np.array([0.0, 1.0]))

    y_ticks = np.arange(0.0, max_ws + 1e-9, float(grid_line))
    annotate = bool(extra_args.get("annotate", True))

    for p_key, ax in axes_map.items():
        if type_list:
            mask = (
                results_grid[type_list[0]].astype(str) == p_key
                if len(type_list) == 1
                else results_grid[type_list].astype(str).agg(" | ".join, axis=1) == p_key
            )
            sub = results_grid[mask]
        else:
            sub = results_grid

        thetas = np.deg2rad(sub["wd"].to_numpy(dtype=float))
        tops = sub["ws"].to_numpy(dtype=float)
        bottoms = np.maximum(0.0, tops - ws_int)
        heights = tops - bottoms
        if categorical:
            bar_cols = [col_map[v] for v in sub["weights"]]
        else:
            bar_cols = cmap(norm_c(sub["weights"].to_numpy(dtype=float)))

        ax.bar(
            thetas,
            heights,
            width=bar_w,
            bottom=bottoms,
            color=bar_cols,
            edgecolor=edge_c,
            linewidth=0.35 if edge_c != "none" else 0.0,
            zorder=2,
        )
        ax.set_ylim(0.0, max_ws * 1.05)
        _apply_offset_rorigin(ax, max_ws * 1.05, offset)
        ax.set_yticks(y_ticks[y_ticks <= max_ws * 1.05])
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

    labs_openair(extra_args, auto_text=auto_text)
    return OpenairResult(plot=fig, data=results_grid, call="polarFreq")


# =============================================================================
# polarAnnulus
# =============================================================================

def _open_bspline_basis(x: np.ndarray, xmin: float, xmax: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    k_eff = max(int(k), 4)
    n_int = k_eff - 3
    inner = np.linspace(xmin, xmax, n_int + 1)
    t = np.concatenate([np.repeat(xmin, 3), inner, np.repeat(xmax, 3)])
    B = BSpline.design_matrix(np.clip(x, xmin, xmax), t, 3).toarray()
    D2 = np.diff(np.eye(k_eff), n=2, axis=0)
    S = D2.T @ D2
    return B, S


def _cyclic_bspline_basis(x: np.ndarray, xmin: float, xmax: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    m = max(int(k) - 1, 4)
    h = (xmax - xmin) / m
    t = np.linspace(xmin - 3.0 * h, xmax + 3.0 * h, m + 7)
    x_mod = np.mod(x - xmin, xmax - xmin) + xmin
    B = BSpline.design_matrix(x_mod, t, 3).toarray()
    B_cyc = B[:, :m].copy()
    B_cyc[:, :3] += B[:, m : m + 3]
    D2 = np.zeros((m, m), dtype=float)
    for i in range(m):
        D2[i, (i - 1) % m] = 1.0
        D2[i, i] = -2.0
        D2[i, (i + 1) % m] = 1.0
    S = D2.T @ D2
    return B_cyc, S


def _fit_te_tp_cc(
    t_obs: np.ndarray,
    w_obs: np.ndarray,
    y_obs: np.ndarray,
    t_pred: np.ndarray,
    w_pred: np.ndarray,
    k: Sequence[int] = (20, 10),
) -> np.ndarray | None:
    valid = np.isfinite(t_obs) & np.isfinite(w_obs) & np.isfinite(y_obs)
    t_v, w_v, y_v = t_obs[valid], w_obs[valid], y_obs[valid]
    n = len(y_v)
    if n < 10:
        return None

    k1 = min(int(k[0]), max(4, n // 3))
    k2 = min(int(k[1]), max(5, n // 4))
    B1, S1 = _open_bspline_basis(t_v, 0.0, 10.0, k1)
    B2, S2 = _cyclic_bspline_basis(w_v, 0.0, 360.0, k2)
    m2 = B2.shape[1]

    X = np.einsum("ni,nj->nij", B1, B2).reshape(n, k1 * m2)
    P1 = np.kron(S1, np.eye(m2))
    P2 = np.kron(np.eye(k1), S2)
    XtX = X.T @ X
    Xty = X.T @ y_v
    eye_p = 1e-10 * np.eye(X.shape[1])

    def _gcv2(params: np.ndarray) -> float:
        l1 = 10.0 ** float(params[0])
        l2 = 10.0 ** float(params[1])
        M = XtX + l1 * P1 + l2 * P2 + eye_p
        try:
            L = np.linalg.cholesky(M)
            beta = np.linalg.solve(L.T, np.linalg.solve(L, Xty))
            edf = float(np.trace(np.linalg.solve(L.T, np.linalg.solve(L, XtX))))
        except np.linalg.LinAlgError:
            Mp = np.linalg.pinv(M)
            beta = Mp @ Xty
            edf = float(np.trace(Mp @ XtX))
        rss = float(np.sum((y_v - X @ beta) ** 2))
        return (n * rss) / (max(n - edf, 1e-6) ** 2)

    opt = minimize(_gcv2, np.array([0.0, 0.0]), bounds=[(-6.0, 6.0), (-6.0, 6.0)], method="L-BFGS-B")
    l1 = 10.0 ** float(opt.x[0])
    l2 = 10.0 ** float(opt.x[1])
    beta = np.linalg.solve(XtX + l1 * P1 + l2 * P2 + eye_p, Xty)

    B1p, _ = _open_bspline_basis(t_pred, 0.0, 10.0, k1)
    B2p, _ = _cyclic_bspline_basis(w_pred, 0.0, 360.0, k2)
    Xp = np.einsum("ni,nj->nij", B1p, B2p).reshape(len(t_pred), k1 * m2)
    return Xp @ beta


def polarAnnulus(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    wd: str = "wd",
    resolution: str = "fine",
    local_tz: str | None = None,
    period: str = "hour",
    type: str | Sequence[str] | None = None,
    statistic: str = "mean",
    percentile: float | None = None,
    limits: Sequence[float] | None = None,
    breaks: int | float | Sequence[float] | dict[str, Any] | None = None,
    trans: bool | str = False,
    cols: Any = "default",
    col_na: str = "grey",
    theme: str | ThemeConfig | None = "default",
    offset: float = 50.0,
    angle_scale: float = 0.0,
    compass_points: int = 4,
    min_bin: int = 1,
    exclude_missing: bool = True,
    date_pad: bool = False,
    force_positive: bool = True,
    k: Sequence[int] | int = (20, 10),
    normalise: bool = False,
    key_title: str | None = None,
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "right",
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Bivariate polar annulus plot (port of ``openair::polarAnnulus``)."""
    type_list = normalise_type(type)
    key_position = check_key_position(key_position, key)
    resolve_compass_points(compass_points)

    if cols == "default":
        cols = get_theme_cols(cols, theme, "seq")
    if col_na == "grey":
        col_na = get_theme_col_na(col_na, theme)

    stat = statistic.lower()
    ok_stats = ("mean", "median", "frequency", "max", "stdev", "weighted.mean", "percentile", "cpf")
    if stat not in ok_stats:
        raise ValueError(f"`statistic` must be one of {ok_stats}, got {statistic!r}.")

    per = period.lower()
    ok_periods = ("hour", "weekday", "season", "trend")
    if per not in ok_periods:
        raise ValueError(f"`period` must be one of {ok_periods}, got {period!r}.")

    if stat == "percentile" and _is_na_scalar(percentile):
        warnings.warn("`percentile` value missing, using 50.", UserWarning, stacklevel=2)
        percentile = 50.0
    if stat == "cpf" and _is_na_scalar(percentile):
        percentile = 75.0

    pol_list = [pollutant] if isinstance(pollutant, str) else list(pollutant)
    vars_req = [wd, "date"] + pol_list

    if per == "trend" and type_list and "season" in type_list:
        raise ValueError("Cannot have `type` as 'season' and `period` as 'trend'.")
    check_type(type_list, max_types=2)

    extra_args = dict(kwargs)
    break_opts = resolve_break_opts(breaks, extra_args)

    mydata = check_prep(mydata, vars_req, type_list, wd=wd, require_data=True)
    mydata = check_numeric(mydata, [wd] + pol_list)

    if len(pol_list) > 1:
        id_vars = [c for c in mydata.columns if c not in pol_list]
        mydata = mydata.melt(id_vars=id_vars, value_vars=pol_list, var_name="variable", value_name="value")
        mydata["variable"] = pd.Categorical(mydata["variable"], categories=pol_list, ordered=True)
        pol_use = "value"
        type_list = ["variable"]
    else:
        pol_use = pol_list[0]

    zero_wd = mydata[mydata[wd] == 360].copy()
    if len(zero_wd) > 0:
        zero_wd[wd] = 0.0
        mydata = pd.concat([mydata, zero_wd], ignore_index=True)

    mydata = mydata.dropna().reset_index(drop=True)
    cut_kwargs = {k2: v2 for k2, v2 in extra_args.items() if k2 in ("hemisphere", "latitude", "longitude", "local_tz", "wd_res", "start_day", "start_season", "n_levels")}
    mydata = cutData(mydata, type_list, **cut_kwargs)

    if local_tz is not None:
        s_dt = pd.to_datetime(mydata["date"])
        if s_dt.dt.tz is None:
            s_dt = s_dt.dt.tz_localize("UTC")
        mydata["date"] = s_dt.dt.tz_convert(local_tz)

    res_map = {"normal": 0.2, "fine": 0.1, "ultra.fine": 0.05}
    if resolution not in res_map:
        raise ValueError(f"`resolution` must be one of {tuple(res_map)}, got {resolution!r}.")
    len_int = int(round(20.0 / res_map[resolution])) + 1

    Pval = float(np.nanquantile(mydata[pol_use].dropna(), float(percentile) / 100.0)) if stat == "cpf" and percentile is not None else np.nan

    annotate = bool(extra_args.get("annotate", True))
    sub_caption: str | None = None
    if annotate:
        per_labels = {
            "hour": "Radial axis shows hour of the day",
            "weekday": "Radial axis shows day of the week",
            "season": "Radial axis shows month of the year",
            "trend": None,
        }
        cpf_txt = f"CPF probability at the {percentile:g}th percentile (={Pval:.1f})" if stat == "cpf" else None
        parts = [p for p in (per_labels[per], cpf_txt) if p is not None]
        sub_caption = "\n".join(parts) if parts else None

    k_pair = (int(k), min(10, int(k))) if isinstance(k, (int, np.integer)) else (int(k[0]), int(k[1]))
    time_seq = np.linspace(0.0, 10.0, 24)
    wd_seq = np.arange(0.0, 360.0 + 1e-9, 10.0)
    t_grid = np.tile(time_seq, len(wd_seq))
    w_grid = np.repeat(wd_seq, len(time_seq))

    wd_brks = np.linspace(0.0, 360.0, 38)
    time_brks = np.linspace(0.0, 10.0, 25)

    def _prepare_grid(df_sub: pd.DataFrame) -> pd.DataFrame:
        dt = pd.to_datetime(df_sub["date"])
        if per == "trend":
            yrs = dt.dt.year.to_numpy(dtype=float)
            doy = dt.dt.day_of_year.to_numpy(dtype=float)
            trend_raw = yrs + doy / 366.0
            if date_pad:
                min_y = int(np.min(yrs))
                max_y = int(np.max(yrs))
                all_d = pd.date_range(f"{min_y}-01-01", f"{max_y}-12-31 23:00:00", freq="h")
                t2 = all_d.year.to_numpy(dtype=float) + all_d.day_of_year.to_numpy(dtype=float) / 366.0
                min_tr, max_tr = float(np.min(t2)), float(np.max(t2))
            else:
                min_tr, max_tr = float(np.min(trend_raw)), float(np.max(trend_raw))
        elif per == "weekday":
            hrs = dt.dt.hour.to_numpy(dtype=float)
            wkd = ((dt.dt.day_of_week.to_numpy(dtype=float) + 1.0) % 7.0)
            trend_raw = wkd + hrs / 23.0
            min_tr, max_tr = 0.0, 7.0
        elif per == "season":
            trend_raw = dt.dt.strftime("%W").astype(float).to_numpy()
            min_tr, max_tr = 0.0, 53.0
        else:  # hour
            trend_raw = dt.dt.hour.to_numpy(dtype=float)
            min_tr, max_tr = 0.0, 23.0

        span_tr = max_tr - min_tr
        trend_scaled = 10.0 * (trend_raw - min_tr) / span_tr if span_tr > 0 else np.zeros_like(trend_raw)

        wd_cut = pd.cut(df_sub[wd].to_numpy(dtype=float), bins=wd_brks, include_lowest=True)
        time_cut = pd.cut(trend_scaled, bins=time_brks, include_lowest=True)
        grp = df_sub.groupby([wd_cut, time_cut], observed=False)[pol_use]

        if stat == "frequency":
            binned = grp.apply(lambda s: float(s.notna().sum())).to_numpy(dtype=float, copy=True)
        elif stat == "mean":
            binned = grp.apply(lambda s: float(np.nanmean(s)) if len(s.dropna()) else np.nan).to_numpy(dtype=float, copy=True)
        elif stat == "median":
            binned = grp.apply(lambda s: float(np.nanmedian(s)) if len(s.dropna()) else np.nan).to_numpy(dtype=float, copy=True)
        elif stat == "max":
            binned = grp.apply(lambda s: float(np.nanmax(s)) if len(s.dropna()) else np.nan).to_numpy(dtype=float, copy=True)
        elif stat == "stdev":
            binned = grp.apply(lambda s: float(np.nanstd(s, ddof=1)) if len(s.dropna()) > 1 else np.nan).to_numpy(dtype=float, copy=True)
        elif stat == "cpf":
            binned = grp.apply(lambda s: float(np.sum(s > Pval) / len(s)) if len(s) else np.nan).to_numpy(dtype=float, copy=True)
        elif stat == "weighted.mean":
            n_tot = len(df_sub)
            binned = grp.apply(lambda s: float(np.mean(s) * len(s) / n_tot) if len(s) else np.nan).to_numpy(dtype=float, copy=True)
        else:  # percentile
            pct_v = float(percentile) if percentile is not None else 50.0
            binned = grp.apply(lambda s: float(np.nanquantile(s, pct_v / 100.0)) if len(s.dropna()) else np.nan).to_numpy(dtype=float, copy=True)

        binned_len = grp.count().to_numpy(dtype=float, copy=True)
        binned[binned_len < min_bin] = np.nan

        n_pow = 0.5 if force_positive else 1.0
        y_fit = np.where(binned >= 0, binned ** n_pow, np.nan) if n_pow == 0.5 else binned.copy()

        tg = np.linspace(0.0, 10.0, len_int)
        wg = np.linspace(0.0, 360.0, len_int)
        tt_pred = np.tile(tg, len_int)
        ww_pred = np.repeat(wg, len_int)

        pred_raw = _fit_te_tp_cc(t_grid, w_grid, y_fit, tt_pred, ww_pred, k=k_pair)
        if pred_raw is None:
            pred = np.full(len(tt_pred), np.nan)
        else:
            pred = pred_raw ** (1.0 / n_pow)

        if exclude_missing:
            ok = np.isfinite(binned)
            ind = exclude_too_far(tt_pred, ww_pred, t_grid[ok], w_grid[ok], dist=0.03)
            pred[ind] = np.nan

        t_back = min_tr + (tt_pred / 10.0) * span_tr
        if per == "trend":
            yr_p = np.floor(t_back).astype(int)
            day_p = np.clip(np.round((t_back - yr_p) * 366.0).astype(int), 1, 365)
            t_out = pd.to_datetime([f"{y}-{d:03d}" for y, d in zip(yr_p, day_p)], format="%Y-%j")
        else:
            t_out = t_back

        return pd.DataFrame({per: t_out, "wd": ww_pred, "pred": pred})

    results_grid = map_type(mydata, type_list, _prepare_grid, row_bind=True).reset_index(drop=True)

    if normalise:
        if type_list:
            results_grid["pred"] = results_grid["pred"] / results_grid.groupby(_groupby_cols(type_list), observed=True)["pred"].transform("mean")
        else:
            results_grid["pred"] = results_grid["pred"] / float(results_grid["pred"].mean())
        key_footer = "normalised level"
    else:
        key_footer = ", ".join(pol_list)

    if key_title is None:
        kh = "weighted mean" if stat == "weighted.mean" else stat
        if stat == "percentile" and percentile is not None:
            p_str = str(int(round(percentile)))
            sfx = {"1": "st", "2": "nd", "3": "rd"}.get(p_str[-1], "th")
            kh = f"{p_str}{sfx} percentile"
        elif stat == "cpf":
            kh = "CPF probability"
        key_title = f"{kh} {key_footer}"
    key_title = _check_key_header(key_title, extra_args)

    categorical = break_opts["breaks"] is not None
    if categorical:
        results_grid["pred"] = cut_plot_breaks(results_grid["pred"], break_opts)

    # Plotting
    panels = None
    if type_list:
        panel_keys = list(results_grid.groupby(_groupby_cols(type_list), observed=True, sort=True).groups.keys())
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

    if categorical:
        cats = list(results_grid["pred"].cat.categories)
        pal_cols = resolve_colour_opts(cols, n=len(cats))
        col_map = {c: pal_cols[i] for i, c in enumerate(cats)}
        na_mpl = _r_color_to_mpl(col_na)
    else:
        pal_cols = resolve_colour_opts(cols, n=100)
        cmap = mcolors.LinearSegmentedColormap.from_list("openair_annulus", pal_cols).with_extremes(
            bad=_r_color_to_mpl(col_na)
        )
        p_valid = results_grid["pred"].dropna().to_numpy(dtype=float)
        norm_c = _build_color_norm(trans, limits, p_valid if len(p_valid) else np.array([0.0, 1.0]))

    for p_key, ax in axes_map.items():
        if type_list:
            mask = (
                results_grid[type_list[0]].astype(str) == p_key
                if len(type_list) == 1
                else results_grid[type_list].astype(str).agg(" | ".join, axis=1) == p_key
            )
            sub = results_grid[mask]
        else:
            sub = results_grid

        sub_valid = sub[sub["pred"].notna()]
        thetas = np.deg2rad(sub_valid["wd"].to_numpy(dtype=float))
        if per == "trend":
            r_vals = pd.to_datetime(sub_valid[per]).map(lambda d: d.toordinal()).to_numpy(dtype=float)
            r_all = pd.to_datetime(results_grid[per]).map(lambda d: d.toordinal()).to_numpy(dtype=float)
        else:
            r_vals = sub_valid[per].to_numpy(dtype=float)
            r_all = results_grid[per].to_numpy(dtype=float)

        if len(sub_valid):
            if categorical:
                c_arr = [col_map.get(v, na_mpl) for v in sub_valid["pred"]]
                ax.scatter(thetas, r_vals, c=c_arr, s=9, marker="o", edgecolors="none", zorder=2)
            else:
                ax.scatter(thetas, r_vals, c=sub_valid["pred"].to_numpy(dtype=float), cmap=cmap, norm=norm_c, s=9, marker="o", edgecolors="none", zorder=2)

        r_min, r_max = float(np.nanmin(r_all)), float(np.nanmax(r_all))
        ax.set_ylim(r_min, r_max)
        if r_max > r_min:
            ax.set_rorigin(r_min - (r_max - r_min) * (offset / max(100.0 - offset, 1.0)))

        if per == "hour":
            yb = np.linspace(0.0, 23.0, 7)
            yl = [f"{int(v)}" for v in np.linspace(0, 24, 7)]
        elif per == "weekday":
            yb = np.linspace(0.0, 7.0, 8)[:-1]
            yl = ["Sunday", "M", "T", "W", "T", "F", "Saturday"]
        elif per == "season":
            yb = np.linspace(0.0, 53.0, 13)[:-1]
            yl = ["January", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "December"]
        else:
            yb = np.linspace(r_min, r_max, 5)
            yl = [pd.Timestamp.fromordinal(int(round(v))).strftime("%Y-%m") for v in yb]

        ax.set_yticks(yb)
        ax.set_yticklabels(yl, fontsize=cfg.base_size * 0.78)
        ax.set_rlabel_position(angle_scale)
        ax.yaxis.grid(True, color="#808080", linestyle="--", linewidth=0.5)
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

    return OpenairResult(plot=fig, data=results_grid, call="polarAnnulus")


# =============================================================================
# polarDiff
# =============================================================================

def polarDiff(
    before: pd.DataFrame,
    after: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    x: str = "ws",
    wd: str = "wd",
    type: str | Sequence[str] | None = None,
    limits: Sequence[float] | None = None,
    auto_text: bool = True,
    plot: bool = True,
    **kwargs: Any,
) -> OpenairResult:
    """Plot differences in polar plot surfaces between two periods (port of ``openair::polarDiff``)."""
    del plot
    type_list = normalise_type(type)
    check_type(type_list, max_types=1)

    extra_args = dict(kwargs)
    pol_list = [pollutant] if isinstance(pollutant, str) else list(pollutant)
    if "x_error" in extra_args and "y_error" in extra_args:
        vars_req = [x, wd] + pol_list + [extra_args["x_error"], extra_args["y_error"]]
    else:
        vars_req = [x, wd] + pol_list

    pol_name = "_".join(pol_list)

    def _prepare(df: pd.DataFrame, period_lbl: str) -> pd.DataFrame:
        cut_kw = {k2: v2 for k2, v2 in extra_args.items() if k2 in ("hemisphere", "latitude", "longitude", "local_tz", "wd_res", "start_day", "start_season", "n_levels")}
        out = cutData(df, type_list, **cut_kw)
        out = check_prep(out, vars_req, type_list, remove_negative_ws=(x == "ws"), ws=x, wd=wd, require_data=True)
        out = check_numeric(out, vars_req)
        out["period"] = period_lbl
        return out

    b_df = _prepare(before, "before")
    a_df = _prepare(after, "after")
    all_data = pd.concat([b_df, a_df], ignore_index=True)

    pp_pass_kw = {k2: v2 for k2, v2 in extra_args.items() if k2 not in ("cols", "key_position", "key.position", "key_title", "key.title", "limits", "force_positive")}

    def _diff_panel(the_data: pd.DataFrame) -> pd.DataFrame:
        pp = polarPlot(the_data, pollutant=pollutant, x=x, wd=wd, type="period", plot=False, **pp_pass_kw)
        piv = pp.data.pivot(index=["u", "v"], columns="period", values="z").reset_index()
        piv.columns.name = None
        if "after" not in piv.columns:
            piv["after"] = np.nan
        if "before" not in piv.columns:
            piv["before"] = np.nan
        piv[pol_name] = piv["after"] - piv["before"]
        piv[x] = np.sqrt(piv["u"].to_numpy(dtype=float) ** 2 + piv["v"].to_numpy(dtype=float) ** 2)
        wd_d = 180.0 * np.arctan2(piv["u"].to_numpy(dtype=float), piv["v"].to_numpy(dtype=float)) / math.pi
        piv["wd"] = np.where(wd_d < 0.0, wd_d + 360.0, wd_d)
        return piv

    polar_data = map_type(all_data, type_list, _diff_panel, row_bind=True)

    if limits is None:
        max_abs = float(np.nanmax(np.abs(polar_data[pol_name]))) if len(polar_data) else 1.0
        if not np.isfinite(max_abs) or max_abs == 0:
            max_abs = 1.0
        lims_adj = _r_pretty(0.0, max_abs, n=5)
        lims_val = float(lims_adj[-2]) if len(lims_adj) >= 2 else float(lims_adj[-1])
        resolved_limits: Sequence[float] = (-lims_val, lims_val)
    else:
        resolved_limits = limits

    plot_args: dict[str, Any] = {
        "cols": openColors("vik", n=9),
        "key_position": extra_args.get("key_position", extra_args.get("key.position", "right")),
        "key_title": extra_args.get("key_title", extra_args.get("key.title", f"Difference {pol_name}")),
    }
    for key_copy in ("cols", "title", "subtitle", "caption", "xlab", "ylab", "tag", "angle_scale", "compass_points", "theme"):
        if key_copy in extra_args:
            plot_args[key_copy] = extra_args[key_copy]
    if "angle.scale" in extra_args:
        plot_args["angle_scale"] = extra_args["angle.scale"]
    if "compass.points" in extra_args:
        plot_args["compass_points"] = extra_args["compass.points"]

    polar_plot_df = polar_data.copy()
    if type_list:
        t_col = type_list[0]
        polar_plot_df = polar_plot_df.rename(columns={t_col: "finaltype"})
        plot_args["type"] = "finaltype"

    plt_res = polarPlot(
        polar_plot_df,
        pollutant=pol_name,
        x=x,
        wd="wd",
        limits=resolved_limits,
        force_positive=False,
        plot=False,
        auto_text=auto_text,
        **plot_args,
    )

    return OpenairResult(plot=plt_res.plot, data=polar_data, call="polarDiff")


# =============================================================================
# polarCluster
# =============================================================================

def polarCluster(
    mydata: pd.DataFrame,
    pollutant: str = "nox",
    x: str = "ws",
    wd: str = "wd",
    n_clusters: int | Sequence[int] = 6,
    after: pd.DataFrame | None = None,
    cols: Any = "Paired",
    theme: str | ThemeConfig | None = "default",
    angle_scale: float = 315.0,
    compass_points: int = 4,
    units: str | None = None,
    auto_text: bool = True,
    plot: bool = True,
    plot_data: bool = False,
    **kwargs: Any,
) -> OpenairResult:
    """K-means clustering of bivariate polar plots (port of ``openair::polarCluster``)."""
    del units, plot
    resolve_compass_points(compass_points)

    if cols == "default" or cols == "Paired":
        if cols == "Paired":
            cols_use = get_theme_cols(cols, theme, "qual")
        else:
            cols_use = get_theme_cols(cols, theme, "qual")
    else:
        cols_use = cols

    extra_args = dict(kwargs)
    key_position = check_key_position(
        extra_args.get("key_position", extra_args.get("key.position", "right")),
        extra_args.get("key"),
    )

    n_clust_list = [int(n_clusters)] if isinstance(n_clusters, (int, np.integer)) else [int(c) for c in n_clusters]

    df_orig = mydata.copy()
    df_orig[".id"] = np.arange(1, len(df_orig) + 1)

    after_is_df = isinstance(after, pd.DataFrame)
    if after_is_df:
        df_after_orig = after.copy()  # type: ignore[union-attr]
        df_after_orig[".id"] = np.arange(1, len(df_after_orig) + 1)

    vars_req = [wd, x, pollutant, "date", ".id"]
    df_clean = check_prep(df_orig, vars_req, None, remove_negative_ws=(x == "ws"), ws=x, wd=wd, require_data=True)
    df_clean = check_numeric(df_clean, [wd, x, pollutant])

    if after_is_df:
        df_after_clean = check_prep(df_after_orig, vars_req, None, remove_negative_ws=(x == "ws"), ws=x, wd=wd, require_data=True)
        df_after_clean = check_numeric(df_after_clean, [wd, x, pollutant])

    if after_is_df:
        pd_res = polarDiff(before=df_clean, after=df_after_clean, plot=False, pollutant=pollutant, x=x, wd=wd, cluster=True, **extra_args)
        grid_df = pd_res.data.copy()
        grid_df["z"] = grid_df[pollutant]
        grid_df["x"] = np.sqrt(grid_df["u"].to_numpy(dtype=float) ** 2 + grid_df["v"].to_numpy(dtype=float) ** 2)
    else:
        pp_res = polarPlot(df_clean, plot=False, pollutant=pollutant, x=x, wd=wd, cluster=True, **extra_args)
        grid_df = pp_res.data.copy()

    grid_df = grid_df[["u", "v", "z", "x", wd]].dropna().reset_index(drop=True)
    uv_id = np.sort(np.unique(np.concatenate([grid_df["u"].to_numpy(dtype=float), grid_df["v"].to_numpy(dtype=float)])))

    scaled_feats = StandardScaler().fit_transform(grid_df[["u", "v", "z"]].to_numpy(dtype=float))
    clust_parts: list[pd.DataFrame] = []
    nclust_levels = [f"{nc} clusters" for nc in n_clust_list]
    for nc in n_clust_list:
        km = KMeans(n_clusters=nc, random_state=42, n_init=10)
        labels = km.fit_predict(scaled_feats) + 1
        part = grid_df.copy()
        part["cluster"] = labels
        part["nclust"] = f"{nc} clusters"
        clust_parts.append(part)

    results_grid = pd.concat(clust_parts, ignore_index=True)
    results_grid["nclust"] = pd.Categorical(results_grid["nclust"], categories=nclust_levels, ordered=True)

    results_labelled: pd.DataFrame | None = None
    after_labelled: pd.DataFrame | None = None
    clust_stats: pd.DataFrame | None = None

    if len(n_clust_list) == 1:
        u_ids = np.searchsorted(uv_id, results_grid["u"].to_numpy(dtype=float), side="right")
        v_ids = np.searchsorted(uv_id, results_grid["v"].to_numpy(dtype=float), side="right")
        u_ids = np.clip(u_ids - 1, 0, len(uv_id) - 1)
        v_ids = np.clip(v_ids - 1, 0, len(uv_id) - 1)

        mat_dim = len(uv_id)
        clust_mat = np.full((mat_dim, mat_dim), np.nan)
        clust_mat[u_ids, v_ids] = results_grid["cluster"].to_numpy(dtype=float)

        def _map_to_clusters(df_in: pd.DataFrame) -> pd.DataFrame:
            d = df_in.dropna().copy()
            u_d = d[x].to_numpy(dtype=float) * np.sin(np.deg2rad(d[wd].to_numpy(dtype=float)))
            v_d = d[x].to_numpy(dtype=float) * np.cos(np.deg2rad(d[wd].to_numpy(dtype=float)))
            ui = np.clip(np.searchsorted(uv_id, u_d, side="right") - 1, 0, mat_dim - 1)
            vi = np.clip(np.searchsorted(uv_id, v_d, side="right") - 1, 0, mat_dim - 1)
            c_vals = clust_mat[ui, vi]
            d["cluster"] = [f"C{int(c)}" if np.isfinite(c) else np.nan for c in c_vals]
            return d[["date", ".id", "cluster"]]

        mapped = _map_to_clusters(df_clean)
        results_labelled = df_orig.merge(mapped, on=[".id", "date"], how="left")

        if after_is_df:
            mapped_a = _map_to_clusters(df_after_clean)
            after_labelled = df_after_orig.merge(mapped_a, on=[".id", "date"], how="left")

        valid_clust = results_labelled[results_labelled["cluster"].notna()]
        var_mean = f"mean_{pollutant}"
        var_pct = f"{pollutant}_percent"
        cs = (
            valid_clust.groupby("cluster", observed=True)[pollutant]
            .agg(**{var_mean: "mean", "n": "size"})
            .reset_index()
        )
        cs["n_mean"] = cs["n"] * cs[var_mean]
        cs["n_percent"] = np.round(100.0 * cs["n"] / cs["n"].sum(), 1)
        cs[var_pct] = np.round(100.0 * cs["n_mean"] / cs["n_mean"].sum(), 1)
        clust_stats = cs.drop(columns=["n_mean"]).sort_values("cluster").reset_index(drop=True)

    # Plotting
    n_distinct_c = int(results_grid["cluster"].nunique())
    pal_cols = resolve_colour_opts(cols_use, n=max(n_distinct_c, 1))
    clust_levels = sorted(results_grid["cluster"].unique().tolist())
    col_map = {c: pal_cols[i % len(pal_cols)] for i, c in enumerate(clust_levels)}

    panels = nclust_levels if len(n_clust_list) > 1 else None
    fig, axes_map, cfg = create_facet_figure(
        panels=panels,
        nrow=extra_args.get("nrow"),
        ncol=extra_args.get("ncol"),
        coord="radial",
        theme=theme,
        key_position=key_position,
        extra_args=extra_args,
        auto_text=auto_text,
    )

    x_vals = results_grid["x"].to_numpy(dtype=float)
    r_pretty = _r_pretty(float(np.nanmin(x_vals)), float(np.nanmax(x_vals)), n=6)
    annotate = bool(extra_args.get("annotate", True))

    for p_key, ax in axes_map.items():
        sub = results_grid[results_grid["nclust"].astype(str) == p_key] if panels is not None else results_grid
        thetas = np.deg2rad(sub[wd].to_numpy(dtype=float))
        radii = sub["x"].to_numpy(dtype=float)
        c_arr = [col_map[int(c)] for c in sub["cluster"]]
        ax.scatter(thetas, radii, c=c_arr, s=12, marker="s", edgecolors="none", zorder=2)
        ax.set_ylim(float(np.min(r_pretty)), float(np.max(r_pretty)))
        ax.set_yticks(r_pretty)
        ax.set_rlabel_position(angle_scale)
        ax.tick_params(axis="y", labelsize=cfg.base_size * 0.78)
        if annotate:
            annotate_compass_points(ax, size=cfg.base_size * 0.9, theme=theme, points=compass_points)
        else:
            ax.set_xticks([])

    handles = [mpatches.Patch(facecolor=col_map[c], edgecolor="none") for c in clust_levels]
    add_openair_legend(
        fig,
        handles,
        [f"C{c}" for c in clust_levels],
        key_position=key_position,
        title="Cluster",
        theme=theme,
        auto_text=auto_text,
        **_legend_loc_kw(key_position),
    )
    labs_openair(extra_args, auto_text=auto_text)

    out_data = results_grid if plot_data else results_labelled
    extra_out: dict[str, Any] = {}
    if after_is_df:
        extra_out["after"] = after_labelled

    return OpenairResult(
        plot=fig,
        data=out_data,
        call="polarCluster",
        clust_stats=clust_stats,
        extra=extra_out,
    )


# =============================================================================
# percentileRose
# =============================================================================

def percentileRose(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    ws: str = "ws",
    wd: str = "wd",
    type: str | Sequence[str] | None = None,
    percentile: float | Sequence[float] | None = (25, 50, 75, 90, 95),
    smooth: bool = False,
    method: str = "default",
    cols: Any = "default",
    theme: str | ThemeConfig | None = "default",
    angle: float = 10.0,
    mean: bool = True,
    mean_lty: int | str = 1,
    mean_lwd: float = 1.0,
    mean_col: str = "grey",
    fill: bool = True,
    intervals: Sequence[float] | None = None,
    angle_scale: float = 45.0,
    compass_points: int = 4,
    offset: float = 0.0,
    auto_text: bool = True,
    key_title: str | None = None,
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "bottom",
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Plot pollutant percentiles by wind direction (port of ``openair::percentileRose``)."""
    del plot
    type_list = normalise_type(type)
    key_position = check_key_position(key_position, key)
    resolve_compass_points(compass_points)

    if cols == "default":
        cols = get_theme_cols(cols, theme, "seq")

    if percentile is None or (not isinstance(percentile, (list, tuple, np.ndarray)) and _is_na_scalar(percentile)) or (
        isinstance(percentile, (list, tuple, np.ndarray)) and (len(percentile) == 0 or _is_na_scalar(percentile[0]))
    ):
        mean_only = True
        pct_list: list[float] = [0.0]
    else:
        mean_only = False
        pct_list = [float(p) for p in ([percentile] if isinstance(percentile, (int, float, np.number)) else percentile)]

    if method.lower() == "cpf":
        mean = False
        if len(pct_list) > 1:
            raise ValueError("Only one percentile should be supplied when `method = 'cpf'`.")

    pol_list = [pollutant] if isinstance(pollutant, str) else list(pollutant)
    vars_req = [wd] + pol_list
    if type_list and any(t in date_types for t in type_list):
        vars_req.append("date")

    df = mydata.copy()
    if ws in df.columns:
        df = df[~((df[ws] == 0) & (df[wd] == 0))].copy()

    df = check_prep(df, vars_req, type_list, wd=wd, require_data=True)
    df = check_numeric(df, [wd] + pol_list)

    wd_arr = angle * np.ceil(df[wd].to_numpy(dtype=float) / angle - 0.5)
    wd_arr[wd_arr == 0.0] = 360.0
    df[wd] = wd_arr

    if fill:
        pct_list = list(dict.fromkeys([0.0] + pct_list))

    npol = len(pol_list)
    if npol > 1:
        if type_list and len(type_list) > 1:
            warnings.warn(f"Only `type` {type_list[0]!r} will be used.", UserWarning, stacklevel=2)
            type_list = [type_list[0]]
        id_vars = [c for c in df.columns if c not in pol_list]
        df = df.melt(id_vars=id_vars, value_vars=pol_list, var_name="variable", value_name="value")
        df["variable"] = pd.Categorical(df["variable"], categories=pol_list, ordered=True)
        pol_use = "value"
        type_list = (type_list or []) + ["variable"]
    else:
        pol_use = pol_list[0]

    check_type(type_list, max_types=2)
    extra_args = dict(kwargs)
    key_title = _check_key_header(key_title, extra_args)

    df = df[df[wd].notna()].copy()
    cut_kwargs = {k2: v2 for k2, v2 in extra_args.items() if k2 in ("hemisphere", "latitude", "longitude", "local_tz", "wd_res", "start_day", "start_season", "n_levels")}
    df = cutData(df, type_list, **cut_kwargs)

    if npol > 1:
        df["lower"] = df.groupby("variable", observed=True)[pol_use].transform(lambda s: float(np.nanquantile(s.dropna(), min(pct_list) / 100.0)))
        df["upper"] = df.groupby("variable", observed=True)[pol_use].transform(lambda s: float(np.nanquantile(s.dropna(), max(pct_list) / 100.0)))
    else:
        vals_all = df[pol_use].dropna().to_numpy(dtype=float)
        df["lower"] = float(np.nanquantile(vals_all, min(pct_list) / 100.0))
        df["upper"] = float(np.nanquantile(vals_all, max(pct_list) / 100.0))

    def _prepare_grid(df_sub: pd.DataFrame) -> pd.DataFrame:
        overall_lower = float(df_sub["lower"].iloc[0])
        overall_upper = float(df_sub["upper"].iloc[0])

        df_p = df_sub.copy()
        all_sectors = np.arange(angle, 360.0 + 1e-9, angle)
        present = set(df_p[wd].unique())
        missing_wds = [w for w in all_sectors if w not in present]
        if missing_wds and not smooth:
            extra_rows = pd.concat([df_p.iloc[[0]]] * len(missing_wds), ignore_index=True)
            extra_rows[wd] = missing_wds
            extra_rows[pol_use] = np.nan
            df_p = pd.concat([df_p, extra_rows], ignore_index=True)

        zero_wd = df_p[df_p[wd] == 360.0].copy()
        if len(zero_wd) > 0:
            zero_wd[wd] = 0.0
            df_p = pd.concat([df_p, zero_wd], ignore_index=True)

        if method.lower() == "default":
            rows = []
            for wd_val, grp in df_p.groupby(wd, sort=True):
                vals = grp[pol_use].dropna().to_numpy(dtype=float)
                for p in pct_list:
                    q_val = float(np.quantile(vals, p / 100.0)) if len(vals) > 0 else np.nan
                    rows.append({wd: wd_val, pol_use: q_val, "percentile": p})
            pct_df = pd.DataFrame(rows)
        else:  # cpf
            p_lo_rows = []
            p_hi_rows = []
            for wd_val, grp in df_p.groupby(wd, sort=True):
                vals = grp[pol_use].to_numpy(dtype=float)
                n_v = len(vals)
                p_lo_rows.append({wd: wd_val, pol_use: float(np.sum(vals < overall_lower) / n_v) if n_v else np.nan, "percentile": min(pct_list)})
                p_hi_rows.append({wd: wd_val, pol_use: float(np.sum(vals > overall_upper) / n_v) if n_v else np.nan, "percentile": max(pct_list)})
            pct_df = pd.DataFrame(p_lo_rows + p_hi_rows if fill else p_hi_rows)

        smooth_ids: np.ndarray | None = None
        if smooth:
            s_wds = np.sort(pct_df[wd].unique())
            idx_sets = [np.arange(w - angle / 2.0, w + angle / 2.0 + 1e-9, 1.0) for w in s_wds]
            all_idx = np.unique(np.concatenate(idx_sets))
            all_idx = np.where(all_idx < 0, all_idx + 360.0, all_idx)
            smooth_ids = np.unique(np.clip(np.round(all_idx).astype(int), 0, 360))

        def _mod_pct(p_val: float, src_df: pd.DataFrame) -> pd.DataFrame:
            sub = src_df[src_df["percentile"] == p_val].sort_values(wd)
            if smooth:
                sub_valid = sub.dropna(subset=[pol_use])
                min_dat = float(sub_valid[pol_use].min()) if len(sub_valid) else 0.0
                if len(sub_valid) >= 2:
                    cs = CubicSpline(sub_valid[wd].to_numpy(dtype=float), sub_valid[pol_use].to_numpy(dtype=float), bc_type="natural")
                    y_sp = cs(np.arange(0, 361, dtype=float))
                else:
                    y_sp = np.full(361, min_dat)
                y_sp = np.maximum(y_sp, min_dat)
                if smooth_ids is not None:
                    mask_out = np.ones(361, dtype=bool)
                    mask_out[smooth_ids] = False
                    fill_min = min(0.0, float(src_df[pol_use].min(skipna=True)))
                    y_sp[mask_out] = fill_min
                return pd.DataFrame({"percentile": p_val, "wd": np.arange(0, 361, dtype=float), pol_use: y_sp})
            else:
                d1 = sub.copy()
                d2 = sub.copy()
                d1["wd"] = np.maximum(sub[wd].to_numpy(dtype=float) - angle / 2.0, 0.0)
                d2["wd"] = np.minimum(sub[wd].to_numpy(dtype=float) + angle / 2.0, 360.0)
                d1["id"] = 2 * np.arange(1, len(d1) + 1) - 1
                d2["id"] = 2 * np.arange(1, len(d2) + 1)
                comb = pd.concat([d1, d2], ignore_index=True).sort_values("id").reset_index(drop=True)
                return comb

        pct_parts = [_mod_pct(p, pct_df) for p in pct_list]
        res_pct = pd.concat(pct_parts, ignore_index=True).assign(stat_type="percentile")

        mean_rows = [
            {wd: wd_val, pol_use: float(np.nanmean(grp[pol_use])) if len(grp[pol_use].dropna()) else np.nan, "percentile": 999.0}
            for wd_val, grp in df_p.groupby(wd, sort=True)
        ]
        mean_df = pd.DataFrame(mean_rows)
        res_mean = _mod_pct(999.0, mean_df).assign(stat_type="mean")
        return pd.concat([res_pct, res_mean], ignore_index=True)

    all_grid = map_type(df, type_list, _prepare_grid, row_bind=True)
    results_grid = all_grid[all_grid["stat_type"] == "percentile"].drop(columns=["stat_type"]).copy()
    if mean:
        mean_grid = all_grid[all_grid["stat_type"] == "mean"].drop(columns=["stat_type"]).copy()
        results_grid = pd.concat([results_grid, mean_grid], ignore_index=True)

    results_grid = results_grid.reset_index(drop=True)
    if wd != "wd" and wd in results_grid.columns:
        results_grid = results_grid.rename(columns={wd: "wd"})

    sub_caption: str | None = None
    if method.lower() == "cpf":
        p_hi_val = float(np.nanquantile(df[pol_use].dropna(), max(pct_list) / 100.0))
        sub_caption = f"CPF at the {max(pct_list):g}th percentile (={p_hi_val:.1f})"

    nonzero_pcts = [p for p in pct_list if p != 0]
    if fill:
        fct_labels = get_labels_from_breaks(pct_list)
    else:
        fct_labels = [f"{p:g}" for p in pct_list]

    # Plotting
    panels = None
    if type_list:
        panel_keys = list(results_grid.groupby(_groupby_cols(type_list), observed=True, sort=True).groups.keys())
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

    pal_cols = resolve_colour_opts(cols, n=max(len(nonzero_pcts), 1))
    mean_c_mpl = _r_color_to_mpl(mean_col)
    mean_ls = resolve_linetype(mean_lty)
    lw_line = float(extra_args.get("linewidth", 2.0)) / 3.0 * 1.5
    annotate = bool(extra_args.get("annotate", True))

    y_all = results_grid[pol_use].dropna().to_numpy(dtype=float)
    y_max = float(np.max(intervals)) if intervals is not None else (float(np.max(y_all)) * 1.08 if len(y_all) else 1.0)
    y_ticks = np.asarray(intervals, dtype=float) if intervals is not None else _r_pretty(0.0, y_max, n=5)
    y_ticks = y_ticks[(y_ticks >= 0) & (y_ticks <= y_max)]

    # Sort descending so outer percentiles draw underneath inner ones when fill=True
    plot_pcts = sorted(nonzero_pcts, reverse=True)

    for p_key, ax in axes_map.items():
        if type_list:
            mask = (
                results_grid[type_list[0]].astype(str) == p_key
                if len(type_list) == 1
                else results_grid[type_list].astype(str).agg(" | ".join, axis=1) == p_key
            )
            sub = results_grid[mask]
        else:
            sub = results_grid

        if not mean_only:
            for idx_p, p_val in enumerate(plot_pcts):
                s_p = sub[sub["percentile"] == p_val]
                if len(s_p) == 0:
                    continue
                th = np.deg2rad(s_p["wd"].to_numpy(dtype=float))
                rr = s_p[pol_use].to_numpy(dtype=float)
                c_idx = len(plot_pcts) - 1 - idx_p
                col_p = pal_cols[c_idx % len(pal_cols)]
                if fill:
                    ax.fill_between(th, 0.0, rr, facecolor=col_p, edgecolor="none", zorder=2 + idx_p * 0.01)
                else:
                    ax.plot(th, rr, color=col_p, linewidth=lw_line, zorder=3 + idx_p * 0.01)

        if mean:
            s_m = sub[sub["percentile"] == 999.0]
            if len(s_m):
                ax.plot(
                    np.deg2rad(s_m["wd"].to_numpy(dtype=float)),
                    s_m[pol_use].to_numpy(dtype=float),
                    color=mean_c_mpl,
                    linestyle=mean_ls,
                    linewidth=float(mean_lwd),
                    zorder=5,
                )

        ax.set_ylim(0.0, y_max)
        _apply_offset_rorigin(ax, y_max, offset)
        ax.set_yticks(y_ticks)
        ax.set_rlabel_position(angle_scale)
        ax.tick_params(axis="y", labelsize=cfg.base_size * 0.78)
        if annotate:
            annotate_compass_points(ax, size=cfg.base_size * 0.9, theme=theme, points=compass_points)
        else:
            ax.set_xticks([])

    if not mean_only and method.lower() != "cpf":
        handles = [mpatches.Patch(facecolor=pal_cols[i], edgecolor="none") for i in range(len(fct_labels))]
        add_openair_legend(
            fig,
            handles,
            fct_labels,
            key_position=key_position,
            title=key_title,
            reverse=True,
            ncol=key_columns,
            theme=theme,
            auto_text=auto_text,
            **_legend_loc_kw(key_position),
        )

    labs = labs_openair(extra_args, auto_text=auto_text, caption=sub_caption)
    if labs["caption"] is not None:
        fig.text(0.5, 0.01, labs["caption"], ha="center", va="bottom", fontsize=cfg.base_size * 0.8, color=cfg.caption_color)

    return OpenairResult(plot=fig, data=results_grid, call="percentileRose")


__all__ = [
    "polarFreq",
    "polarAnnulus",
    "polarCluster",
    "polarDiff",
    "percentileRose",
]
