"""1:1 Python port of R ``openair`` HYSPLIT trajectory plots.

Ports ``trajPlot.R``, ``trajLevel.R``, and ``trajCluster.R``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import warnings

import matplotlib as mpl
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, LogNorm, Normalize
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from pytopenair.core.generics import OpenairResult
from pytopenair.core.kernels import calc_sqtba_cpp, distAngle, distEuclid
from pytopenair.core.opts import (
    _r_pretty,
    breakOpts,
    cut_plot_breaks,
    quickText,
    resolve_break_opts,
    resolve_colour_opts,
)
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    add_openair_colorbar,
    add_openair_legend,
    create_facet_figure,
    get_theme_cols,
    get_theme_map,
    labs_openair,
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
    round_any,
)
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.time_average import timeAverage  # noqa: F401

_UNSET = object()
_VALID_MAP_RES = (10, 50, 110, "small", "medium", "large")
_VALID_STATISTICS = ("frequency", "hexbin", "difference", "pscf", "cwt", "sqtba")

# Coarse offline coastline polygons (lon, lat) covering UK/Ireland, Europe, Iceland,
# and major continents so `map=True` always renders offline without cartopy/geopandas.
_WORLD_COASTLINES: tuple[tuple[tuple[float, float], ...], ...] = (
    # Great Britain
    (
        (-5.7, 50.1), (-5.0, 50.0), (-3.5, 50.6), (-2.0, 50.6), (-0.8, 50.8),
        (1.4, 51.1), (1.7, 52.5), (0.3, 52.9), (-0.1, 53.6), (-0.8, 54.5),
        (-1.6, 55.3), (-2.1, 55.8), (-3.1, 56.0), (-2.1, 57.1), (-1.8, 57.7),
        (-3.6, 57.6), (-3.1, 58.6), (-5.0, 58.6), (-6.2, 57.8), (-5.8, 56.5),
        (-5.6, 55.4), (-4.7, 55.0), (-3.6, 54.6), (-3.0, 53.4), (-4.6, 53.4),
        (-4.1, 52.5), (-5.3, 51.9), (-4.2, 51.4), (-3.1, 51.4), (-4.5, 51.1),
        (-5.7, 50.1),
    ),
    # Ireland
    (
        (-9.9, 51.5), (-8.3, 51.8), (-6.3, 52.2), (-6.0, 53.3), (-6.2, 54.1),
        (-5.5, 54.6), (-6.2, 55.2), (-7.5, 55.3), (-8.8, 54.6), (-9.9, 54.1),
        (-10.1, 53.4), (-9.5, 52.7), (-10.4, 52.1), (-9.9, 51.5),
    ),
    # Iceland
    (
        (-24.0, 65.5), (-22.5, 66.4), (-18.5, 66.1), (-14.5, 66.4), (-13.5, 65.0),
        (-15.5, 64.0), (-20.0, 63.4), (-22.7, 63.8), (-22.0, 64.5), (-24.0, 65.5),
    ),
    # Continental Europe & Eurasia (mainland west/north/south + Asia)
    (
        (-9.5, 38.7), (-9.3, 37.0), (-6.3, 36.2), (-5.4, 36.0), (-2.0, 36.7),
        (0.2, 38.7), (3.2, 42.4), (5.4, 43.3), (7.5, 43.8), (9.9, 44.0),
        (12.5, 41.8), (15.6, 38.0), (18.4, 40.0), (16.5, 41.2), (13.8, 45.6),
        (16.0, 43.5), (19.5, 41.0), (21.5, 38.0), (22.5, 36.5), (24.0, 38.0),
        (26.0, 40.5), (29.0, 41.2), (28.0, 43.0), (31.0, 46.5), (36.5, 45.2),
        (41.5, 41.6), (36.0, 41.5), (29.0, 41.0), (26.2, 39.5), (27.0, 37.0),
        (30.5, 36.2), (36.0, 36.0), (35.0, 32.0), (32.5, 31.2), (34.8, 29.5),
        (43.5, 12.6), (51.0, 15.0), (59.8, 22.5), (56.3, 26.2), (48.5, 29.9),
        (56.0, 26.5), (67.0, 24.8), (72.8, 19.0), (77.5, 8.1), (80.3, 13.1),
        (89.0, 22.0), (96.0, 16.5), (100.5, 13.5), (103.8, 1.3), (104.5, 10.0),
        (109.2, 13.0), (108.0, 21.0), (114.2, 22.3), (121.5, 31.2), (122.0, 37.5),
        (126.5, 37.5), (129.0, 35.1), (129.5, 40.0), (141.0, 53.0), (162.0, 60.0),
        (178.0, 66.0), (170.0, 69.5), (135.0, 71.5), (105.0, 77.0), (70.0, 73.0),
        (55.0, 70.0), (42.0, 67.0), (33.0, 69.5), (28.0, 71.0), (20.0, 70.0),
        (12.0, 66.0), (5.0, 61.0), (8.0, 58.0), (10.7, 59.9), (12.0, 57.7),
        (13.0, 55.4), (17.0, 56.2), (19.0, 59.3), (21.5, 65.5), (25.5, 65.0),
        (21.5, 60.5), (25.0, 60.1), (28.0, 60.0), (24.5, 59.4), (21.0, 56.0),
        (18.5, 54.4), (14.0, 54.0), (10.0, 54.5), (10.5, 57.5), (8.1, 56.5),
        (8.6, 54.0), (4.8, 53.0), (3.0, 51.2), (1.6, 50.9), (-1.9, 49.7),
        (-4.7, 48.4), (-2.2, 47.2), (-1.2, 44.5), (-2.0, 43.4), (-8.8, 43.0),
        (-9.5, 38.7),
    ),
    # Africa
    (
        (-5.6, 35.8), (-1.0, 35.8), (10.5, 37.2), (12.0, 33.0), (20.0, 32.0),
        (32.5, 31.2), (38.0, 22.0), (43.3, 12.6), (51.3, 11.9), (45.0, 2.0),
        (40.5, -10.5), (35.0, -20.0), (32.6, -26.0), (28.0, -33.0), (18.4, -34.4),
        (14.5, -23.0), (12.0, -15.0), (9.4, 0.4), (9.0, 4.5), (2.5, 6.4),
        (-7.5, 4.4), (-13.5, 9.5), (-17.5, 14.7), (-16.0, 21.0), (-13.0, 27.5),
        (-6.0, 35.7), (-5.6, 35.8),
    ),
    # North & Central America
    (
        (-168.0, 65.6), (-160.0, 71.0), (-135.0, 69.5), (-110.0, 69.0),
        (-95.0, 68.0), (-82.0, 62.5), (-78.0, 53.0), (-64.0, 60.0),
        (-55.6, 52.0), (-60.0, 46.5), (-67.0, 45.0), (-70.0, 42.0),
        (-75.5, 35.5), (-80.2, 25.8), (-82.5, 28.0), (-90.0, 29.0),
        (-97.2, 26.0), (-96.0, 19.2), (-90.5, 21.2), (-87.0, 21.3),
        (-88.0, 15.8), (-83.5, 15.0), (-83.0, 10.0), (-78.0, 8.5),
        (-80.0, 8.9), (-85.5, 10.5), (-92.2, 14.5), (-105.5, 20.5),
        (-110.0, 23.0), (-114.5, 31.5), (-117.1, 32.5), (-122.4, 37.8),
        (-124.5, 48.4), (-135.0, 57.0), (-150.0, 60.0), (-162.0, 55.5),
        (-166.0, 60.0), (-168.0, 65.6),
    ),
    # Greenland
    (
        (-44.0, 60.0), (-52.0, 64.0), (-54.0, 71.0), (-68.0, 76.5),
        (-50.0, 82.0), (-25.0, 83.0), (-18.0, 77.0), (-22.0, 70.0),
        (-36.0, 65.5), (-44.0, 60.0),
    ),
    # South America
    (
        (-78.0, 8.5), (-72.0, 11.5), (-62.0, 10.5), (-50.0, 1.5),
        (-35.0, -5.8), (-38.5, -13.0), (-41.0, -22.0), (-48.5, -28.0),
        (-53.5, -34.0), (-62.0, -40.5), (-67.5, -46.0), (-68.5, -55.0),
        (-74.0, -52.5), (-73.5, -42.0), (-71.6, -33.0), (-70.5, -18.5),
        (-77.1, -12.0), (-81.3, -4.5), (-79.5, 2.0), (-78.0, 8.5),
    ),
    # Australia
    (
        (114.0, -22.0), (122.0, -17.5), (131.0, -12.0), (136.5, -12.5),
        (142.5, -10.7), (146.0, -18.0), (153.5, -27.5), (150.0, -37.5),
        (144.8, -38.4), (138.5, -35.0), (131.0, -31.8), (121.9, -33.9),
        (115.1, -34.3), (114.0, -22.0),
    ),
    # Japan
    (
        (130.5, 31.5), (131.0, 34.0), (136.8, 34.8), (140.9, 36.0),
        (141.5, 41.4), (145.5, 43.3), (141.9, 45.4), (139.8, 41.0),
        (136.5, 37.0), (132.0, 34.5), (130.5, 31.5),
    ),
    # Madagascar
    (
        (49.3, -12.0), (50.4, -15.5), (47.5, -25.0), (44.0, -25.2),
        (44.3, -20.0), (47.5, -15.0), (49.3, -12.0),
    ),
)


def _transform_coords(
    lon: np.ndarray | Sequence[float],
    lat: np.ndarray | Sequence[float],
    crs: int | str = 4326,
) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 (lon, lat) arrays to target CRS (4326, 3857, or 27700)."""
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    try:
        epsg = int(str(crs).replace("EPSG:", ""))
    except ValueError:
        epsg = 4326

    if epsg == 4326:
        return lon_arr, lat_arr

    if epsg == 3857:
        r = 6378137.0
        lat_clip = np.clip(lat_arr, -85.05112878, 85.05112878)
        x = r * np.radians(lon_arr)
        y = r * np.log(np.tan(math.pi / 4.0 + np.radians(lat_clip) / 2.0))
        return x, y

    if epsg == 27700:
        # OSGB36 / British National Grid (Airy 1830 Transverse Mercator)
        a = 6377563.396
        b = 6356256.909
        f0 = 0.9996012717
        lat0 = math.radians(49.0)
        lon0 = math.radians(-2.0)
        n0 = -100000.0
        e0 = 400000.0
        e2 = 1.0 - (b * b) / (a * a)
        n = (a - b) / (a + b)
        n2 = n * n
        n3 = n * n * n

        phi = np.radians(lat_arr)
        lam = np.radians(lon_arr)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        tan_phi = np.tan(phi)

        nu = a * f0 / np.sqrt(1.0 - e2 * sin_phi * sin_phi)
        rho = a * f0 * (1.0 - e2) * ((1.0 - e2 * sin_phi * sin_phi) ** -1.5)
        eta2 = nu / rho - 1.0

        dphi = phi - lat0
        sphi = phi + lat0
        m = (
            b * f0 * (
                (1.0 + n + 1.25 * n2 + 1.25 * n3) * dphi
                - (3.0 * n + 3.0 * n2 + 2.625 * n3) * np.sin(dphi) * np.cos(sphi)
                + (1.875 * n2 + 1.875 * n3) * np.sin(2.0 * dphi) * np.cos(2.0 * sphi)
                - (35.0 / 24.0) * n3 * np.sin(3.0 * dphi) * np.cos(3.0 * sphi)
            )
        )
        i_val = m + n0
        ii_val = (nu / 2.0) * sin_phi * cos_phi
        iii_val = (nu / 24.0) * sin_phi * (cos_phi ** 3) * (5.0 - tan_phi ** 2 + 9.0 * eta2)
        iiia_val = (nu / 720.0) * sin_phi * (cos_phi ** 5) * (61.0 - 58.0 * tan_phi ** 2 + tan_phi ** 4)
        iv_val = nu * cos_phi
        v_val = (nu / 6.0) * (cos_phi ** 3) * (nu / rho - tan_phi ** 2)
        vi_val = (nu / 120.0) * (cos_phi ** 5) * (
            5.0 - 18.0 * tan_phi ** 2 + tan_phi ** 4 + 14.0 * eta2 - 58.0 * tan_phi ** 2 * eta2
        )
        dlam = lam - lon0
        north = i_val + ii_val * dlam ** 2 + iii_val * dlam ** 4 + iiia_val * dlam ** 6
        east = e0 + iv_val * dlam + v_val * dlam ** 3 + vi_val * dlam ** 5
        return east, north

    warnings.warn(
        f"CRS {crs!r} requested without pyproj; falling back to WGS84 (4326).",
        UserWarning,
        stacklevel=3,
    )
    return lon_arr, lat_arr


def _validate_map_res(map_res: int | str) -> None:
    if map_res not in _VALID_MAP_RES:
        raise ValueError(
            "`map_res` must be one of 10/'large', 50/'medium', or 110/'small'."
        )


def _resolve_map_style(
    theme: str | ThemeConfig | None,
    map_cols: Any,
    map_border: str | None,
    map_alpha: float | None,
    map_lwd: float | None,
    map_lty: int | str | None,
    grid_col: str | None,
) -> dict[str, Any]:
    defaults = get_theme_map(theme)
    return {
        "fill": defaults["fill"] if map_cols is None else map_cols,
        "border": defaults["border"] if map_border is None else map_border,
        "alpha": defaults["alpha"] if map_alpha is None else float(map_alpha),
        "lwd": defaults["lwd"] if map_lwd is None else float(map_lwd),
        "lty": defaults["lty"] if map_lty is None else map_lty,
        "grid": defaults["grid"] if grid_col is None else grid_col,
    }


def _draw_worldmap(
    ax: mpl.axes.Axes,
    crs: int | str = 4326,
    map_fill: bool = True,
    map_cols: Any = "#D9D9D9",
    map_border: str = "#666666",
    map_alpha: float = 0.5,
    map_lwd: float = 1.0,
    map_lty: int | str = 1,
    zorder: int = 1,
) -> None:
    """Draw world/UK/Europe coastline polygons onto an Axes."""
    if not map_fill:
        fill_cols = ["none"]
    else:
        raw_cols = [map_cols] if isinstance(map_cols, str) else list(map_cols)
        fill_cols = [_r_color_to_mpl(c) for c in raw_cols] or ["none"]

    edge_col = _r_color_to_mpl(map_border)
    ls = resolve_linetype(map_lty)
    lw = max(0.2, float(map_lwd) * 0.5)

    for idx, poly in enumerate(_WORLD_COASTLINES):
        lons = [pt[0] for pt in poly]
        lats = [pt[1] for pt in poly]
        xs, ys = _transform_coords(lons, lats, crs=crs)
        xy = np.column_stack([xs, ys])
        fc = fill_cols[idx % len(fill_cols)]
        patch = Polygon(
            xy,
            closed=True,
            facecolor=fc,
            edgecolor=edge_col,
            alpha=float(map_alpha) if map_fill else 1.0,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
        ax.add_patch(patch)


def _configure_map_axes(
    axes_list: Sequence[mpl.axes.Axes],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    grid_col: str,
    grid_nx: int,
    grid_ny: int,
    expand: bool = True,
) -> None:
    """Set limits, pretty grid ticks, and map gridline styling."""
    x0, x1 = float(xlim[0]), float(xlim[1])
    y0, y1 = float(ylim[0]), float(ylim[1])
    if x0 == x1:
        x0, x1 = x0 - 0.5, x1 + 0.5
    if y0 == y1:
        y0, y1 = y0 - 0.5, y1 + 0.5
    if expand:
        dx = (x1 - x0) * 0.05
        dy = (y1 - y0) * 0.05
        x0, x1 = x0 - dx, x1 + dx
        y0, y1 = y0 - dy, y1 + dy

    g_col = _r_color_to_mpl(grid_col)
    show_grid = not (grid_col in ("transparent", "none") or (grid_nx == 0 and grid_ny == 0))

    xticks = _r_pretty(x0, x1, n=max(1, int(grid_nx))) if grid_nx > 0 else np.array([])
    yticks = _r_pretty(y0, y1, n=max(1, int(grid_ny))) if grid_ny > 0 else np.array([])
    xticks = xticks[(xticks >= x0 - 1e-9) & (xticks <= x1 + 1e-9)]
    yticks = yticks[(yticks >= y0 - 1e-9) & (yticks <= y1 + 1e-9)]

    for ax in axes_list:
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_axisbelow(False)
        if grid_nx > 0:
            ax.set_xticks(xticks)
        else:
            ax.set_xticks([])
        if grid_ny > 0:
            ax.set_yticks(yticks)
        else:
            ax.set_yticks([])

        if show_grid:
            if grid_nx > 0:
                ax.xaxis.grid(True, color=g_col, linewidth=0.35, linestyle="--")
            else:
                ax.xaxis.grid(False)
            if grid_ny > 0:
                ax.yaxis.grid(True, color=g_col, linewidth=0.35, linestyle="--")
            else:
                ax.yaxis.grid(False)
            if g_col != "none":
                ax.tick_params(axis="both", labelcolor=g_col)
        else:
            ax.grid(False)


def _apply_figure_titles(
    fig: mpl.figure.Figure,
    axes_list: Sequence[mpl.axes.Axes],
    cfg: ThemeConfig,
    extra_args: dict[str, Any],
    auto_text: bool,
) -> None:
    labels = labs_openair(
        extra_args=extra_args,
        auto_text=auto_text,
        x=None,
        y=None,
    )
    if labels["x"] is not None and axes_list:
        if len(axes_list) == 1:
            axes_list[0].set_xlabel(labels["x"], color=cfg.axis_title_x_color, fontsize=cfg.base_size)
        else:
            fig.supxlabel(labels["x"], color=cfg.axis_title_x_color, fontsize=cfg.base_size)
    if labels["y"] is not None and axes_list:
        if len(axes_list) == 1:
            axes_list[0].set_ylabel(labels["y"], color=cfg.axis_title_y_color, fontsize=cfg.base_size)
        else:
            fig.supylabel(labels["y"], color=cfg.axis_title_y_color, fontsize=cfg.base_size)
    title_x = 0.04 if cfg.title_align == "left" else 0.5
    if labels["title"] is not None:
        fig.suptitle(
            labels["title"],
            x=title_x,
            y=0.965,
            ha=cfg.title_align,
            color=cfg.text_color,
            fontsize=cfg.base_size * cfg.title_size_rel,
            fontweight="bold",
        )


def _check_key_header(key_title: str | None, extra_args: dict[str, Any]) -> str | None:
    has_header = "key_header" in extra_args or "key.header" in extra_args
    has_footer = "key_footer" in extra_args or "key.footer" in extra_args
    if has_header or has_footer:
        warnings.warn(
            "`key_header` and `key_footer` are deprecated. Use `key_title` instead.",
            UserWarning,
            stacklevel=3,
        )
        parts = [
            extra_args.get("key_header", extra_args.get("key.header")),
            extra_args.get("key_footer", extra_args.get("key.footer")),
        ]
        parts = [str(p) for p in parts if p is not None]
        if parts:
            return "\n".join(parts)
    return key_title


def _capture_extra(kwargs: dict[str, Any]) -> dict[str, Any]:
    extra = dict(kwargs)
    if "col" in extra and "colour" not in extra:
        extra["colour"] = extra["col"]
    if "lty" in extra and "linetype" not in extra:
        extra["linetype"] = extra["lty"]
    if "lwd" in extra and "linewidth" not in extra:
        extra["linewidth"] = extra["lwd"]
    if "cex" in extra and "size" not in extra:
        extra["size"] = float(extra["cex"]) * 5.0
    if "main" in extra and "title" not in extra:
        extra["title"] = extra["main"]
    if "sub" in extra and "caption" not in extra:
        extra["caption"] = extra["sub"]
    return extra


def _iter_panels(
    df: pd.DataFrame,
    type_cols: list[str] | None,
) -> tuple[list[str], dict[str, pd.DataFrame]]:
    if not type_cols:
        return ["default"], {"default": df}

    if len(type_cols) == 1:
        col = type_cols[0]
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            levels = [str(lv) for lv in df[col].cat.categories]
        else:
            levels = sorted(df[col].dropna().astype(str).unique().tolist())
        panels: dict[str, pd.DataFrame] = {}
        for lv in levels:
            panels[lv] = df[df[col].astype(str) == lv]
        return levels, panels

    c1, c2 = type_cols
    l1 = (
        [str(v) for v in df[c1].cat.categories]
        if isinstance(df[c1].dtype, pd.CategoricalDtype)
        else sorted(df[c1].dropna().astype(str).unique().tolist())
    )
    l2 = (
        [str(v) for v in df[c2].cat.categories]
        if isinstance(df[c2].dtype, pd.CategoricalDtype)
        else sorted(df[c2].dropna().astype(str).unique().tolist())
    )
    levels = []
    panels = {}
    for v1 in l1:
        for v2 in l2:
            key = f"{v1}, {v2}"
            sub = df[(df[c1].astype(str) == v1) & (df[c2].astype(str) == v2)]
            levels.append(key)
            panels[key] = sub
    return levels, panels


def _pam_clustering(dist_mat: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Kaufman & Rousseeuw (1990) PAM (BUILD + SWAP) matching R ``cluster::pam``."""
    n = dist_mat.shape[0]
    if k < 1 or k > n:
        raise ValueError(f"`n_cluster` ({k}) must be between 1 and number of trajectories ({n}).")
    if k == 1:
        medoid = int(np.argmin(dist_mat.sum(axis=1)))
        return np.array([medoid], dtype=np.int64), np.ones(n, dtype=np.int64)
    if k == n:
        return np.arange(n, dtype=np.int64), np.arange(1, n + 1, dtype=np.int64)

    # BUILD phase
    total_dists = dist_mat.sum(axis=1)
    medoids = [int(np.argmin(total_dists))]
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids[0]] = True
    d_nearest = dist_mat[:, medoids[0]].copy()

    for _ in range(1, k):
        candidates = np.flatnonzero(~is_medoid)
        gains = np.maximum(0.0, d_nearest[None, :] - dist_mat[candidates, :]).sum(axis=1)
        best_cand = int(candidates[int(np.argmax(gains))])
        medoids.append(best_cand)
        is_medoid[best_cand] = True
        d_nearest = np.minimum(d_nearest, dist_mat[:, best_cand])

    med_arr = np.array(medoids, dtype=np.int64)

    # SWAP phase
    for _ in range(200):
        med_dists = dist_mat[:, med_arr]
        order = np.argsort(med_dists, axis=1)
        nearest_idx = order[:, 0]
        second_idx = order[:, 1]
        d1 = med_dists[np.arange(n), nearest_idx]
        d2 = med_dists[np.arange(n), second_idx]

        best_delta = -1e-12
        best_swap: tuple[int, int] | None = None
        non_medoids = np.flatnonzero(~is_medoid)

        for m_pos in range(k):
            mask_m = nearest_idx == m_pos
            other_d = np.where(mask_m, d2, d1)
            # Cost change if medoid m_pos is swapped out for h
            for h in non_medoids:
                dh = dist_mat[:, h]
                delta = float(np.sum(np.minimum(other_d, dh) - d1))
                if delta < best_delta:
                    best_delta = delta
                    best_swap = (m_pos, int(h))

        if best_swap is None:
            break
        m_pos, h_new = best_swap
        is_medoid[med_arr[m_pos]] = False
        is_medoid[h_new] = True
        med_arr[m_pos] = h_new

    med_arr.sort()
    final_dists = dist_mat[:, med_arr]
    raw_labels = np.argmin(final_dists, axis=1)
    # Renumber clusters 1..k in order of first appearance (matching cluster::pam)
    remap: dict[int, int] = {}
    labels = np.empty(n, dtype=np.int64)
    for idx, r_lbl in enumerate(raw_labels):
        r_int = int(r_lbl)
        if r_int not in remap:
            remap[r_int] = len(remap) + 1
        labels[idx] = remap[r_int]
    return med_arr, labels


def _smooth_trajgrid(
    mydata: pd.DataFrame,
    z: str,
    k: int = 50,
    dist: float = 0.05,
) -> pd.DataFrame:
    """Smooth gridded trajectory statistic onto a 101x101 surface with distance masking."""
    df = mydata.dropna(subset=["xgrid", "ygrid", z]).copy()
    if len(df) < 4:
        return df[["xgrid", "ygrid", z]].reset_index(drop=True)

    x_obs = df["xgrid"].to_numpy(dtype=np.float64)
    y_obs = df["ygrid"].to_numpy(dtype=np.float64)
    z_obs = df[z].to_numpy(dtype=np.float64)

    x_min, x_max = float(np.min(x_obs)), float(np.max(x_obs))
    y_min, y_max = float(np.min(y_obs)), float(np.max(y_obs))
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else 1.0

    pts_norm = np.column_stack([(x_obs - x_min) / x_span, (y_obs - y_min) / y_span])
    non_neg = bool(np.all(z_obs >= 0.0))
    target = np.sqrt(z_obs) if non_neg else z_obs

    smoothing = max(0.05, float(len(df)) / max(10.0, float(k)))
    try:
        rbf = RBFInterpolator(pts_norm, target, kernel="thin_plate_spline", smoothing=smoothing)
    except Exception:
        rbf = RBFInterpolator(pts_norm, target, kernel="linear", smoothing=smoothing)

    res = 101
    xs = np.linspace(x_min, x_max, res)
    ys = np.linspace(y_min, y_max, res)
    gx, gy = np.meshgrid(xs, ys)
    wsp = gx.ravel()
    wdp = gy.ravel()
    grid_norm = np.column_stack([(wsp - x_min) / x_span, (wdp - y_min) / y_span])

    pred = rbf(grid_norm)
    if non_neg:
        pred = np.maximum(0.0, pred) ** 2

    tree = cKDTree(pts_norm)
    nn_dist, _ = tree.query(grid_norm)
    pred = np.where(nn_dist > float(dist), np.nan, pred)

    out = pd.DataFrame({"xgrid": wsp, "ygrid": wdp, z: pred})
    return out.dropna(subset=[z]).reset_index(drop=True)


def _calc_sqtba(
    mydata: pd.DataFrame,
    r_grid: pd.DataFrame,
    pollutant: str,
    min_bin: int,
    lon_col: str = "lon",
    lat_col: str = "lat",
) -> pd.DataFrame:
    """Python wrapper around ``calc_sqtba_cpp`` matching R ``calc_sqtba``."""
    traj_df = mydata[mydata["hour.inc"].abs() > 1].copy()
    traj_df["weight"] = 1.0 / traj_df.groupby("date", sort=False)["date"].transform("count")

    grid_df = r_grid.sort_values(["lat", "lon"], kind="mergesort").reset_index(drop=True)

    res = calc_sqtba_cpp(
        traj_lat=traj_df[lat_col].to_numpy(dtype=np.float64),
        traj_lon=traj_df[lon_col].to_numpy(dtype=np.float64),
        traj_sigma=traj_df["sigma"].to_numpy(dtype=np.float64),
        traj_pollutant=traj_df[pollutant].to_numpy(dtype=np.float64),
        traj_weight=traj_df["weight"].to_numpy(dtype=np.float64),
        grid_lat=grid_df["lat"].to_numpy(dtype=np.float64),
        grid_lon=grid_df["lon"].to_numpy(dtype=np.float64),
    )

    grid_result = grid_df.copy()
    grid_result["Q"] = res["Q"]
    grid_result["Q_c"] = res["Q_c"]
    grid_result["SQTBA"] = np.where(grid_result["Q"] > 0.0, grid_result["Q_c"] / grid_result["Q"], 0.0)
    grid_result["lat_rnd"] = np.round(grid_result["lat"]).astype(np.int64)
    grid_result["lon_rnd"] = np.round(grid_result["lon"]).astype(np.int64)

    counts = (
        mydata.assign(
            lat_rnd=np.round(mydata[lat_col]).astype(np.int64),
            lon_rnd=np.round(mydata[lon_col]).astype(np.int64),
        )
        .groupby(["lat_rnd", "lon_rnd"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    counts = counts[counts["n"] >= min_bin]

    merged = grid_result.merge(counts, on=["lat_rnd", "lon_rnd"], how="inner")
    return merged.rename(columns={"lon": "xgrid", "lat": "ygrid"})


def _get_continuous_norm(
    vals: np.ndarray,
    trans: Any,
    limits: Sequence[float] | None,
) -> Normalize:
    vmin = float(limits[0]) if limits is not None and limits[0] is not None else float(np.nanmin(vals))
    vmax = float(limits[1]) if limits is not None and limits[1] is not None else float(np.nanmax(vals))
    if trans is True or (isinstance(trans, str) and trans.lower() in ("log", "log10")):
        lo = max(vmin, 1e-6)
        hi = max(vmax, lo * 1.01)
        return LogNorm(vmin=lo, vmax=hi, clip=True)
    if vmin == vmax:
        vmax = vmin + 1e-9
    return Normalize(vmin=vmin, vmax=vmax, clip=True)


def trajPlot(
    mydata: pd.DataFrame,
    lon: str = "lon",
    lat: str = "lat",
    pollutant: str | None = None,
    type: str | Sequence[str] | None = None,
    group: str | None = None,
    cols: Any = None,
    theme: str | ThemeConfig | None = "default",
    crs: int = 4326,
    map: bool = True,
    map_res: int | str = "medium",
    map_fill: bool = True,
    map_cols: Any = None,
    map_border: str | None = None,
    map_alpha: float | None = None,
    map_lwd: float | None = None,
    map_lty: int | str | None = None,
    grid_col: str | None = None,
    grid_nx: int = 9,
    grid_ny: int | None = None,
    npoints: int | float | None = 12,
    origin: bool = True,
    key_title: str | None = None,
    key_position: str = "right",
    key_columns: int | None = None,
    key_rows: int | None = None,  # noqa: ARG001
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Plot HYSPLIT back trajectories with optional conditioning and pollutant colouring."""
    type_cols = normalise_type(type)
    group_norm = normalise_type(group)
    group_var: str | None = group_norm[0] if group_norm else None

    _validate_map_res(map_res)
    key_position = check_key_position(key_position, key)

    if cols is None:
        cols = get_theme_cols("default", theme, "seq")
    map_style = _resolve_map_style(theme, map_cols, map_border, map_alpha, map_lwd, map_lty, grid_col)
    if grid_ny is None:
        grid_ny = grid_nx

    group_is_pollutant = pollutant is not None and group_var is None
    if group_var is None:
        group_var = pollutant

    vars_needed: list[str] = ["date", "date2", lat, lon, "hour.inc"]
    if pollutant is not None:
        vars_needed.append(pollutant)
    if group_var is not None:
        if group_var in date_types:
            if "date" not in vars_needed:
                vars_needed.append("date")
        elif group_var not in vars_needed:
            vars_needed.append(group_var)
    vars_needed = list(dict.fromkeys(vars_needed))

    check_type(type_cols, max_types=2)
    df = check_prep(mydata, vars_needed, type_cols, require_data=True)
    df = cutData(df, type=type_cols, **kwargs)

    group_is_binned = (
        not group_is_pollutant
        and group_var is not None
        and group_var in df.columns
        and pd.api.types.is_numeric_dtype(df[group_var])
    )
    if not group_is_pollutant and group_var is not None:
        df = cutData(df, type=group_var, is_axis=True)

    if group_var is None:
        df["theGroup"] = pd.Categorical(["(all)"] * len(df), categories=["(all)"])
        group_var = "theGroup"

    df = df[df[lat].notna() & df[lon].notna()].copy()
    df = df.sort_values(["date", "hour.inc"], kind="mergesort").reset_index(drop=True)

    df["len"] = df.groupby("date", sort=False)[lat].transform("count")
    if len(df) > 0:
        len_counts = df["len"].abs().value_counts().sort_index()
        modal_len = int(len_counts.idxmax())
        df = df[df["len"] == modal_len].copy().reset_index(drop=True)

    dup_subset = ["date", "date2", group_var] + (list(type_cols) if type_cols else [])
    if df.duplicated(subset=dup_subset).any():
        raise ValueError(
            "Duplicates in `date2` detected. Does `mydata` contain multiple trajectories from different origins? "
            "Try setting `type` or `group` to silence this error."
        )

    extra_args = _capture_extra(kwargs)
    resolved_key_title = group_var if (key_title is None and group_var != "theGroup") else key_title
    resolved_key_title = _check_key_header(resolved_key_title, extra_args)

    plot_type = extra_args.get("plot_type", extra_args.get("plot.type", "l"))
    pt_size = float(extra_args.get("size", 1.0))
    linetype = resolve_linetype(extra_args.get("linetype", 1))
    linewidth = float(extra_args.get("linewidth", 1.0))
    alpha = float(extra_args.get("alpha", 1.0))

    x_proj, y_proj = _transform_coords(df[lon].to_numpy(), df[lat].to_numpy(), crs=crs)
    df = df.copy()
    df["_x_proj"] = x_proj
    df["_y_proj"] = y_proj

    xlim = tuple(extra_args["xlim"]) if "xlim" in extra_args else (float(np.min(x_proj)), float(np.max(x_proj)))
    ylim = tuple(extra_args["ylim"]) if "ylim" in extra_args else (float(np.min(y_proj)), float(np.max(y_proj)))

    panel_names, panel_dfs = _iter_panels(df, type_cols)
    fig, axes_map, cfg = create_facet_figure(
        panels=panel_names if type_cols else None,
        nrow=extra_args.get("nrow"),
        ncol=extra_args.get("ncol"),
        wd_layout=(type_cols == ["wd"]),
        wd_res=int(extra_args.get("wd_res", extra_args.get("wd.res", 8))),
        coord="sf",
        theme=theme,
        key_position=key_position,
        extra_args=extra_args,
        auto_text=auto_text,
    )
    axes_list = list(axes_map.values())

    is_discrete = (
        isinstance(df[group_var].dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(df[group_var])
        or pd.api.types.is_string_dtype(df[group_var])
        or pd.api.types.is_bool_dtype(df[group_var])
    )

    if is_discrete:
        if isinstance(df[group_var].dtype, pd.CategoricalDtype):
            levels = [str(lv) for lv in df[group_var].cat.categories]
        else:
            levels = sorted(df[group_var].dropna().astype(str).unique().tolist())
        palette = resolve_colour_opts(cols, n=max(1, len(levels)))
        col_map = {lv: palette[i] for i, lv in enumerate(levels)}
        norm = None
        cmap = None
    else:
        levels = []
        col_map = {}
        hex_list = resolve_colour_opts(cols, n=100)
        cmap = LinearSegmentedColormap.from_list("openair_traj", hex_list)
        if pd.api.types.is_datetime64_any_dtype(df[group_var]):
            raw_vals = mdates.date2num(pd.to_datetime(df[group_var]).dt.to_pydatetime())
        else:
            raw_vals = df[group_var].to_numpy(dtype=np.float64)
        norm = _get_continuous_norm(raw_vals, trans=False, limits=extra_args.get("limits"))

    has_npoints = npoints is not None and not (isinstance(npoints, float) and math.isnan(npoints)) and npoints != 0

    for pname, ax in axes_map.items():
        if map:
            _draw_worldmap(
                ax,
                crs=crs,
                map_fill=map_fill,
                map_cols=map_style["fill"],
                map_border=map_style["border"],
                map_alpha=map_style["alpha"],
                map_lwd=map_style["lwd"],
                map_lty=map_style["lty"],
                zorder=1,
            )

        sub = panel_dfs[pname]
        if len(sub) == 0:
            continue

        for _, traj_grp in sub.groupby(["date", group_var] if is_discrete else ["date"], sort=False, observed=True):
            xs = traj_grp["_x_proj"].to_numpy(dtype=np.float64)
            ys = traj_grp["_y_proj"].to_numpy(dtype=np.float64)
            if is_discrete:
                c = col_map[str(traj_grp[group_var].iloc[0])]
                if plot_type != "p":
                    ax.plot(
                        xs,
                        ys,
                        color=c,
                        linestyle=linetype,
                        linewidth=max(0.4, linewidth / 1.5),
                        alpha=alpha,
                        zorder=3,
                    )
                if has_npoints:
                    pt_mask = (traj_grp["hour.inc"].to_numpy(dtype=np.float64) % float(npoints)) == 0
                    if np.any(pt_mask):
                        ax.scatter(
                            xs[pt_mask],
                            ys[pt_mask],
                            color=c,
                            s=(pt_size * 4.0) ** 2,
                            alpha=alpha,
                            zorder=4,
                            linewidths=0,
                        )
            else:
                if pd.api.types.is_datetime64_any_dtype(traj_grp[group_var]):
                    c_vals = mdates.date2num(pd.to_datetime(traj_grp[group_var]).dt.to_pydatetime())
                else:
                    c_vals = traj_grp[group_var].to_numpy(dtype=np.float64)

                if plot_type != "p" and len(xs) >= 2:
                    pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
                    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
                    seg_vals = 0.5 * (c_vals[:-1] + c_vals[1:])
                    lc = LineCollection(
                        segs,
                        cmap=cmap,
                        norm=norm,
                        linestyles=linetype,
                        linewidths=max(0.4, linewidth / 1.5),
                        alpha=alpha,
                        zorder=3,
                    )
                    lc.set_array(seg_vals)
                    ax.add_collection(lc)

                if has_npoints:
                    pt_mask = (traj_grp["hour.inc"].to_numpy(dtype=np.float64) % float(npoints)) == 0
                    if np.any(pt_mask):
                        ax.scatter(
                            xs[pt_mask],
                            ys[pt_mask],
                            c=c_vals[pt_mask],
                            cmap=cmap,
                            norm=norm,
                            s=(pt_size * 4.0) ** 2,
                            alpha=alpha,
                            zorder=4,
                            linewidths=0,
                        )

        if origin:
            orig = sub[sub["hour.inc"] == 0][["_x_proj", "_y_proj"]].drop_duplicates()
            if len(orig) > 0:
                ax.scatter(
                    orig["_x_proj"].to_numpy(),
                    orig["_y_proj"].to_numpy(),
                    color="black",
                    s=28,
                    zorder=5,
                )

    _configure_map_axes(
        axes_list,
        xlim=xlim,
        ylim=ylim,
        grid_col=map_style["grid"],
        grid_nx=grid_nx,
        grid_ny=grid_ny,
        expand=True,
    )
    _apply_figure_titles(fig, axes_list, cfg, extra_args, auto_text=auto_text)

    if is_discrete:
        if len(levels) > 1 and key_position != "none":
            handles = [
                Line2D([0], [0], color=col_map[lv], linewidth=max(1.2, linewidth), linestyle=linetype)
                for lv in levels
            ]
            add_openair_legend(
                fig,
                handles=handles,
                labels=levels,
                key_position=key_position,
                title=resolved_key_title,
                reverse=group_is_binned,
                ncol=key_columns,
                theme=theme,
                auto_text=auto_text,
            )
    else:
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cb = add_openair_colorbar(
            fig,
            sm,
            axes=axes_list,
            key_position=key_position,
            title=resolved_key_title,
            theme=theme,
            auto_text=auto_text,
        )
        if cb is not None and pd.api.types.is_datetime64_any_dtype(df[group_var]):
            cb.ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    out_df = df.drop(columns=["_x_proj", "_y_proj"])
    return OpenairResult(plot=fig, data=out_df, call="trajPlot(...)")


def trajLevel(
    mydata: pd.DataFrame,
    lon: str = "lon",
    lat: str = "lat",
    pollutant: str = "height",
    type: str | Sequence[str] | None = None,
    smooth: bool | int = False,
    statistic: str = "frequency",
    percentile: float = 90.0,
    lon_inc: float = 1.0,
    lat_inc: float | None = None,
    limits: Sequence[float] | None = None,
    breaks: Any = _UNSET,
    trans: Any = _UNSET,
    min_bin: int = 1,
    _combine: str | None = None,
    sigma: float = 1.5,
    cols: Any = None,
    theme: str | ThemeConfig | None = "default",
    crs: int = 4326,
    map: bool = True,
    map_res: int | str = "medium",
    map_fill: bool = True,
    map_cols: Any = None,
    map_border: str | None = None,
    map_alpha: float | None = 0.3,
    map_lwd: float | None = None,
    map_lty: int | str | None = None,
    grid_col: str | None = None,
    grid_nx: int = 9,
    grid_ny: int | None = None,
    origin: bool = True,
    key_title: str | None = None,
    key_position: str = "right",
    key_columns: int | None = None,
    key_rows: int | None = None,  # noqa: ARG001
    auto_text: bool = True,
    plot: bool = True,
    key: bool | None = None,
    **kwargs: Any,
) -> OpenairResult:
    """Plot gridded back-trajectory statistics (frequency, hexbin, difference, PSCF, CWT, SQTBA)."""
    type_cols = normalise_type(type)
    _validate_map_res(map_res)
    key_position = check_key_position(key_position, key)

    if lat_inc is None:
        lat_inc = lon_inc
    if grid_ny is None:
        grid_ny = grid_nx
    if _combine is None and "combine" in kwargs:
        _combine = kwargs.pop("combine")

    if cols is None:
        cols = get_theme_cols("default", theme, "seq")
    map_style = _resolve_map_style(theme, map_cols, map_border, map_alpha, map_lwd, map_lty, grid_col)

    stat = statistic.lower()
    if stat not in _VALID_STATISTICS:
        raise ValueError(f"`statistic` must be one of {_VALID_STATISTICS}, got {statistic!r}.")
    if stat == "sqtba" and type_cols is not None:
        raise ValueError("`type` not available when `statistic` is 'sqtba'.")

    extra_args = _capture_extra(kwargs)
    if "method" in extra_args:
        warnings.warn(
            "`method` is no longer supported in `trajLevel`, please use `statistic`.",
            UserWarning,
            stacklevel=2,
        )
        if str(extra_args["method"]).lower() == "hexbin":
            warnings.warn("Setting `statistic` to 'hexbin'.", UserWarning, stacklevel=2)
            stat = "hexbin"

    vars_needed: list[str] = ["date", lat, lon, "hour.inc", pollutant]
    if _combine is not None and _combine not in vars_needed:
        vars_needed.append(_combine)

    check_type(type_cols, max_types=2)
    df = check_prep(mydata, vars_needed, type_cols, require_data=True)
    df = check_numeric(df, [lat, lon, pollutant])

    if key_title is None:
        default_headers = {
            "frequency": "% trajectories",
            "hexbin": "Counts",
            "pscf": "PSCF \nprobability",
            "sqtba": f"SQTBA \n(Normalised)\n{pollutant}" if _combine else f"SQTBA \n{pollutant}",
            "difference": f"gridded differences\n({percentile}th percentile)",
            "cwt": None,
        }
        key_title = default_headers[stat]
        key_title = _check_key_header(key_title, extra_args)

    df = cutData(df, type=type_cols, **kwargs)
    df = df[df[lat].notna() & df[lon].notna()].copy()

    origins_df = (
        df[df["hour.inc"] == 0]
        .drop_duplicates(subset=[lat, lon] + (list(type_cols) if type_cols else []))
        .copy()
    )

    if stat != "sqtba":
        df["ygrid"] = round_any(df[lat].to_numpy(), lat_inc)
        df["xgrid"] = round_any(df[lon].to_numpy(), lon_inc)
        keep_cols = ["date", "xgrid", "ygrid", "hour.inc"] + (list(type_cols) if type_cols else []) + [pollutant]
        df = df[keep_cols].copy()
    else:
        keep_cols = (
            ["date", lon, lat, "hour.inc"]
            + (list(type_cols) if type_cols else [])
            + [pollutant]
            + ([_combine] if _combine else [])
        )
        df = df[keep_cols].copy()

    group_vars = ["xgrid", "ygrid"] + (list(type_cols) if type_cols else [])
    original_data = df.copy()
    out_data: pd.DataFrame

    if stat == "cwt":
        grouped = (
            df.groupby(group_vars, observed=True, sort=True, as_index=False)
            .agg(count=("date", "count"), **{pollutant: (pollutant, "mean")})
        )
        cnt = grouped["count"]
        val = grouped[pollutant].to_numpy(dtype=np.float64).copy()
        val[(cnt > 20) & (cnt <= 80)] *= 0.7
        val[(cnt > 10) & (cnt <= 20)] *= 0.42
        val[cnt <= 10] *= 0.05
        grouped[pollutant] = val
        out_data = grouped
        if smooth:
            out_data = map_type(out_data, type_cols, lambda sub: _smooth_trajgrid(sub, z=pollutant))
        out_data.insert(0, "statistic", stat)
        if breaks is not _UNSET and len(out_data) > 0:
            b_opts = resolve_break_opts(breaks, extra_args)
            out_data[pollutant] = cut_plot_breaks(out_data[pollutant], b_opts)

    elif stat in ("frequency", "hexbin"):
        grouped = (
            df.groupby(group_vars, observed=True, sort=True, as_index=False)
            .agg(count=("date", "count"))
        )
        max_cnt = float(grouped["count"].max()) if len(grouped) > 0 else 1.0
        grouped[pollutant] = 100.0 * grouped["count"].to_numpy(dtype=np.float64) / max(1.0, max_cnt)
        if smooth:
            grouped = map_type(grouped, type_cols, lambda sub: _smooth_trajgrid(sub, z=pollutant))
        if breaks is _UNSET:
            b_opts = resolve_break_opts(
                breakOpts(
                    breaks=[0, 1, 5, 10, 25, 100],
                    labels=["0 to 1", "1 to 5", "5 to 10", "10 to 25", "25 to 100"],
                    include_lowest=True,
                ),
                extra_args=extra_args,
            )
        else:
            b_opts = resolve_break_opts(breaks, extra_args)
        if len(grouped) > 0:
            grouped[pollutant] = cut_plot_breaks(grouped[pollutant], b_opts)
        out_data = grouped
        out_data.insert(0, "statistic", stat)

    elif stat == "pscf":
        q_thresh = float(np.nanquantile(df[pollutant].to_numpy(dtype=np.float64), percentile / 100.0))
        df["_above"] = (df[pollutant] > q_thresh).astype(np.float64)
        grouped = (
            df.groupby(group_vars, observed=True, sort=True, as_index=False)
            .agg(count=("date", "count"), _hi=("_above", "sum"))
        )
        grouped[pollutant] = grouped["_hi"] / grouped["count"]
        grouped = grouped.drop(columns=["_hi"])

        n_mean = float(grouped["count"].mean()) if len(grouped) > 0 else 0.0
        cnt = grouped["count"]
        val = grouped[pollutant].to_numpy(dtype=np.float64).copy()
        val[(cnt > n_mean) & (cnt <= 2.0 * n_mean)] *= 0.75
        val[(cnt > 0.5 * n_mean) & (cnt <= n_mean)] *= 0.5
        val[cnt <= 0.5 * n_mean] *= 0.15
        grouped[pollutant] = val

        out_data = grouped
        if smooth:
            out_data = map_type(out_data, type_cols, lambda sub: _smooth_trajgrid(sub, z=pollutant))
        out_data.insert(0, "percentile", percentile)
        out_data.insert(0, "statistic", stat)
        if breaks is not _UNSET and len(out_data) > 0:
            b_opts = resolve_break_opts(breaks, extra_args)
            out_data[pollutant] = cut_plot_breaks(out_data[pollutant], b_opts)

    elif stat == "sqtba":
        df["sigma"] = float(sigma) * df["hour.inc"].abs()
        df = df.dropna(subset=[pollutant]).copy()
        lat_lo = float(round(float(np.quantile(df[lat], 0.002))))
        lat_hi = float(round(float(np.quantile(df[lat], 0.998))))
        lon_lo = float(round(float(np.quantile(df[lon], 0.002))))
        lon_hi = float(round(float(np.quantile(df[lon], 0.998))))
        lat_seq = np.arange(lat_lo, lat_hi + 1e-12, float(lat_inc))
        lon_seq = np.arange(lon_lo, lon_hi + 1e-12, float(lon_inc))
        glat, glon = np.meshgrid(lat_seq, lon_seq, indexing="ij")
        r_grid = pd.DataFrame({"lat": glat.ravel(), "lon": glon.ravel()})

        if _combine is None:
            sq_df = _calc_sqtba(df, r_grid, pollutant, min_bin, lon_col=lon, lat_col=lat)
            sq_df = sq_df.rename(columns={"SQTBA": pollutant, "n": "count"})
        else:
            site_frames: list[pd.DataFrame] = []
            for _, site_df in df.groupby(_combine, observed=True, sort=True):
                res_s = _calc_sqtba(site_df, r_grid, pollutant, min_bin, lon_col=lon, lat_col=lat)
                mean_sq = float(res_s["SQTBA"].mean()) if len(res_s) > 0 else 1.0
                res_s["SQTBA_norm"] = res_s["SQTBA"] / (mean_sq if mean_sq != 0 else 1.0)
                site_frames.append(res_s)
            all_sites = pd.concat(site_frames, ignore_index=True) if site_frames else pd.DataFrame()
            sq_df = (
                all_sites.groupby(["ygrid", "xgrid"], as_index=False)
                .agg(SQTBA=("SQTBA", "mean"), SQTBA_norm=("SQTBA_norm", "mean"))
            )
            sq_df["SQTBA_norm"] = sq_df["SQTBA_norm"] * float(sq_df["SQTBA"].mean())
            sq_df = sq_df.rename(columns={"SQTBA_norm": pollutant})

        if smooth:
            sq_df = _smooth_trajgrid(sq_df, z=pollutant)
        if breaks is not _UNSET and len(sq_df) > 0:
            b_opts = resolve_break_opts(breaks, extra_args)
            sq_df[pollutant] = cut_plot_breaks(sq_df[pollutant], b_opts)

        drop_cols = [c for c in ("lat_rnd", "lon_rnd", "Q", "Q_c", "SQTBA") if c in sq_df.columns]
        sq_df = sq_df.drop(columns=drop_cols)
        front = ["xgrid", "ygrid"] + (["count"] if "count" in sq_df.columns else []) + [pollutant]
        sq_df = sq_df[[c for c in front if c in sq_df.columns]].copy()
        if _combine is not None:
            sq_df.insert(0, "combine", _combine)
        sq_df.insert(0, "sigma", float(sigma))
        sq_df.insert(0, "statistic", stat)
        out_data = sq_df

    else:  # difference
        q_thresh = float(np.nanquantile(df[pollutant].to_numpy(dtype=np.float64), percentile / 100.0))
        df["_above"] = (df[pollutant] > q_thresh).astype(np.int64)
        grouped = (
            df.groupby(group_vars, observed=True, sort=True, as_index=False)
            .agg(count=("date", "count"), _hi_cnt=("_above", "sum"))
        )
        max_base = float(grouped["count"].max()) if len(grouped) > 0 else 1.0
        max_hi = float(grouped["_hi_cnt"].max()) if len(grouped) > 0 else 0.0
        base_pct = 100.0 * grouped["count"].to_numpy(dtype=np.float64) / max(1.0, max_base)
        high_pct = (
            100.0 * grouped["_hi_cnt"].to_numpy(dtype=np.float64) / max_hi
            if max_hi > 0.0
            else np.zeros(len(grouped), dtype=np.float64)
        )
        grouped[pollutant] = high_pct - base_pct
        grouped = grouped.drop(columns=["_hi_cnt"])
        grouped = grouped[grouped["count"] >= min_bin].copy().reset_index(drop=True)

        if smooth:
            grouped = map_type(grouped, type_cols, lambda sub: _smooth_trajgrid(sub, z=pollutant))

        if breaks is _UNSET:
            b_opts = resolve_break_opts(
                breakOpts(
                    breaks=[-np.inf, -10, -5, -1, 1, 5, 10, np.inf],
                    labels=["<-10", "-10 to -5", "-5 to -1", "-1 to 1", "1 to 5", "5 to 10", ">10"],
                    include_lowest=True,
                ),
                extra_args=extra_args,
            )
        else:
            b_opts = resolve_break_opts(breaks, extra_args)

        if len(grouped) > 0:
            grouped[pollutant] = cut_plot_breaks(grouped[pollutant], b_opts)
        out_data = grouped
        out_data.insert(0, "percentile", percentile)
        out_data.insert(0, "statistic", stat)

    # Recalculate cell spacing after smoothing
    cell_lon_inc = float(lon_inc)
    cell_lat_inc = float(lat_inc)
    if smooth and len(out_data) > 1:
        xs_u = np.sort(out_data["xgrid"].unique())
        ys_u = np.sort(out_data["ygrid"].unique())
        if len(xs_u) > 1:
            cell_lon_inc = float(np.min(np.diff(xs_u)))
        if len(ys_u) > 1:
            cell_lat_inc = float(np.min(np.diff(ys_u)))

    # Compute bounding box in projected CRS
    if stat == "hexbin":
        ox, oy = _transform_coords(original_data["xgrid"], original_data["ygrid"], crs=crs)
        xlim = tuple(extra_args["xlim"]) if "xlim" in extra_args else (float(np.min(ox)), float(np.max(ox)))
        ylim = tuple(extra_args["ylim"]) if "ylim" in extra_args else (float(np.min(oy)), float(np.max(oy)))
    else:
        if len(out_data) > 0:
            cx = out_data["xgrid"].to_numpy(dtype=np.float64)
            cy = out_data["ygrid"].to_numpy(dtype=np.float64)
            hx = cell_lon_inc / 2.0
            hy = cell_lat_inc / 2.0
            corners_lon = np.concatenate([cx - hx, cx + hx, cx + hx, cx - hx])
            corners_lat = np.concatenate([cy - hy, cy - hy, cy + hy, cy + hy])
            px, py = _transform_coords(corners_lon, corners_lat, crs=crs)
            xlim = tuple(extra_args["xlim"]) if "xlim" in extra_args else (float(np.min(px)), float(np.max(px)))
            ylim = tuple(extra_args["ylim"]) if "ylim" in extra_args else (float(np.min(py)), float(np.max(py)))
        else:
            xlim = tuple(extra_args.get("xlim", (-10.0, 10.0)))
            ylim = tuple(extra_args.get("ylim", (40.0, 65.0)))

    panel_names, panel_dfs = _iter_panels(out_data if stat != "hexbin" else original_data, type_cols)
    fig, axes_map, cfg = create_facet_figure(
        panels=panel_names if type_cols else None,
        nrow=extra_args.get("nrow"),
        ncol=extra_args.get("ncol"),
        wd_layout=(type_cols == ["wd"]),
        wd_res=int(extra_args.get("wd_res", extra_args.get("wd.res", 8))),
        coord="sf",
        theme=theme,
        key_position=key_position,
        extra_args=extra_args,
        auto_text=auto_text,
    )
    axes_list = list(axes_map.values())

    border_col = extra_args.get("border")
    edge_col = "none" if border_col is None or pd.isna(border_col) else _r_color_to_mpl(border_col)
    is_discrete = isinstance(out_data[pollutant].dtype, pd.CategoricalDtype)

    _, orig_panel_dfs = _iter_panels(origins_df, type_cols)

    if stat != "hexbin":
        if is_discrete:
            levels = [str(lv) for lv in out_data[pollutant].cat.categories]
            palette = resolve_colour_opts(cols, n=max(1, len(levels)))
            col_map = {lv: palette[i] for i, lv in enumerate(levels)}
            cmap = None
            norm = None
        else:
            levels = []
            col_map = {}
            cmap = LinearSegmentedColormap.from_list("openair_trajlevel", resolve_colour_opts(cols, n=100))
            norm = _get_continuous_norm(
                out_data[pollutant].to_numpy(dtype=np.float64),
                trans=False if trans is _UNSET else trans,
                limits=limits,
            )

        for pname, ax in axes_map.items():
            if map:
                _draw_worldmap(
                    ax,
                    crs=crs,
                    map_fill=map_fill,
                    map_cols=map_style["fill"],
                    map_border=map_style["border"],
                    map_alpha=map_style["alpha"],
                    map_lwd=map_style["lwd"],
                    map_lty=map_style["lty"],
                    zorder=1,
                )

            sub = panel_dfs[pname]
            if len(sub) > 0:
                hx = cell_lon_inc / 2.0
                hy = cell_lat_inc / 2.0
                x_c = sub["xgrid"].to_numpy(dtype=np.float64)
                y_c = sub["ygrid"].to_numpy(dtype=np.float64)
                c_lon = np.column_stack([x_c - hx, x_c + hx, x_c + hx, x_c - hx])
                c_lat = np.column_stack([y_c - hy, y_c - hy, y_c + hy, y_c + hy])
                px, py = _transform_coords(c_lon.ravel(), c_lat.ravel(), crs=crs)
                verts = np.stack([px.reshape(-1, 4), py.reshape(-1, 4)], axis=-1)

                if is_discrete:
                    valid_mask = sub[pollutant].notna().to_numpy()
                    verts_v = verts[valid_mask]
                    face_cols = [col_map[str(v)] for v in sub[pollutant][valid_mask]]
                    pc = PolyCollection(verts_v, facecolors=face_cols, edgecolors=edge_col, linewidths=0.4, zorder=2)
                    ax.add_collection(pc)
                else:
                    vals = sub[pollutant].to_numpy(dtype=np.float64)
                    valid_mask = ~np.isnan(vals)
                    pc = PolyCollection(
                        verts[valid_mask],
                        cmap=cmap,
                        norm=norm,
                        edgecolors=edge_col,
                        linewidths=0.4,
                        zorder=2,
                    )
                    pc.set_array(vals[valid_mask])
                    ax.add_collection(pc)

            if map:
                _draw_worldmap(
                    ax,
                    crs=crs,
                    map_fill=False,
                    map_cols=map_style["fill"],
                    map_border=map_style["border"],
                    map_alpha=0.0,
                    map_lwd=map_style["lwd"],
                    map_lty=map_style["lty"],
                    zorder=3,
                )

            if origin:
                sub_orig = orig_panel_dfs[pname]
                if len(sub_orig) > 0:
                    ox_p, oy_p = _transform_coords(sub_orig[lon], sub_orig[lat], crs=crs)
                    ax.scatter(ox_p, oy_p, color="black", s=28, zorder=5)

        _configure_map_axes(
            axes_list,
            xlim=xlim,
            ylim=ylim,
            grid_col=map_style["grid"],
            grid_nx=grid_nx,
            grid_ny=grid_ny,
            expand=False,
        )
        _apply_figure_titles(fig, axes_list, cfg, extra_args, auto_text=auto_text)

        if is_discrete:
            if key_position != "none":
                handles = [Patch(facecolor=col_map[lv], edgecolor=edge_col) for lv in levels]
                add_openair_legend(
                    fig,
                    handles=handles,
                    labels=levels,
                    key_position=key_position,
                    title=key_title,
                    reverse=True,
                    ncol=key_columns,
                    theme=theme,
                    auto_text=auto_text,
                )
        else:
            sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            add_openair_colorbar(
                fig,
                sm,
                axes=axes_list,
                key_position=key_position,
                title=key_title,
                theme=theme,
                auto_text=auto_text,
            )
    else:
        # Hexbin path
        cmap = LinearSegmentedColormap.from_list("openair_hex", resolve_colour_opts(cols, n=100))
        b_opts = resolve_break_opts(None if breaks is _UNSET else breaks, extra_args)
        use_log = (breaks is _UNSET and (trans is _UNSET or trans is True)) or (
            isinstance(trans, str) and "log" in trans.lower()
        )
        binwidth = min(float(lat_inc) * 1.5, float(lon_inc) * 1.5)
        nx_hex = max(4, int(round((xlim[1] - xlim[0]) / max(1e-6, binwidth))))
        ny_hex = max(4, int(round((ylim[1] - ylim[0]) / max(1e-6, binwidth * math.sqrt(3.0) / 2.0))))
        hb_mappable = None

        for pname, ax in axes_map.items():
            if map:
                _draw_worldmap(
                    ax,
                    crs=crs,
                    map_fill=map_fill,
                    map_cols=map_style["fill"],
                    map_border=map_style["border"],
                    map_alpha=map_style["alpha"],
                    map_lwd=map_style["lwd"],
                    map_lty=map_style["lty"],
                    zorder=1,
                )
            sub = panel_dfs[pname]
            if len(sub) > 0:
                hx, hy = _transform_coords(sub["xgrid"], sub["ygrid"], crs=crs)
                hb_kw: dict[str, Any] = {
                    "gridsize": (nx_hex, ny_hex),
                    "mincnt": max(1, int(min_bin)),
                    "cmap": cmap,
                    "zorder": 2,
                }
                if use_log:
                    hb_kw["bins"] = "log"
                hb_mappable = ax.hexbin(hx, hy, **hb_kw)
            if map:
                _draw_worldmap(
                    ax,
                    crs=crs,
                    map_fill=False,
                    map_cols=map_style["fill"],
                    map_border=map_style["border"],
                    map_alpha=0.0,
                    map_lwd=map_style["lwd"],
                    map_lty=map_style["lty"],
                    zorder=3,
                )
            if origin:
                sub_orig = orig_panel_dfs[pname]
                if len(sub_orig) > 0:
                    ox_p, oy_p = _transform_coords(sub_orig[lon], sub_orig[lat], crs=crs)
                    ax.scatter(ox_p, oy_p, color="black", s=28, zorder=5)

        _configure_map_axes(
            axes_list,
            xlim=xlim,
            ylim=ylim,
            grid_col=map_style["grid"],
            grid_nx=grid_nx,
            grid_ny=grid_ny,
            expand=True,
        )
        _apply_figure_titles(fig, axes_list, cfg, extra_args, auto_text=auto_text)
        if hb_mappable is not None:
            if b_opts["breaks"] is not None and not isinstance(b_opts["breaks"], (int, float)):
                bounds = np.asarray(b_opts["breaks"], dtype=np.float64)
                hb_mappable.set_norm(BoundaryNorm(bounds, cmap.N))
            add_openair_colorbar(
                fig,
                hb_mappable,
                axes=axes_list,
                key_position=key_position,
                title=key_title,
                theme=theme,
                auto_text=auto_text,
            )

    return OpenairResult(plot=fig, data=out_data.reset_index(drop=True), call="trajLevel(...)")


def trajCluster(
    traj: pd.DataFrame,
    method: str = "Euclid",
    n_cluster: int = 5,
    type: str | Sequence[str] | None = None,
    split_after: bool = False,
    by_type: bool = False,
    crs: int = 4326,
    cols: Any = None,
    theme: str | ThemeConfig | None = "default",
    plot: bool = True,
    **kwargs: Any,
) -> OpenairResult:
    """Cluster HYSPLIT back trajectories using Euclidean or Angle distance and PAM."""
    type_cols = normalise_type(type)
    if cols is None:
        cols = get_theme_cols("Set1", theme, "qual")

    m_lower = method.lower()
    if m_lower not in ("euclid", "angle"):
        raise ValueError(f"`method` must be 'Euclid' or 'Angle', got {method!r}.")

    df = traj[traj["lat"].notna() & traj["lon"].notna()].copy()
    df["traj_len"] = df.groupby("date", sort=False)["date"].transform("count")
    if df["traj_len"].nunique() > 1:
        modal_len = int(df["traj_len"].value_counts().sort_index().idxmax())
        df = df[df["traj_len"] == modal_len].copy()

    def _calc_traj(sub_df: pd.DataFrame) -> pd.DataFrame:
        sub = sub_df.sort_values(["date", "hour.inc"], kind="mergesort").reset_index(drop=True)
        sub["len"] = sub.groupby("date", sort=False)["date"].transform("count")
        n = int(sub["hour.inc"].abs().max()) + 1
        sub = sub[sub["len"] == n].copy().reset_index(drop=True)
        n_traj = len(sub) // n
        if n_traj == 0:
            sub["cluster"] = pd.Series(dtype="object")
            return sub

        # Column-major reshape: shape (n_steps, n_traj) matching R matrix(vec, nrow=n)
        x_mat = sub["lon"].to_numpy(dtype=np.float64).reshape((n_traj, n)).T
        y_mat = sub["lat"].to_numpy(dtype=np.float64).reshape((n_traj, n)).T

        if m_lower == "euclid":
            raw_dist = distEuclid(x_mat, y_mat)
        else:
            raw_dist = distAngle(x_mat, y_mat)

        raw_dist = np.nan_to_num(raw_dist, nan=0.0)
        dist_sym = raw_dist + raw_dist.T
        np.fill_diagonal(dist_sym, 0.0)

        _, labels = _pam_clustering(dist_sym, int(n_cluster))
        sub["cluster"] = [f"C{lbl}" for lbl in np.repeat(labels, n)]
        return sub

    if split_after:
        traj_clustered = _calc_traj(df)
        traj_clustered = cutData(traj_clustered, type=type_cols)
    else:
        traj_cut = cutData(df, type=type_cols)
        traj_clustered = map_type(traj_cut, type_cols, _calc_traj)

    # Mean trajectories by cluster and hour.inc (convert date to ns epoch for exact mean)
    group_mean_cols = ["cluster", "hour.inc"] + (list(type_cols) if type_cols else [])
    mean_work = traj_clustered[["lat", "lon", "date", "cluster", "hour.inc"] + (list(type_cols) if type_cols else [])].copy()
    dt_series = pd.to_datetime(mean_work["date"])
    tz_info = dt_series.dt.tz
    mean_work["_date_ns"] = pd.DatetimeIndex(dt_series).as_unit("ns").asi8.astype(np.float64)

    newdata = (
        mean_work.groupby(group_mean_cols, observed=True, sort=True, as_index=False)
        .agg(lat=("lat", "mean"), lon=("lon", "mean"), _date_ns=("_date_ns", "mean"))
    )
    mean_dt = pd.to_datetime(np.round(newdata["_date_ns"]).astype(np.int64), unit="ns", utc=True)
    newdata["date"] = mean_dt.dt.tz_convert(tz_info if tz_info is not None else "GMT")
    newdata = newdata.drop(columns=["_date_ns"])

    # Cluster percentage frequencies
    count_cols = (list(type_cols) if type_cols else []) + ["cluster"]
    clusters = (
        traj_clustered.groupby(count_cols, observed=True, sort=True, as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    if by_type and type_cols:
        totals = clusters.groupby(list(type_cols), observed=True)["n"].transform("sum")
        clusters["freq"] = np.round(100.0 * clusters["n"] / totals, 1)
    else:
        clusters["freq"] = np.round(100.0 * clusters["n"] / float(clusters["n"].sum()), 1)

    # Build plot via trajPlot
    plot_df = newdata.copy()
    plot_df["date2"] = plot_df["date"] + pd.to_timedelta(np.arange(1, len(plot_df) + 1), unit="s")
    plot_df["height"] = 1.0

    tp_res = trajPlot(
        plot_df,
        group="cluster",
        crs=crs,
        cols=cols,
        type=type_cols,
        theme=theme,
        plot=False,
        **kwargs,
    )
    fig = tp_res.plot

    # Annotate cluster frequency percentages at outer line ends
    end_group_cols = ["cluster"] + (list(type_cols) if type_cols else [])
    ordered_new = newdata.sort_values(end_group_cols + ["hour.inc"], kind="mergesort")
    line_ends = ordered_new.groupby(end_group_cols, observed=True, as_index=False).first()
    if len(line_ends[["lon", "lat"]].drop_duplicates()) <= 1 and len(ordered_new) > len(line_ends):
        line_ends = ordered_new.groupby(end_group_cols, observed=True, as_index=False).last()

    line_ends = line_ends.merge(clusters[count_cols + ["freq"]], on=count_cols, how="left")
    ex, ey = _transform_coords(line_ends["lon"], line_ends["lat"], crs=crs)
    line_ends["_ex"] = ex
    line_ends["_ey"] = ey

    axes_list = [ax for ax in fig.get_axes() if ax.get_label() != "<colorbar>"]
    if not type_cols and axes_list:
        ax0 = axes_list[0]
        for _, row in line_ends.iterrows():
            ax0.annotate(
                f"{row['freq']:.1f}%",
                xy=(row["_ex"], row["_ey"]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    elif type_cols:
        panel_names, _ = _iter_panels(newdata, type_cols)
        for ax, pname in zip(axes_list, panel_names):
            if len(type_cols) == 1:
                sub_ends = line_ends[line_ends[type_cols[0]].astype(str) == pname]
            else:
                v1, v2 = pname.split(", ", 1)
                sub_ends = line_ends[
                    (line_ends[type_cols[0]].astype(str) == v1)
                    & (line_ends[type_cols[1]].astype(str) == v2)
                ]
            for _, row in sub_ends.iterrows():
                ax.annotate(
                    f"{row['freq']:.1f}%",
                    xy=(row["_ex"], row["_ey"]),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

    results_df = newdata.merge(clusters[count_cols + ["n", "freq"]], on=count_cols, how="left")
    return OpenairResult(
        plot=fig,
        data={
            "traj": traj_clustered.reset_index(drop=True),
            "results": results_df.reset_index(drop=True),
            "subsets": ["traj", "results"],
        },
        call="trajCluster(...)",
    )


__all__ = ["trajPlot", "trajLevel", "trajCluster"]
