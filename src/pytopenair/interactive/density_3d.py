"""High-density 2D rasterized scatter plots and interactive 3D trajectory plots."""

from __future__ import annotations

import importlib.util
from typing import Any, Sequence

import matplotlib as mpl
from matplotlib.colors import ListedColormap, LogNorm, Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter
from scipy.stats import binned_statistic_2d

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import quickText, resolve_colour_opts

_VALID_STATS = ("count", "density", "mean", "median", "sum", "min", "max", "std")
_VALID_BACKENDS = ("plotly", "matplotlib")


def _hex_to_plotly_color(hex_col: str) -> str:
    """Convert ``#RRGGBBAA`` or ``#RRGGBB`` hex codes into Plotly-compatible CSS strings."""
    s = hex_col.strip()
    if s.startswith("#") and len(s) == 9:
        r = int(s[1:3], 16)
        g = int(s[3:5], 16)
        b = int(s[5:7], 16)
        a = int(s[7:9], 16) / 255.0
        if a >= 0.999:
            return f"#{s[1:7]}"
        return f"rgba({r},{g},{b},{a:.3f})"
    return s


def _plotly_colorscale(cols: str | Sequence[str] | dict[str, Any], n: int = 64) -> list[list[Any]]:
    """Build a Plotly continuous colorscale from ``openColours`` / ``colourOpts``."""
    hex_cols = resolve_colour_opts(cols, n=n)
    if len(hex_cols) == 1:
        c = _hex_to_plotly_color(hex_cols[0])
        return [[0.0, c], [1.0, c]]
    denom = float(len(hex_cols) - 1)
    return [[i / denom, _hex_to_plotly_color(c)] for i, c in enumerate(hex_cols)]


def _parse_bins(bins: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(bins, (int, np.integer)):
        nx = ny = int(bins)
    elif isinstance(bins, (tuple, list, np.ndarray)) and len(bins) == 2:
        nx, ny = int(bins[0]), int(bins[1])
    else:
        raise ValueError("`bins` must be a positive integer or a 2-element (nx, ny) sequence.")
    if nx <= 0 or ny <= 0:
        raise ValueError(f"`bins` values must be positive, got {(nx, ny)}.")
    return nx, ny


def _safe_bounds(arr: np.ndarray) -> tuple[float, float]:
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmin == vmax:
        pad = 0.5 if vmin == 0.0 else abs(vmin) * 0.05 + 0.5
        return vmin - pad, vmax + pad
    return vmin, vmax


def _bin_with_datashader(
    xv: np.ndarray,
    yv: np.ndarray,
    zv: np.ndarray | None,
    statistic: str,
    nx: int,
    ny: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Optional Datashader fast path when datashader is installed."""
    if importlib.util.find_spec("datashader") is None:
        return None
    if statistic not in ("count", "mean", "sum", "min", "max", "std"):
        return None
    if statistic != "count" and zv is None:
        return None

    import datashader as ds

    cvs = ds.Canvas(plot_width=nx, plot_height=ny, x_range=(xmin, xmax), y_range=(ymin, ymax))
    if zv is None:
        df_tmp = pd.DataFrame({"_x": xv, "_y": yv})
        agg = cvs.points(df_tmp, "_x", "_y", agg=ds.count())
    else:
        df_tmp = pd.DataFrame({"_x": xv, "_y": yv, "_z": zv})
        agg_map = {
            "count": ds.count("_z"),
            "mean": ds.mean("_z"),
            "sum": ds.sum("_z"),
            "min": ds.min("_z"),
            "max": ds.max("_z"),
            "std": ds.std("_z"),
        }
        agg = cvs.points(df_tmp, "_x", "_y", agg=agg_map[statistic])

    grid = agg.to_numpy().astype(np.float64).T
    xedges = np.linspace(xmin, xmax, nx + 1)
    yedges = np.linspace(ymin, ymax, ny + 1)
    return grid, xedges, yedges


def _bin_2d_data(
    xv: np.ndarray,
    yv: np.ndarray,
    zv: np.ndarray | None,
    statistic: str,
    nx: int,
    ny: int,
    smooth_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin 2D coordinates into an (nx, ny) grid with optional Gaussian smoothing."""
    xmin, xmax = _safe_bounds(xv)
    ymin, ymax = _safe_bounds(yv)

    ds_res = None
    if smooth_sigma == 0.0:
        ds_res = _bin_with_datashader(xv, yv, zv, statistic, nx, ny, xmin, xmax, ymin, ymax)

    if ds_res is not None:
        grid, xedges, yedges = ds_res
    elif zv is None:
        if statistic not in ("count", "density"):
            raise ValueError(f"`z` must be provided when `statistic={statistic!r}`.")
        grid, xedges, yedges = np.histogram2d(
            xv,
            yv,
            bins=(nx, ny),
            range=[[xmin, xmax], [ymin, ymax]],
            density=(statistic == "density"),
        )
        grid = grid.astype(np.float64, copy=False)
    elif statistic == "count":
        grid, xedges, yedges = np.histogram2d(
            xv,
            yv,
            bins=(nx, ny),
            range=[[xmin, xmax], [ymin, ymax]],
        )
        grid = grid.astype(np.float64, copy=False)
    else:
        grid, xedges, yedges, _ = binned_statistic_2d(
            xv,
            yv,
            zv,
            statistic=statistic,
            bins=(nx, ny),
            range=[[xmin, xmax], [ymin, ymax]],
        )
        grid = grid.astype(np.float64, copy=False)

    if smooth_sigma > 0.0:
        sigma = float(smooth_sigma)
        if statistic in ("count", "density"):
            grid = gaussian_filter(grid, sigma=sigma, mode="constant", cval=0.0)
        else:
            valid = np.isfinite(grid)
            weights = gaussian_filter(valid.astype(np.float64), sigma=sigma, mode="constant", cval=0.0)
            filled = gaussian_filter(np.where(valid, grid, 0.0), sigma=sigma, mode="constant", cval=0.0)
            safe_w = np.where(weights > 1e-6, weights, 1.0)
            grid = np.where(weights > 1e-6, filled / safe_w, np.nan)

    if statistic in ("count", "density"):
        grid = np.where(grid > 1e-12 if smooth_sigma > 0.0 else grid > 0.0, grid, np.nan)

    return grid, xedges, yedges


def _build_mpl_raster(
    grid: np.ndarray,
    xedges: np.ndarray,
    yedges: np.ndarray,
    x: str,
    y: str,
    z: str | None,
    statistic: str,
    log_color: bool,
    cols: str | Sequence[str] | dict[str, Any],
    width: int,
    height: int,
    title: str | None,
) -> mpl.figure.Figure:
    """Render a rasterized Matplotlib ``pcolormesh`` figure from the binned grid."""
    pal = resolve_colour_opts(cols, n=256)
    cmap = ListedColormap(pal).with_extremes(bad=(0.0, 0.0, 0.0, 0.0))

    finite = grid[np.isfinite(grid)]
    if finite.size == 0:
        norm: Normalize = Normalize(vmin=0.0, vmax=1.0, clip=True)
    elif log_color and np.any(finite > 0.0):
        pos = finite[finite > 0.0]
        vmin = float(np.min(pos))
        vmax = float(np.max(pos))
        if vmax <= vmin:
            vmax = vmin * 10.0 if vmin > 0 else 1.0
        norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
    else:
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        if vmax <= vmin:
            vmax = vmin + 1.0
        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)

    dpi = 100.0
    fig, ax = plt.subplots(figsize=(max(width / dpi, 3.0), max(height / dpi, 2.5)), dpi=dpi)
    mesh = ax.pcolormesh(xedges, yedges, grid.T, cmap=cmap, norm=norm, shading="flat", rasterized=True)

    cbar_label = f"{z} ({statistic})" if z is not None else statistic
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(quickText(cbar_label))

    ax.set_xlabel(quickText(x))
    ax.set_ylabel(quickText(y))
    ax.set_title(title if title is not None else f"{quickText(y)} vs {quickText(x)} ({statistic})")
    fig.tight_layout()
    return fig


def _build_plotly_heatmap(
    grid: np.ndarray,
    xedges: np.ndarray,
    yedges: np.ndarray,
    x: str,
    y: str,
    z: str | None,
    statistic: str,
    log_color: bool,
    cols: str | Sequence[str] | dict[str, Any],
    width: int,
    height: int,
    title: str | None,
) -> go.Figure:
    """Build an interactive Plotly ``go.Figure`` containing a ``go.Heatmap``."""
    x_centers = 0.5 * (xedges[:-1] + xedges[1:])
    y_centers = 0.5 * (yedges[:-1] + yedges[1:])
    colorscale = _plotly_colorscale(cols, n=64)
    cbar_title = f"{z} ({statistic})" if z is not None else statistic

    finite_pos = grid[np.isfinite(grid) & (grid > 0.0)]
    use_log = bool(log_color and finite_pos.size > 0)

    if use_log:
        z_display = np.where(np.isfinite(grid) & (grid > 0.0), np.log10(np.where(grid > 0.0, grid, 1.0)), np.nan).T
        min_exp = int(np.floor(np.log10(float(np.min(finite_pos)))))
        max_exp = int(np.ceil(np.log10(float(np.max(finite_pos)))))
        if max_exp <= min_exp:
            max_exp = min_exp + 1
        tickvals = list(range(min_exp, max_exp + 1))
        ticktext = [f"{10**e:g}" for e in tickvals]
        colorbar_cfg: dict[str, Any] = {
            "title": cbar_title,
            "tickvals": tickvals,
            "ticktext": ticktext,
        }
        hovertemplate = (
            f"{x}: %{{x:.3g}}<br>{y}: %{{y:.3g}}<br>{cbar_title}: %{{customdata:.4g}}<extra></extra>"
        )
        customdata = grid.T
    else:
        z_display = grid.T
        colorbar_cfg = {"title": cbar_title}
        hovertemplate = f"{x}: %{{x:.3g}}<br>{y}: %{{y:.3g}}<br>{cbar_title}: %{{z:.4g}}<extra></extra>"
        customdata = None

    heatmap = go.Heatmap(
        x=x_centers,
        y=y_centers,
        z=z_display,
        customdata=customdata,
        colorscale=colorscale,
        colorbar=colorbar_cfg,
        hoverongaps=False,
        hovertemplate=hovertemplate,
    )
    fig = go.Figure(data=[heatmap])
    fig.update_layout(
        title=title if title is not None else f"{y} vs {x} ({statistic})",
        xaxis_title=x,
        yaxis_title=y,
        width=int(width),
        height=int(height),
        template="plotly_white",
    )
    return fig


class _RasterOpenairResult(OpenairResult):
    """``OpenairResult`` specialization providing native Plotly Heatmap export."""

    def to_plotly(self, **kwargs: Any) -> go.Figure:
        if not kwargs and "plotly_figure" in self.extra:
            return self.extra["plotly_figure"]
        return _build_plotly_heatmap(
            grid=self.extra["grid"],
            xedges=self.extra["x_edges"],
            yedges=self.extra["y_edges"],
            x=self.extra["x_col"],
            y=self.extra["y_col"],
            z=self.extra["z_col"],
            statistic=self.extra["statistic"],
            log_color=bool(kwargs.get("log_color", self.extra["log_color"])),
            cols=kwargs.get("cols", self.extra["cols"]),
            width=int(kwargs.get("width", self.extra["width"])),
            height=int(kwargs.get("height", self.extra["height"])),
            title=kwargs.get("title", self.extra["title"]),
        )


def rasterScatter(
    mydata: pd.DataFrame,
    x: str = "nox",
    y: str = "no2",
    *,
    z: str | None = None,
    statistic: str = "count",
    bins: int | Sequence[int] = 250,
    smooth_sigma: float = 0.0,
    log_color: bool = True,
    cols: str | Sequence[str] | dict[str, Any] = "turbo",
    backend: str = "plotly",
    width: int = 800,
    height: int = 600,
    title: str | None = None,
) -> OpenairResult:
    """High-density vectorized 2D rasterized scatter plot for 100k–1M+ points.

    Uses Datashader when optionally installed (and ``smooth_sigma == 0``), falling
    back to vectorized NumPy/SciPy 2D binning with optional Gaussian smoothing.
    """
    if not isinstance(mydata, pd.DataFrame):
        raise TypeError("`mydata` must be a pandas DataFrame.")
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"`backend` must be one of {_VALID_BACKENDS}, got {backend!r}.")
    if statistic not in _VALID_STATS:
        raise ValueError(f"`statistic` must be one of {_VALID_STATS}, got {statistic!r}.")
    if smooth_sigma < 0:
        raise ValueError("`smooth_sigma` must be non-negative.")

    required = [x, y] + ([z] if z is not None else [])
    missing = [col for col in required if col not in mydata.columns]
    if missing:
        raise KeyError(f"Missing column(s) in `mydata`: {missing}.")

    nx, ny = _parse_bins(bins)

    xv = pd.to_numeric(mydata[x], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    yv = pd.to_numeric(mydata[y], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    if z is not None:
        zv_raw = pd.to_numeric(mydata[z], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        mask = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(zv_raw)
        xv, yv, zv = xv[mask], yv[mask], zv_raw[mask]
    else:
        mask = np.isfinite(xv) & np.isfinite(yv)
        xv, yv, zv = xv[mask], yv[mask], None

    if xv.size == 0:
        raise ValueError("No finite observations remain after filtering missing values.")

    grid, xedges, yedges = _bin_2d_data(
        xv=xv,
        yv=yv,
        zv=zv,
        statistic=statistic,
        nx=nx,
        ny=ny,
        smooth_sigma=float(smooth_sigma),
    )

    x_centers = 0.5 * (xedges[:-1] + xedges[1:])
    y_centers = 0.5 * (yedges[:-1] + yedges[1:])
    gx, gy = np.meshgrid(x_centers, y_centers, indexing="ij")
    grid_df = pd.DataFrame({"x": gx.ravel(), "y": gy.ravel(), "z": grid.ravel()})

    mpl_fig = _build_mpl_raster(
        grid=grid,
        xedges=xedges,
        yedges=yedges,
        x=x,
        y=y,
        z=z,
        statistic=statistic,
        log_color=log_color,
        cols=cols,
        width=width,
        height=height,
        title=title,
    )

    extra: dict[str, Any] = {
        "grid": grid,
        "x_edges": xedges,
        "y_edges": yedges,
        "x_centers": x_centers,
        "y_centers": y_centers,
        "x_col": x,
        "y_col": y,
        "z_col": z,
        "statistic": statistic,
        "log_color": log_color,
        "cols": cols,
        "width": int(width),
        "height": int(height),
        "title": title,
        "backend": backend,
        "n_points": int(xv.size),
    }

    if backend == "plotly":
        extra["plotly_figure"] = _build_plotly_heatmap(
            grid=grid,
            xedges=xedges,
            yedges=yedges,
            x=x,
            y=y,
            z=z,
            statistic=statistic,
            log_color=log_color,
            cols=cols,
            width=width,
            height=height,
            title=title,
        )

    return _RasterOpenairResult(
        plot=mpl_fig,
        data=grid_df,
        call="rasterScatter",
        extra=extra,
    )


def trajPlot3D(
    mydata: pd.DataFrame,
    *,
    z: str = "pressure",
    pollutant: str | None = None,
    reverse_z: bool | None = None,
    cols: str | Sequence[str] | dict[str, Any] = "default",
    title: str | None = None,
) -> go.Figure:
    """Create an interactive 3D trajectory path/curtain plot using ``plotly.graph_objects.Scatter3d``.

    Automatically reverses the Z axis when ``z == "pressure"`` unless ``reverse_z`` is explicitly set.
    """
    if not isinstance(mydata, pd.DataFrame):
        raise TypeError("`mydata` must be a pandas DataFrame.")

    required = ["lon", "lat", z] + ([pollutant] if pollutant is not None else [])
    missing = [c for c in required if c not in mydata.columns]
    if missing:
        raise KeyError(f"Missing required column(s) in `mydata`: {missing}.")

    df = mydata.copy()
    for num_col in required:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
    df = df.dropna(subset=["lon", "lat", z]).reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid trajectory coordinates remain after dropping missing values.")

    if reverse_z is None:
        reverse_z = z.strip().lower() == "pressure"

    sort_cols = [c for c in ("date", "hour.inc", "date2") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    group_col = "date" if "date" in df.columns else None
    groups = list(df.groupby(group_col, sort=False)) if group_col else [("trajectory", df)]

    z_base = float(df[z].max() if reverse_z else df[z].min())
    fig = go.Figure()

    if pollutant is not None:
        xs: list[float | None] = []
        ys: list[float | None] = []
        zs: list[float | None] = []
        mx: list[float] = []
        my: list[float] = []
        mz: list[float] = []
        mc: list[float] = []
        hover_texts: list[str] = []
        curtain_x: list[float | None] = []
        curtain_y: list[float | None] = []
        curtain_z: list[float | None] = []

        for traj_key, grp in groups:
            g_lon = grp["lon"].to_numpy(dtype=float)
            g_lat = grp["lat"].to_numpy(dtype=float)
            g_z = grp[z].to_numpy(dtype=float)
            g_p = grp[pollutant].to_numpy(dtype=float)
            hrs = grp["hour.inc"].to_numpy() if "hour.inc" in grp.columns else np.arange(len(grp))

            for lo, la, zv, pv, hr in zip(g_lon, g_lat, g_z, g_p, hrs):
                xs.append(float(lo))
                ys.append(float(la))
                zs.append(float(zv))
                if np.isfinite(pv):
                    mx.append(float(lo))
                    my.append(float(la))
                    mz.append(float(zv))
                    mc.append(float(pv))
                    hover_texts.append(
                        f"traj: {traj_key}<br>hour.inc: {hr}<br>lon: {lo:.3f}<br>lat: {la:.3f}<br>{z}: {zv:.3g}<br>{pollutant}: {pv:.3g}"
                    )
            xs.append(None)
            ys.append(None)
            zs.append(None)

            curtain_x.extend([float(v) for v in g_lon] + [None])
            curtain_y.extend([float(v) for v in g_lat] + [None])
            curtain_z.extend([z_base] * len(g_lon) + [None])

        fig.add_trace(
            go.Scatter3d(
                x=curtain_x,
                y=curtain_y,
                z=curtain_z,
                mode="lines",
                line=dict(color="rgba(140,140,140,0.35)", width=2),
                hoverinfo="skip",
                name="ground track",
                showlegend=False,
            )
        )

        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line=dict(color="rgba(80,80,80,0.45)", width=3),
                hoverinfo="skip",
                name="trajectory path",
                showlegend=False,
            )
        )

        colorscale = _plotly_colorscale(cols, n=64)
        fig.add_trace(
            go.Scatter3d(
                x=mx,
                y=my,
                z=mz,
                mode="markers",
                marker=dict(
                    size=4,
                    color=mc,
                    colorscale=colorscale,
                    colorbar=dict(title=pollutant),
                    showscale=True,
                ),
                text=hover_texts,
                hoverinfo="text",
                name=pollutant,
            )
        )
    else:
        palette = [_hex_to_plotly_color(c) for c in resolve_colour_opts(cols, n=max(len(groups), 2))]
        curtain_x = []
        curtain_y = []
        curtain_z = []
        for idx, (traj_key, grp) in enumerate(groups):
            col = palette[idx % len(palette)]
            g_lon = grp["lon"].to_numpy(dtype=float)
            g_lat = grp["lat"].to_numpy(dtype=float)
            g_z = grp[z].to_numpy(dtype=float)
            curtain_x.extend([float(v) for v in g_lon] + [None])
            curtain_y.extend([float(v) for v in g_lat] + [None])
            curtain_z.extend([z_base] * len(g_lon) + [None])

            label = str(traj_key)[:19]
            fig.add_trace(
                go.Scatter3d(
                    x=g_lon,
                    y=g_lat,
                    z=g_z,
                    mode="lines+markers",
                    line=dict(color=col, width=3),
                    marker=dict(size=3, color=col),
                    name=label,
                    showlegend=len(groups) <= 25,
                )
            )

        if curtain_x:
            fig.add_trace(
                go.Scatter3d(
                    x=curtain_x,
                    y=curtain_y,
                    z=curtain_z,
                    mode="lines",
                    line=dict(color="rgba(140,140,140,0.3)", width=1.5),
                    hoverinfo="skip",
                    showlegend=False,
                    name="ground track",
                )
            )

    # Mark receptor/origin points (hour.inc == 0 if available, else trajectory endpoints)
    if "hour.inc" in df.columns:
        origins = df[df["hour.inc"] == 0]
        if origins.empty:
            origins = df.groupby(group_col, sort=False).tail(1) if group_col else df.tail(1)
    else:
        origins = df.groupby(group_col, sort=False).tail(1) if group_col else df.tail(1)

    if not origins.empty:
        fig.add_trace(
            go.Scatter3d(
                x=origins["lon"].to_numpy(dtype=float),
                y=origins["lat"].to_numpy(dtype=float),
                z=origins[z].to_numpy(dtype=float),
                mode="markers",
                marker=dict(size=6, color="#111111", symbol="diamond"),
                name="origin",
            )
        )

    z_label = "Pressure (hPa)" if z.strip().lower() == "pressure" else z
    zaxis_cfg: dict[str, Any] = {"title": z_label}
    if reverse_z:
        zaxis_cfg["autorange"] = "reversed"

    resolved_title = title if title is not None else (
        f"3D Trajectory Curtain ({pollutant})" if pollutant else "3D Trajectory Curtain"
    )
    fig.update_layout(
        title=resolved_title,
        scene=dict(
            xaxis=dict(title="Longitude"),
            yaxis=dict(title="Latitude"),
            zaxis=zaxis_cfg,
        ),
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=48),
    )
    return fig


__all__ = ["rasterScatter", "trajPlot3D"]
