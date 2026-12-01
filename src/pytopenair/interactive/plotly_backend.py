"""Plotly 2D & 3D interactive visualization backend for ``pytopenair``."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.interpolate import griddata

from pytopenair.core.colors import openColours
from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import quickText
from pytopenair.plots.trend import _date_to_days


# =============================================================================
# Shared Formatting, Color, Facet & Geometry Helpers
# =============================================================================

_TEX_SUB_RE = re.compile(r"\$_\{([^}]+)\}\$|\$_([A-Za-z0-9]+)\$")
_TEX_SUP_RE = re.compile(r"\$\^\{([^}]+)\}\$|\$\^([A-Za-z0-9\\circ]+)\$")


def _plotly_text(text: Any) -> str:
    """Convert ``quickText`` / matplotlib math strings into Plotly HTML labels."""
    if text is None:
        return ""
    s = str(quickText(str(text), auto_text=True))
    s = s.replace(r"$\mu$", "μ").replace(r"$\Delta$", "Δ").replace(r"$\tau$", "τ")
    s = s.replace(r"$^\circ$", "°")
    s = _TEX_SUB_RE.sub(lambda m: f"<sub>{m.group(1) or m.group(2)}</sub>", s)
    s = _TEX_SUP_RE.sub(lambda m: f"<sup>{m.group(1) or m.group(2)}</sup>", s)
    return s.replace("$", "")


def _hex_to_rgba(color: str, alpha_override: float | None = None) -> str:
    """Convert ``#RRGGBB`` / ``#RRGGBBAA`` hex codes into Plotly ``rgba(...)`` strings."""
    c = str(color).strip()
    if c.startswith("#") and len(c) in (7, 9):
        r = int(c[1:3], 16)
        g = int(c[3:5], 16)
        b = int(c[5:7], 16)
        a = int(c[7:9], 16) / 255.0 if len(c) == 9 else 1.0
        if alpha_override is not None:
            a = float(alpha_override)
        return f"rgba({r},{g},{b},{a:.3f})"
    return c


def _open_palette(
    scheme: str | Sequence[str] = "default",
    n: int | None = None,
    alpha: float = 1.0,
) -> list[str]:
    """Return RGBA color strings sampled from :func:`openColours`."""
    cols = openColours(scheme=scheme, n=n, alpha=alpha)
    return [_hex_to_rgba(c) for c in cols]


def _open_colorscale(
    scheme: str | Sequence[str] = "default",
    n: int = 16,
) -> list[list[Any]]:
    """Build a normalized Plotly colorscale from :func:`openColours`."""
    pal = _open_palette(scheme=scheme, n=max(2, n))
    denom = float(len(pal) - 1)
    return [[i / denom, col] for i, col in enumerate(pal)]


def _ordered_levels(s: pd.Series) -> list[Any]:
    """Preserve categorical order or first-seen order of non-null values."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        present = set(s.dropna().tolist())
        return [c for c in s.cat.categories if c in present]
    return list(dict.fromkeys(s.dropna().tolist()))


def _infer_facet_cols(df: pd.DataFrame, known_cols: set[str]) -> list[str]:
    """Infer conditioning/facet columns present in ``df``."""
    return [c for c in df.columns if c not in known_cols][:2]


def _iter_facets(
    df: pd.DataFrame,
    facet_cols: list[str],
) -> list[tuple[str, pd.DataFrame]]:
    """Split ``df`` into ``[(panel_label, sub_df), ...]`` preserving panel ordering."""
    if not facet_cols:
        return [("", df)]
    if len(facet_cols) == 1:
        c0 = facet_cols[0]
        levels = _ordered_levels(df[c0])
        return [(str(lv), df[df[c0] == lv]) for lv in levels]
    c0, c1 = facet_cols[0], facet_cols[1]
    l0 = _ordered_levels(df[c0])
    l1 = _ordered_levels(df[c1])
    out: list[tuple[str, pd.DataFrame]] = []
    for v0 in l0:
        for v1 in l1:
            sub = df[(df[c0] == v0) & (df[c1] == v1)]
            if not sub.empty:
                out.append((f"{v0} | {v1}", sub))
    return out or [("", df)]


def _facet_dims(n_panels: int) -> tuple[int, int]:
    """Compute balanced subplot grid dimensions ``(nrows, ncols)``."""
    if n_panels <= 1:
        return 1, 1
    ncols = 2 if n_panels == 4 else min(3, n_panels)
    nrows = math.ceil(n_panels / ncols)
    return nrows, ncols


def _create_facet_figure(
    panel_labels: Sequence[str],
    spec_type: str = "xy",
    *,
    shared_xaxes: bool = False,
    shared_yaxes: bool = False,
    vertical_spacing: float | None = None,
    horizontal_spacing: float | None = None,
) -> tuple[go.Figure, int, int, list[tuple[int, int]]]:
    """Create a ``make_subplots`` figure for 1 or more panels of ``spec_type``."""
    n = max(1, len(panel_labels))
    nrows, ncols = _facet_dims(n)
    titles = [_plotly_text(lbl) for lbl in panel_labels] if any(panel_labels) else None
    specs = [[{"type": spec_type} for _ in range(ncols)] for _ in range(nrows)]
    kw: dict[str, Any] = {
        "rows": nrows,
        "cols": ncols,
        "specs": specs,
        "subplot_titles": titles,
        "shared_xaxes": shared_xaxes,
        "shared_yaxes": shared_yaxes,
    }
    if vertical_spacing is not None:
        kw["vertical_spacing"] = vertical_spacing
    if horizontal_spacing is not None:
        kw["horizontal_spacing"] = horizontal_spacing
    fig = make_subplots(**kw)
    coords = [(i // ncols + 1, i % ncols + 1) for i in range(n)]
    return fig, nrows, ncols, coords


def _style_polar_axes(fig: go.Figure, *, radial_suffix: str = "") -> None:
    """Apply standard meteorological compass orientation (0 deg North, clockwise)."""
    radial_kw: dict[str, Any] = {"showline": True, "linewidth": 1}
    if radial_suffix:
        radial_kw["ticksuffix"] = radial_suffix
    fig.update_polars(
        angularaxis=dict(
            direction="clockwise",
            rotation=90,
            tickmode="array",
            tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
            ticktext=["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
        ),
        radialaxis=radial_kw,
    )


def _add_polar_overlays(
    fig: go.Figure,
    max_r: float,
    row: int,
    col: int,
    *,
    inner_r: float | None = None,
) -> None:
    """Overlay concentric wind-speed rings and compass labels on a 2D (u, v) subplot."""
    if not np.isfinite(max_r) or max_r <= 0:
        max_r = 1.0
    theta = np.linspace(0.0, 2.0 * math.pi, 181)
    radii = np.linspace(max_r / 4.0, max_r, 4)
    if inner_r is not None and inner_r > 0:
        radii = np.unique(np.concatenate([[inner_r], radii[radii > inner_r]]))
    for r in radii:
        fig.add_trace(
            go.Scatter(
                x=r * np.cos(theta),
                y=r * np.sin(theta),
                mode="lines",
                line=dict(color="rgba(80,80,80,0.35)", width=1, dash="dot"),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )
    # Crosshairs and compass labels
    for x0, x1, y0, y1 in [(-max_r, max_r, 0.0, 0.0), (0.0, 0.0, -max_r, max_r)]:
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color="rgba(80,80,80,0.25)", width=1),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )
    pad = max_r * 1.08
    fig.add_trace(
        go.Scatter(
            x=[0.0, pad, 0.0, -pad],
            y=[pad, 0.0, -pad, 0.0],
            mode="text",
            text=["N", "E", "S", "W"],
            textfont=dict(size=11, color="#444444"),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )


def _lock_equal_aspect(fig: go.Figure, nrows: int, ncols: int, n_panels: int) -> None:
    """Lock 1:1 aspect ratio per Cartesian subplot."""
    for idx in range(n_panels):
        row = idx // ncols + 1
        col = idx % ncols + 1
        xref = "x" if idx == 0 else f"x{idx + 1}"
        fig.update_yaxes(scaleanchor=xref, scaleratio=1, row=row, col=col)


def _add_ci_ribbon(
    fig: go.Figure,
    x: Any,
    y_lo: Any,
    y_hi: Any,
    color_rgba: str,
    *,
    row: int = 1,
    col: int = 1,
    legendgroup: str | None = None,
) -> None:
    """Add a shaded confidence interval ribbon using ``fill='tonexty'``."""
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_lo,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            legendgroup=legendgroup,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_hi,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=color_rgba,
            showlegend=False,
            legendgroup=legendgroup,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )


def _pivot_uv_grid(
    sub: pd.DataFrame,
    z_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Pivot ``(u, v, z)`` into sorted 1D axes and a 2D ``(len(v), len(u))`` matrix."""
    piv = sub.pivot_table(index="v", columns="u", values=z_col, aggfunc="mean")
    piv = piv.sort_index(axis=0).sort_index(axis=1)
    u_vals = piv.columns.to_numpy(dtype=float)
    v_vals = piv.index.to_numpy(dtype=float)
    z_mat = piv.to_numpy(dtype=float)
    uu, vv = np.meshgrid(u_vals, v_vals)
    ws_mat = np.hypot(uu, vv)
    wd_mat = np.mod(np.degrees(np.arctan2(uu, vv)), 360.0)
    return u_vals, v_vals, z_mat, ws_mat, wd_mat


# =============================================================================
# 1. Wind & Pollution Roses
# =============================================================================


def _render_wind_rose(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    if "bias" in df.columns and "wd" in df.columns:
        known = {"wd", "wd.x", "wd.y", "ws.x", "ws.y", "bias", "freqs", "calm", "panel.fun", "mean.wd", "norm", "freq"}
        facet_cols = _infer_facet_cols(df, known)
        panels = _iter_facets(df, facet_cols)
        fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="polar")
        pal = _open_palette("vik", n=2)
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            bias_vals = sub["bias"].to_numpy(dtype=float)
            colors = [pal[1] if v >= 0 else pal[0] for v in bias_vals]
            fig.add_trace(
                go.Barpolar(
                    r=np.abs(bias_vals),
                    theta=sub["wd"],
                    marker_color=colors,
                    customdata=bias_vals,
                    hovertemplate="wd: %{theta}°<br>bias: %{customdata:.2f}<extra></extra>",
                    name="ws bias",
                    showlegend=(idx == 0),
                ),
                row=r,
                col=c,
            )
        _style_polar_axes(fig)
        return fig

    int_cols = sorted(
        [c for c in df.columns if re.fullmatch(r"Interval\d+", str(c))],
        key=lambda c: int(str(c).replace("Interval", "")),
    )
    known = {"wd", "freqs", "calm", "panel.fun", "mean.wd", "norm", "freq", *int_cols}
    facet_cols = _infer_facet_cols(df, known)
    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="polar")

    raw_labels = df.attrs.get("intervals") if hasattr(df, "attrs") else None
    labels = (
        [str(lbl) for lbl in raw_labels]
        if raw_labels and len(raw_labels) == len(int_cols)
        else int_cols
    )
    colors = _open_palette("default", n=max(1, len(int_cols)))

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        sub_sorted = sub.sort_values("wd")
        prev = np.zeros(len(sub_sorted), dtype=float)
        for bi, col_name in enumerate(int_cols):
            cum = np.nan_to_num(sub_sorted[col_name].to_numpy(dtype=float), nan=0.0)
            inc = np.maximum(0.0, cum - prev)
            prev = np.maximum(prev, cum)
            fig.add_trace(
                go.Barpolar(
                    r=inc,
                    theta=sub_sorted["wd"],
                    name=_plotly_text(labels[bi]),
                    legendgroup=labels[bi],
                    showlegend=(idx == 0),
                    marker_color=colors[bi],
                    marker_line_color="rgba(255,255,255,0.6)",
                    marker_line_width=0.6,
                    customdata=np.column_stack([inc, cum]),
                    hovertemplate=(
                        f"{_plotly_text(labels[bi])}<br>"
                        "wd: %{theta}°<br>"
                        "bin: %{customdata[0]:.2f}%<br>"
                        "cum: %{customdata[1]:.2f}%<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )

    fig.update_layout(barmode="stack")
    _style_polar_axes(fig, radial_suffix="%")
    return fig


# =============================================================================
# 2. Polar Surfaces (polarPlot, polarDiff, polarCluster, polarFreq, polarAnnulus, percentileRose)
# =============================================================================


def _render_polar_surface(result: OpenairResult, *, view_3d: bool = False) -> go.Figure:
    df = result.data.copy()
    is_diff = result.plot_kind == "polarDiff"
    if is_diff:
        base_known = {"u", "v", "after", "before", "ws", "wd", "x"}
        num_cands = [
            c for c in df.columns
            if c not in base_known and pd.api.types.is_numeric_dtype(df[c])
        ]
        z_col = num_cands[-1] if num_cands else "z"
        known = base_known | {z_col}
        scheme = "vik"
        z_label = f"Δ {_plotly_text(z_col)}"
    else:
        z_col = "z"
        known = {"u", "v", "z", "x", "wd"}
        scheme = "default"
        z_label = "concentration"

    facet_cols = _infer_facet_cols(df, known)
    panels = _iter_facets(df, facet_cols)
    spec = "scene" if view_3d else "xy"
    fig, nrows, ncols, coords = _create_facet_figure([p[0] for p in panels], spec_type=spec)
    cscale = _open_colorscale(scheme, n=16)

    vals_all = pd.to_numeric(df[z_col], errors="coerce").to_numpy(dtype=float)
    fin = vals_all[np.isfinite(vals_all)]
    zmin = float(np.min(fin)) if len(fin) else 0.0
    zmax = float(np.max(fin)) if len(fin) else 1.0
    if is_diff:
        mabs = max(abs(zmin), abs(zmax), 1e-9)
        zmin, zmax = -mabs, mabs

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        u_vals, v_vals, z_mat, ws_mat, wd_mat = _pivot_uv_grid(sub, z_col)
        show_cb = idx == 0

        if view_3d:
            fig.add_trace(
                go.Surface(
                    x=u_vals,
                    y=v_vals,
                    z=z_mat,
                    surfacecolor=z_mat,
                    colorscale=cscale,
                    cmin=zmin,
                    cmax=zmax,
                    showscale=show_cb,
                    colorbar=dict(title=z_label) if show_cb else None,
                    hovertemplate=(
                        "u: %{x:.2f} m/s<br>v: %{y:.2f} m/s<br>"
                        f"{z_label}: %{{z:.2f}}<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )
        else:
            custom = np.dstack([ws_mat, wd_mat])
            fig.add_trace(
                go.Heatmap(
                    x=u_vals,
                    y=v_vals,
                    z=z_mat,
                    colorscale=cscale,
                    zmin=zmin,
                    zmax=zmax,
                    zsmooth="best",
                    showscale=show_cb,
                    colorbar=dict(title=z_label) if show_cb else None,
                    customdata=custom,
                    hovertemplate=(
                        "ws: %{customdata[0]:.1f} m/s<br>"
                        "wd: %{customdata[1]:.0f}°<br>"
                        f"{z_label}: %{{z:.2f}}<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )
            max_r = float(max(np.max(np.abs(u_vals)), np.max(np.abs(v_vals)))) if len(u_vals) else 1.0
            _add_polar_overlays(fig, max_r, r, c)

    if view_3d:
        fig.update_scenes(
            xaxis_title="u (m/s)",
            yaxis_title="v (m/s)",
            zaxis_title=z_label,
            aspectmode="cube",
        )
    else:
        _lock_equal_aspect(fig, nrows, ncols, len(panels))
        fig.update_xaxes(title_text="u (m/s)", showgrid=False, zeroline=False)
        fig.update_yaxes(title_text="v (m/s)", showgrid=False, zeroline=False)
    return fig


def _render_polar_cluster(result: OpenairResult, *, view_3d: bool = False) -> go.Figure:
    df = result.data.copy()
    is_grid = "u" in df.columns and "v" in df.columns
    if not is_grid:
        r_col = "ws" if "ws" in df.columns else ("x" if "x" in df.columns else None)
        if r_col is None or "wd" not in df.columns:
            raise ValueError("polarCluster data lacks (u, v) or (ws, wd) coordinates.")
        df = df[df["cluster"].notna()].copy()
        rad = np.deg2rad(df["wd"].to_numpy(dtype=float))
        r_vals = df[r_col].to_numpy(dtype=float)
        df["u"] = r_vals * np.sin(rad)
        df["v"] = r_vals * np.cos(rad)
        num_cands = [
            c for c in df.columns
            if c not in {"date", "ws", "wd", ".id", "u", "v", "x"} and pd.api.types.is_numeric_dtype(df[c])
        ]
        df["z"] = df[num_cands[0]] if num_cands else r_vals

    stats_map: dict[str, str] = {}
    if isinstance(result.clust_stats, pd.DataFrame) and "cluster" in result.clust_stats.columns:
        mean_col = next((c for c in result.clust_stats.columns if c.startswith("mean_")), None)
        for _, srow in result.clust_stats.iterrows():
            cl = str(srow["cluster"])
            pct = srow.get("n_percent")
            mval = srow.get(mean_col) if mean_col else None
            parts = []
            if pct is not None and np.isfinite(pct):
                parts.append(f"{float(pct):.1f}%")
            if mval is not None and np.isfinite(mval):
                parts.append(f"mean={float(mval):.1f}")
            if parts:
                stats_map[cl] = f"{cl} ({', '.join(parts)})"

    df["_cl_label"] = df["cluster"].apply(lambda v: f"C{int(v)}" if isinstance(v, (int, np.integer, float)) and np.isfinite(v) else str(v))
    facet_cols = ["nclust"] if ("nclust" in df.columns and df["nclust"].nunique() > 1) else []
    panels = _iter_facets(df, facet_cols)
    spec = "scene" if view_3d else "xy"
    fig, nrows, ncols, coords = _create_facet_figure([p[0] for p in panels], spec_type=spec)

    cl_levels = sorted(df["_cl_label"].unique().tolist())
    colors = _open_palette("Set1", n=max(1, len(cl_levels)))
    col_map = {cl: colors[i % len(colors)] for i, cl in enumerate(cl_levels)}

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        for cl in cl_levels:
            sub_cl = sub[sub["_cl_label"] == cl]
            if sub_cl.empty:
                continue
            disp = stats_map.get(cl, cl)
            if view_3d:
                fig.add_trace(
                    go.Scatter3d(
                        x=sub_cl["u"],
                        y=sub_cl["v"],
                        z=sub_cl["z"] if "z" in sub_cl.columns else sub_cl.get("x", 0.0),
                        mode="markers",
                        marker=dict(size=4, color=col_map[cl]),
                        name=disp,
                        legendgroup=cl,
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )
            else:
                ws_v = np.hypot(sub_cl["u"], sub_cl["v"])
                wd_v = np.mod(np.degrees(np.arctan2(sub_cl["u"], sub_cl["v"])), 360.0)
                trace_cls = go.Scattergl if len(sub_cl) > 2000 else go.Scatter
                fig.add_trace(
                    trace_cls(
                        x=sub_cl["u"],
                        y=sub_cl["v"],
                        mode="markers",
                        marker=dict(size=6 if is_grid else 5, symbol="square" if is_grid else "circle", color=col_map[cl]),
                        name=disp,
                        legendgroup=cl,
                        showlegend=(idx == 0),
                        customdata=np.column_stack([ws_v, wd_v]),
                        hovertemplate=f"{disp}<br>ws: %{{customdata[0]:.1f}}<br>wd: %{{customdata[1]:.0f}}°<extra></extra>",
                    ),
                    row=r,
                    col=c,
                )
        if not view_3d:
            max_r = float(np.nanmax(np.hypot(sub["u"], sub["v"]))) if len(sub) else 1.0
            _add_polar_overlays(fig, max_r, r, c)

    if view_3d:
        fig.update_scenes(xaxis_title="u (m/s)", yaxis_title="v (m/s)", zaxis_title="value")
    else:
        _lock_equal_aspect(fig, nrows, ncols, len(panels))
        fig.update_xaxes(title_text="u (m/s)", showgrid=False, zeroline=False)
        fig.update_yaxes(title_text="v (m/s)", showgrid=False, zeroline=False)
    return fig


def _render_polar_freq(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    known = {"ws", "wd", "weights"}
    facet_cols = _infer_facet_cols(df, known)
    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="polar")

    ws_u = np.sort(df["ws"].dropna().unique())
    ws_step = float(np.min(np.diff(ws_u))) if len(ws_u) > 1 else 1.0
    wd_u = np.sort(df["wd"].dropna().unique())
    wd_step = float(np.min(np.diff(wd_u))) if len(wd_u) > 1 else 10.0

    is_cat = isinstance(df["weights"].dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(df["weights"])
    if is_cat:
        cats = _ordered_levels(df["weights"])
        pal = _open_palette("default", n=max(1, len(cats)))
        col_map = {cat: pal[i % len(pal)] for i, cat in enumerate(cats)}
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            for cat in cats:
                sc = sub[sub["weights"] == cat]
                if sc.empty:
                    continue
                tops = sc["ws"].to_numpy(dtype=float)
                bases = np.maximum(0.0, tops - ws_step)
                fig.add_trace(
                    go.Barpolar(
                        r=tops - bases,
                        base=bases,
                        theta=sc["wd"],
                        width=np.full(len(sc), wd_step),
                        marker_color=col_map[cat],
                        name=str(cat),
                        legendgroup=str(cat),
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )
    else:
        cscale = _open_colorscale("default", n=16)
        w_all = df["weights"].to_numpy(dtype=float)
        fin = w_all[np.isfinite(w_all)]
        cmin, cmax = (float(np.min(fin)), float(np.max(fin))) if len(fin) else (0.0, 1.0)
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            tops = sub["ws"].to_numpy(dtype=float)
            bases = np.maximum(0.0, tops - ws_step)
            fig.add_trace(
                go.Barpolar(
                    r=tops - bases,
                    base=bases,
                    theta=sub["wd"],
                    width=np.full(len(sub), wd_step),
                    marker=dict(
                        color=sub["weights"],
                        colorscale=cscale,
                        cmin=cmin,
                        cmax=cmax,
                        showscale=(idx == 0),
                        colorbar=dict(title="weights") if idx == 0 else None,
                    ),
                    customdata=sub["weights"],
                    hovertemplate="wd: %{theta}°<br>ws: %{r:.1f}<br>value: %{customdata:.2f}<extra></extra>",
                    showlegend=False,
                ),
                row=r,
                col=c,
            )

    _style_polar_axes(fig)
    return fig


def _render_polar_annulus(result: OpenairResult, *, view_3d: bool = False) -> go.Figure:
    df = result.data.copy()
    cols = list(df.columns)
    wd_idx = cols.index("wd")
    period_col = cols[wd_idx - 1]
    facet_cols = cols[: max(0, wd_idx - 1)]

    is_cat = isinstance(df["pred"].dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(df["pred"])
    if is_cat:
        df["_pred_num"] = pd.Categorical(df["pred"]).codes.astype(float)
    else:
        df["_pred_num"] = pd.to_numeric(df["pred"], errors="coerce").astype(float)

    panels = _iter_facets(df, facet_cols)
    spec = "scene" if view_3d else "xy"
    fig, nrows, ncols, coords = _create_facet_figure([p[0] for p in panels], spec_type=spec)
    cscale = _open_colorscale("default", n=16)

    fin = df["_pred_num"].dropna().to_numpy(dtype=float)
    zmin = float(np.min(fin)) if len(fin) else 0.0
    zmax = float(np.max(fin)) if len(fin) else 1.0

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        if pd.api.types.is_datetime64_any_dtype(sub[period_col]):
            t_num = pd.to_datetime(sub[period_col]).astype("int64").to_numpy(dtype=float)
        else:
            t_num = pd.to_numeric(sub[period_col], errors="coerce").to_numpy(dtype=float)
        t_min, t_max = float(np.nanmin(t_num)), float(np.nanmax(t_num))
        span = (t_max - t_min) if t_max > t_min else 1.0
        r_inner, r_outer = 0.5, 1.0
        r_norm = r_inner + (r_outer - r_inner) * (t_num - t_min) / span
        rad = np.deg2rad(sub["wd"].to_numpy(dtype=float))
        ux = r_norm * np.sin(rad)
        vy = r_norm * np.cos(rad)
        z_vals = sub["_pred_num"].to_numpy(dtype=float)

        valid = np.isfinite(ux) & np.isfinite(vy) & np.isfinite(z_vals)
        grid_1d = np.linspace(-r_outer, r_outer, 110)
        uu, vv = np.meshgrid(grid_1d, grid_1d)
        rr = np.hypot(uu, vv)
        z_grid = griddata((ux[valid], vy[valid]), z_vals[valid], (uu, vv), method="linear")
        z_grid[(rr < r_inner) | (rr > r_outer)] = np.nan

        if view_3d:
            fig.add_trace(
                go.Surface(
                    x=grid_1d,
                    y=grid_1d,
                    z=z_grid,
                    colorscale=cscale,
                    cmin=zmin,
                    cmax=zmax,
                    showscale=(idx == 0),
                ),
                row=r,
                col=c,
            )
        else:
            wd_grid = np.mod(np.degrees(np.arctan2(uu, vv)), 360.0)
            t_grid = t_min + np.clip((rr - r_inner) / (r_outer - r_inner), 0.0, 1.0) * span
            fig.add_trace(
                go.Heatmap(
                    x=grid_1d,
                    y=grid_1d,
                    z=z_grid,
                    colorscale=cscale,
                    zmin=zmin,
                    zmax=zmax,
                    zsmooth="best",
                    showscale=(idx == 0),
                    colorbar=dict(title="pred") if idx == 0 else None,
                    customdata=np.dstack([wd_grid, t_grid]),
                    hovertemplate=(
                        f"wd: %{{customdata[0]:.0f}}°<br>"
                        f"{_plotly_text(period_col)}: %{{customdata[1]:.1f}}<br>"
                        "value: %{z:.2f}<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )
            _add_polar_overlays(fig, r_outer, r, c, inner_r=r_inner)

    if view_3d:
        fig.update_scenes(xaxis_title="E-W", yaxis_title="N-S", zaxis_title="value", aspectmode="cube")
    else:
        _lock_equal_aspect(fig, nrows, ncols, len(panels))
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    return fig


def _render_percentile_rose(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    base_known = {"wd", "percentile", "id"}
    num_cands = [c for c in df.columns if c not in base_known and pd.api.types.is_numeric_dtype(df[c])]
    val_col = num_cands[0] if num_cands else "value"
    facet_cols = _infer_facet_cols(df, base_known | {val_col})
    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="polar")

    pcts_all = sorted(df["percentile"].dropna().unique().tolist())
    pct_bands = sorted([p for p in pcts_all if p < 999.0], reverse=True)
    has_mean = any(p >= 999.0 for p in pcts_all)
    colors = _open_palette("default", n=max(1, len(pct_bands)), alpha=0.65)
    col_map = {p: colors[i % len(colors)] for i, p in enumerate(pct_bands)}

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        for p_val in pct_bands:
            sp = sub[sub["percentile"] == p_val].sort_values("wd")
            if sp.empty:
                continue
            r_arr = sp[val_col].to_numpy(dtype=float)
            th_arr = sp["wd"].to_numpy(dtype=float)
            if len(th_arr) > 1 and th_arr[0] != th_arr[-1]:
                r_arr = np.append(r_arr, r_arr[0])
                th_arr = np.append(th_arr, th_arr[0])
            lbl = f"{p_val:g}th"
            fig.add_trace(
                go.Scatterpolar(
                    r=r_arr,
                    theta=th_arr,
                    mode="lines",
                    fill="toself",
                    fillcolor=col_map[p_val],
                    line=dict(color=col_map[p_val], width=1.2),
                    name=lbl,
                    legendgroup=lbl,
                    showlegend=(idx == 0),
                ),
                row=r,
                col=c,
            )
        if has_mean:
            sm = sub[sub["percentile"] >= 999.0].sort_values("wd")
            if not sm.empty:
                r_arr = sm[val_col].to_numpy(dtype=float)
                th_arr = sm["wd"].to_numpy(dtype=float)
                if len(th_arr) > 1 and th_arr[0] != th_arr[-1]:
                    r_arr = np.append(r_arr, r_arr[0])
                    th_arr = np.append(th_arr, th_arr[0])
                fig.add_trace(
                    go.Scatterpolar(
                        r=r_arr,
                        theta=th_arr,
                        mode="lines",
                        line=dict(color="black", width=2, dash="dash"),
                        name="mean",
                        legendgroup="mean",
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )

    _style_polar_axes(fig)
    return fig


# =============================================================================
# 3. Time Series & Temporal Variation Plots
# =============================================================================


def _render_time_plot(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    has_group = "group" in df.columns
    known = {"date", "variable", "value", "group", "ws", "wd"}
    extra_facets = _infer_facet_cols(df, known)

    if extra_facets:
        facet_cols = extra_facets
    elif not has_group and df["variable"].nunique() > 1:
        facet_cols = ["variable"]
    else:
        facet_cols = []

    panels = _iter_facets(df, facet_cols)
    fig, nrows, _, coords = _create_facet_figure(
        [p[0] for p in panels],
        spec_type="xy",
        shared_xaxes=True,
    )

    series_col = "group" if has_group else "variable"
    series_levels = _ordered_levels(df[series_col])
    colors = _open_palette("hue", n=max(1, len(series_levels)))
    col_map = {lv: colors[i % len(colors)] for i, lv in enumerate(series_levels)}

    for idx, (plabel, sub) in enumerate(panels):
        r, c = coords[idx]
        for lv in series_levels:
            sl = sub[sub[series_col] == lv].sort_values("date")
            if sl.empty:
                continue
            disp = _plotly_text(lv)
            fig.add_trace(
                go.Scatter(
                    x=sl["date"],
                    y=sl["value"],
                    mode="lines",
                    name=disp,
                    legendgroup=str(lv),
                    showlegend=(idx == 0 or facet_cols == ["variable"]),
                    line=dict(color=col_map[lv], width=1.6),
                ),
                row=r,
                col=c,
            )
        fig.update_yaxes(title_text=_plotly_text(plabel) if facet_cols == ["variable"] else "concentration", row=r, col=c)

    fig.update_xaxes(rangeslider_visible=True, row=nrows, col=1)
    return fig


def _render_time_prop(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    known_stats = {"xleft", "xright", "mean_value", "n", "weighted_mean", "Var1", "var2", "var2lag", "date"}
    remaining = [c for c in df.columns if c not in known_stats]
    # In timeProp: remaining contains [type_cols..., proportion_col, pollutant_col]
    pol_col = next((c for c in reversed(remaining) if pd.api.types.is_numeric_dtype(df[c])), remaining[-1])
    non_pol = [c for c in remaining if c != pol_col]
    prop_col = non_pol[-1] if non_pol else "proportion"
    facet_cols = non_pol[:-1][:2]

    panels = _iter_facets(df, facet_cols)
    fig, nrows, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy", shared_xaxes=True)
    prop_levels = _ordered_levels(df[prop_col])
    colors = _open_palette("default", n=max(1, len(prop_levels)))
    col_map = {lv: colors[i % len(colors)] for i, lv in enumerate(prop_levels)}

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        for lv in prop_levels:
            sl = sub[sub[prop_col] == lv].sort_values("date")
            if sl.empty:
                continue
            fig.add_trace(
                go.Bar(
                    x=sl["date"],
                    y=sl["Var1"],
                    name=_plotly_text(lv),
                    legendgroup=str(lv),
                    showlegend=(idx == 0),
                    marker_color=col_map[lv],
                    customdata=np.column_stack([sl["mean_value"], sl["n"]]),
                    hovertemplate=(
                        f"{_plotly_text(prop_col)}: {_plotly_text(lv)}<br>"
                        "date: %{x}<br>"
                        "weighted contribution: %{y:.2f}<br>"
                        "overall mean: %{customdata[0]:.2f}<br>"
                        "n: %{customdata[1]}<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )

    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text=_plotly_text(pol_col))
    fig.update_xaxes(rangeslider_visible=True, row=nrows, col=1)
    return fig


def _add_variation_traces(
    fig: go.Figure,
    df_panel: pd.DataFrame,
    group_levels: list[Any],
    col_map: dict[Any, str],
    fill_map: dict[Any, str],
    *,
    row: int,
    col: int,
    show_legend: bool,
) -> None:
    """Plot mean/median traces + CI ribbons onto a single subplot."""
    ci_levels = sorted(df_panel["ci"].dropna().unique().tolist(), reverse=True)
    for gi, grp in enumerate(group_levels):
        sg = df_panel[df_panel["group"] == grp]
        if sg.empty:
            continue
        disp = _plotly_text(grp)
        for ci_val in ci_levels:
            sc = sg[sg["ci"] == ci_val]
            if sc.empty:
                continue
            _add_ci_ribbon(
                fig,
                sc["x"],
                sc["min"],
                sc["max"],
                fill_map[grp],
                row=row,
                col=col,
                legendgroup=str(grp),
            )
        # Use first CI slice for central line
        s_mid = sg[sg["ci"] == ci_levels[0]] if ci_levels else sg
        fig.add_trace(
            go.Scatter(
                x=s_mid["x"],
                y=s_mid["mid"],
                mode="lines+markers",
                marker=dict(size=4),
                line=dict(color=col_map[grp], width=2),
                name=disp,
                legendgroup=str(grp),
                showlegend=(show_legend and gi >= 0),
            ),
            row=row,
            col=col,
        )


def _render_time_variation(result: OpenairResult, **_: Any) -> go.Figure:
    datum = result.data
    subsets = list(datum.get("subsets", [k for k in datum if k != "subsets"]))
    first_df = datum[subsets[0]]
    group_levels = _ordered_levels(first_df["group"])
    colors = _open_palette("hue", n=max(1, len(group_levels)))
    fills = _open_palette("hue", n=max(1, len(group_levels)), alpha=0.22)
    col_map = {g: colors[i % len(colors)] for i, g in enumerate(group_levels)}
    fill_map = {g: fills[i % len(fills)] for i, g in enumerate(group_levels)}

    has_hw = "hour.weekday" in datum and ("type" in datum["hour.weekday"].columns or "type_y" in datum["hour.weekday"].columns)
    lower_panels = [p for p in subsets if p != "hour.weekday"]

    if has_hw and lower_panels:
        hw_df = datum["hour.weekday"]
        wk_col = "type_y" if "type_y" in hw_df.columns else "type"
        wk_levels = _ordered_levels(hw_df[wk_col])
        n_top = max(1, len(wk_levels))
        n_bot = max(1, len(lower_panels))
        total_cols = math.lcm(n_top, n_bot)
        top_span = total_cols // n_top
        bot_span = total_cols // n_bot

        row1_specs: list[Any] = [None] * total_cols
        top_titles: list[str] = []
        for i, wk in enumerate(wk_levels):
            c_idx = i * top_span
            row1_specs[c_idx] = {"colspan": top_span}
            top_titles.append(str(wk)[:3])

        row2_specs: list[Any] = [None] * total_cols
        bot_titles: list[str] = []
        for j, pname in enumerate(lower_panels):
            c_idx = j * bot_span
            row2_specs[c_idx] = {"colspan": bot_span}
            bot_titles.append(pname)

        fig = make_subplots(
            rows=2,
            cols=total_cols,
            specs=[row1_specs, row2_specs],
            subplot_titles=top_titles + bot_titles,
            vertical_spacing=0.14,
            horizontal_spacing=0.03,
        )

        # Top row: weekday x hour
        for i, wk in enumerate(wk_levels):
            sub_wk = hw_df[hw_df[wk_col] == wk]
            # If also conditioned by extra type_x, aggregate/pick mean per x,group,ci or plot each
            if "type_x" in sub_wk.columns:
                sub_wk = (
                    sub_wk.groupby(["x", "group", "ci"], observed=True, as_index=False)[["mid", "min", "max"]]
                    .mean()
                )
            _add_variation_traces(
                fig,
                sub_wk,
                group_levels,
                col_map,
                fill_map,
                row=1,
                col=i * top_span + 1,
                show_legend=(i == 0),
            )
            fig.update_xaxes(tickvals=[0, 6, 12, 18, 23], row=1, col=i * top_span + 1)

        # Bottom row: hour, month, weekday
        for j, pname in enumerate(lower_panels):
            sub_p = datum[pname]
            if "type" in sub_p.columns:
                sub_p = (
                    sub_p.groupby(["x", "group", "ci"], observed=True, as_index=False)[["mid", "min", "max"]]
                    .mean()
                )
            _add_variation_traces(
                fig,
                sub_p,
                group_levels,
                col_map,
                fill_map,
                row=2,
                col=j * bot_span + 1,
                show_legend=False,
            )
        fig.update_yaxes(title_text="level", row=1, col=1)
        fig.update_yaxes(title_text="level", row=2, col=1)
        return fig

    # Fallback: single-row panels
    fig, _, _, coords = _create_facet_figure(subsets, spec_type="xy")
    for idx, pname in enumerate(subsets):
        r, c = coords[idx]
        sub_p = datum[pname]
        if "type" in sub_p.columns:
            sub_p = sub_p.groupby(["x", "group", "ci"], observed=True, as_index=False)[["mid", "min", "max"]].mean()
        _add_variation_traces(fig, sub_p, group_levels, col_map, fill_map, row=r, col=c, show_legend=(idx == 0))
    return fig


def _render_variation_plot(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    known = {"x", "group", "ci", "mid", "min", "max", "statistic"}
    facet_cols = _infer_facet_cols(df, known)
    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")

    group_levels = _ordered_levels(df["group"])
    colors = _open_palette("hue", n=max(1, len(group_levels)))
    fills = _open_palette("hue", n=max(1, len(group_levels)), alpha=0.22)
    col_map = {g: colors[i % len(colors)] for i, g in enumerate(group_levels)}
    fill_map = {g: fills[i % len(fills)] for i, g in enumerate(group_levels)}

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        _add_variation_traces(fig, sub, group_levels, col_map, fill_map, row=r, col=c, show_legend=(idx == 0))
    fig.update_yaxes(title_text="level")
    return fig


def _render_calendar_plot(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    is_cat = isinstance(df["conc.mat"].dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(df["conc.mat"])
    if is_cat:
        df["_z_num"] = pd.Categorical(df["conc.mat"]).codes.astype(float)
        df.loc[df["conc.mat"].isna(), "_z_num"] = np.nan
    else:
        df["_z_num"] = pd.to_numeric(df["conc.mat"], errors="coerce")

    panels = _iter_facets(df, ["cuts"]) if "cuts" in df.columns else [("", df)]
    fig, nrows, ncols, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")
    cscale = _open_colorscale("heat", n=16)

    fin = df["_z_num"].dropna().to_numpy(dtype=float)
    zmin, zmax = (float(np.min(fin)), float(np.max(fin))) if len(fin) else (0.0, 1.0)
    x_vals = sorted(df["x"].unique().tolist())
    y_vals = sorted(df["y"].unique().tolist())

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        z_mat = np.full((len(y_vals), len(x_vals)), np.nan)
        hover_mat = np.full((len(y_vals), len(x_vals)), "", dtype=object)
        xi_map = {v: i for i, v in enumerate(x_vals)}
        yi_map = {v: i for i, v in enumerate(y_vals)}

        for _, row_d in sub.iterrows():
            ix = xi_map[row_d["x"]]
            iy = yi_map[row_d["y"]]
            z_mat[iy, ix] = row_d["_z_num"]
            dt_str = str(row_d["date"])[:10] if pd.notna(row_d.get("date")) else ""
            val = row_d.get("value", row_d.get("conc.mat"))
            val_str = f"{float(val):.2f}" if pd.notna(val) and isinstance(val, (int, float, np.number)) else str(val)
            hover_mat[iy, ix] = f"{dt_str}<br>value: {val_str}" if dt_str else f"day {int(row_d['date.mat'])}: NA"

        fig.add_trace(
            go.Heatmap(
                x=x_vals,
                y=y_vals,
                z=z_mat,
                colorscale=cscale,
                zmin=zmin,
                zmax=zmax,
                showscale=(idx == 0),
                colorbar=dict(title="value") if idx == 0 else None,
                xgap=2,
                ygap=2,
                text=hover_mat,
                hovertemplate="%{text}<extra></extra>",
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter(
                x=sub["x"],
                y=sub["y"],
                mode="text",
                text=sub["date.mat"].astype(int).astype(str),
                textfont=dict(
                    size=10,
                    color=["rgba(120,120,120,0.65)" if pd.isna(v) else "#111111" for v in sub["_z_num"]],
                ),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=r,
            col=c,
        )

    _lock_equal_aspect(fig, nrows, ncols, len(panels))
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    return fig


# =============================================================================
# 4. Scatter, Distribution, Correlation & Trend Plots
# =============================================================================


def _render_scatter_plot(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    fit = result.fit

    # Case A: method="level" (xgrid, ygrid, z)
    if "xgrid" in df.columns and "ygrid" in df.columns:
        num_cands = [c for c in df.columns if c not in {"xgrid", "ygrid"} and pd.api.types.is_numeric_dtype(df[c])]
        z_col = num_cands[-1] if num_cands else "z"
        facet_cols = _infer_facet_cols(df, {"xgrid", "ygrid", z_col})
        panels = _iter_facets(df, facet_cols)
        fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")
        cscale = _open_colorscale("default", n=16)
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            piv = sub.pivot_table(index="ygrid", columns="xgrid", values=z_col, aggfunc="mean").sort_index(axis=0).sort_index(axis=1)
            fig.add_trace(
                go.Heatmap(
                    x=piv.columns.to_numpy(dtype=float),
                    y=piv.index.to_numpy(dtype=float),
                    z=piv.to_numpy(dtype=float),
                    colorscale=cscale,
                    showscale=(idx == 0),
                    colorbar=dict(title=_plotly_text(z_col)) if idx == 0 else None,
                ),
                row=r,
                col=c,
            )
        fig.update_xaxes(title_text="x")
        fig.update_yaxes(title_text="y")
        return fig

    # Case B: method="density" (x, y, z)
    if set(["x", "y", "z"]).issubset(df.columns) and len(df) >= 1000 and df["x"].nunique() <= 512 and df["y"].nunique() <= 512:
        facet_cols = _infer_facet_cols(df, {"x", "y", "z"})
        panels = _iter_facets(df, facet_cols)
        fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")
        cscale = _open_colorscale("default", n=16)
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            piv = sub.pivot_table(index="y", columns="x", values="z", aggfunc="mean").sort_index(axis=0).sort_index(axis=1)
            fig.add_trace(
                go.Heatmap(
                    x=piv.columns.to_numpy(dtype=float),
                    y=piv.index.to_numpy(dtype=float),
                    z=piv.to_numpy(dtype=float),
                    colorscale=cscale,
                    zsmooth="best",
                    showscale=(idx == 0),
                    colorbar=dict(title="density") if idx == 0 else None,
                ),
                row=r,
                col=c,
            )
        return fig

    # Case C: scatter / hexbin point cloud
    fit_stat_cols = {"intercept", "intercept.se", "slope", "slope.se", "r.squared", "n"}
    fit_meta_cols = [c for c in fit.columns if c not in fit_stat_cols] if isinstance(fit, pd.DataFrame) else []
    non_date_cols = [c for c in df.columns if c != "date"]
    num_cols = [c for c in non_date_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in non_date_cols if c not in num_cols]

    x_col = num_cols[0] if len(num_cols) >= 1 else non_date_cols[0]
    y_col = num_cols[1] if len(num_cols) >= 2 else (non_date_cols[1] if len(non_date_cols) >= 2 else x_col)
    z_col = num_cols[2] if len(num_cols) >= 3 else None

    group_col: str | None = None
    facet_cols: list[str] = []
    if len(cat_cols) == 1:
        if fit_meta_cols and cat_cols[0] in fit_meta_cols and len(fit_meta_cols) == 1:
            # Determine if cat_col was group or facet (if multiple rows in fit for 1 panel or 1 cat)
            group_col = cat_cols[0]
        else:
            facet_cols = cat_cols
    elif len(cat_cols) >= 2:
        group_col = cat_cols[0]
        facet_cols = cat_cols[1:3]

    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")
    trace_cls = go.Scattergl if len(df) > 2000 else go.Scatter

    if z_col is not None:
        cscale = _open_colorscale("default", n=16)
        z_fin = df[z_col].dropna().to_numpy(dtype=float)
        cmin, cmax = (float(np.min(z_fin)), float(np.max(z_fin))) if len(z_fin) else (0.0, 1.0)
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            fig.add_trace(
                trace_cls(
                    x=sub[x_col],
                    y=sub[y_col],
                    mode="markers",
                    marker=dict(
                        size=5,
                        color=sub[z_col],
                        colorscale=cscale,
                        cmin=cmin,
                        cmax=cmax,
                        showscale=(idx == 0),
                        colorbar=dict(title=_plotly_text(z_col)) if idx == 0 else None,
                    ),
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
    elif group_col is not None:
        g_levels = _ordered_levels(df[group_col])
        colors = _open_palette("hue", n=max(1, len(g_levels)))
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            for gi, glv in enumerate(g_levels):
                sg = sub[sub[group_col] == glv]
                if sg.empty:
                    continue
                fig.add_trace(
                    trace_cls(
                        x=sg[x_col],
                        y=sg[y_col],
                        mode="markers",
                        marker=dict(size=5, color=colors[gi % len(colors)], opacity=0.75),
                        name=_plotly_text(glv),
                        legendgroup=str(glv),
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )
    else:
        col0 = _open_palette("hue", n=1)[0]
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            fig.add_trace(
                trace_cls(
                    x=sub[x_col],
                    y=sub[y_col],
                    mode="markers",
                    marker=dict(size=5, color=col0, opacity=0.75),
                    name="data",
                    showlegend=False,
                ),
                row=r,
                col=c,
            )

    # Overlay linear regression lines from result.fit if present
    if isinstance(fit, pd.DataFrame) and not fit.empty:
        for idx, (plabel, sub) in enumerate(panels):
            r, c = coords[idx]
            xv = pd.to_numeric(sub[x_col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(xv) < 2:
                continue
            xmin, xmax = float(np.min(xv)), float(np.max(xv))
            xs = np.linspace(xmin, xmax, 50)
            sub_fit = fit
            if facet_cols:
                for fc in facet_cols:
                    if fc in fit.columns and not sub.empty:
                        val0 = sub[fc].iloc[0]
                        sub_fit = sub_fit[sub_fit[fc] == val0]
            for fi, frow in sub_fit.iterrows():
                slope = float(frow["slope"])
                intercept = float(frow["intercept"])
                r2 = float(frow["r.squared"])
                if not (np.isfinite(slope) and np.isfinite(intercept)):
                    continue
                grp_lbl = f"{frow[group_col]} " if group_col and group_col in frow else ""
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=intercept + slope * xs,
                        mode="lines",
                        line=dict(color="#111111" if group_col is None else None, width=2),
                        name=f"{grp_lbl}fit (R²={r2:.2f})",
                        showlegend=True,
                    ),
                    row=r,
                    col=c,
                )

    fig.update_xaxes(title_text=_plotly_text(x_col))
    fig.update_yaxes(title_text=_plotly_text(y_col))
    return fig


def _render_dist_plot(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    known = {"x", "group", "date"}
    facet_cols = _infer_facet_cols(df, known)
    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")

    g_levels = _ordered_levels(df["group"])
    colors = _open_palette("hue", n=max(1, len(g_levels)))
    col_map = {g: colors[i % len(colors)] for i, g in enumerate(g_levels)}

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        for g in g_levels:
            vals = sub.loc[sub["group"] == g, "x"].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            disp = _plotly_text(g)
            fig.add_trace(
                go.Histogram(
                    x=vals,
                    histnorm="probability density",
                    name=disp,
                    legendgroup=str(g),
                    showlegend=(idx == 0),
                    marker_color=col_map[g],
                    opacity=0.55,
                ),
                row=r,
                col=c,
            )
            if len(vals) >= 5 and np.std(vals) > 0:
                kde = stats.gaussian_kde(vals)
                xs = np.linspace(float(np.min(vals)), float(np.max(vals)), 150)
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=kde(xs),
                        mode="lines",
                        line=dict(color=col_map[g], width=2),
                        name=f"{disp} KDE",
                        legendgroup=str(g),
                        showlegend=False,
                    ),
                    row=r,
                    col=c,
                )

    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="concentration")
    fig.update_yaxes(title_text="density")
    return fig


def _render_cor_plot(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    known = {"row", "col", "cor", "pval", "psig", "pstars"}
    facet_cols = _infer_facet_cols(df, known)
    panels = _iter_facets(df, facet_cols)
    fig, nrows, ncols, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")
    cscale = _open_colorscale("RdBu", n=11)

    if isinstance(result.clust, dict) and "labels" in result.clust:
        order = [str(x) for x in result.clust["labels"]]
    else:
        order = list(dict.fromkeys(df["row"].astype(str).tolist()))

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        piv_cor = sub.pivot_table(index="row", columns="col", values="cor", aggfunc="mean")
        piv_star = sub.pivot_table(index="row", columns="col", values="pstars", aggfunc="first")
        vars_present = [v for v in order if v in piv_cor.index and v in piv_cor.columns]
        if not vars_present:
            vars_present = list(piv_cor.index)
        piv_cor = piv_cor.reindex(index=vars_present, columns=vars_present)
        piv_star = piv_star.reindex(index=vars_present, columns=vars_present)

        z_mat = piv_cor.to_numpy(dtype=float)
        text_mat = np.empty(z_mat.shape, dtype=object)
        for i in range(z_mat.shape[0]):
            for j in range(z_mat.shape[1]):
                val = z_mat[i, j]
                st = piv_star.iloc[i, j]
                st_str = "" if pd.isna(st) else str(st)
                text_mat[i, j] = f"{val:.2f}{st_str}" if np.isfinite(val) else ""

        disp_vars = [_plotly_text(v) for v in vars_present]
        fig.add_trace(
            go.Heatmap(
                x=disp_vars,
                y=disp_vars,
                z=z_mat,
                zmin=-1.0,
                zmax=1.0,
                zmid=0.0,
                colorscale=cscale,
                text=text_mat,
                texttemplate="%{text}",
                showscale=(idx == 0),
                colorbar=dict(title="r") if idx == 0 else None,
                hovertemplate="x: %{x}<br>y: %{y}<br>r: %{z:.3f}<extra></extra>",
            ),
            row=r,
            col=c,
        )

    _lock_equal_aspect(fig, nrows, ncols, len(panels))
    return fig


def _render_theil_sen(result: OpenairResult, **_: Any) -> go.Figure:
    main_df = result.data["main.data"].copy()
    known = {
        "date", "conc", "imputed", "a", "b", "upper.a", "upper.b", "lower.a", "lower.b",
        "p", "p.stars", "slope", "intercept", "intercept.lower", "intercept.upper",
        "lower", "upper", "slope.percent", "lower.percent", "upper.percent",
    }
    facet_cols = _infer_facet_cols(main_df, known)
    panels = _iter_facets(main_df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")

    pal = _open_palette("hue", n=2)
    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        sub = sub.sort_values("date")
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["conc"],
                mode="lines+markers",
                line=dict(color=pal[0], width=1.6),
                marker=dict(size=5),
                name="observed",
                showlegend=(idx == 0),
            ),
            row=r,
            col=c,
        )
        valid_fit = sub.dropna(subset=["a", "b"])
        if not valid_fit.empty:
            f0 = valid_fit.iloc[0]
            days = _date_to_days(sub["date"])
            y_fit = float(f0["a"]) + float(f0["b"]) * days
            if np.isfinite(f0.get("lower.a", np.nan)) and np.isfinite(f0.get("upper.a", np.nan)):
                y_lo = float(f0["lower.a"]) + float(f0["lower.b"]) * days
                y_hi = float(f0["upper.a"]) + float(f0["upper.b"]) * days
                _add_ci_ribbon(
                    fig,
                    sub["date"],
                    np.minimum(y_lo, y_hi),
                    np.maximum(y_lo, y_hi),
                    "rgba(214,39,40,0.18)",
                    row=r,
                    col=c,
                    legendgroup="Theil-Sen",
                )
            slope_yr = float(f0["slope"])
            p_stars = str(f0.get("p.stars", ""))
            fig.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=y_fit,
                    mode="lines",
                    line=dict(color="#d62728", width=2.2),
                    name=f"slope={slope_yr:.2f}/yr {p_stars}".strip(),
                    legendgroup="Theil-Sen",
                    showlegend=True,
                ),
                row=r,
                col=c,
            )

    fig.update_xaxes(title_text="date")
    fig.update_yaxes(title_text="concentration")
    return fig


def _render_smooth_trend(result: OpenairResult, **_: Any) -> go.Figure:
    obs_df = result.data["data"].copy()
    fit_df = result.data["fit"].copy()
    known = {"variable", "date", "conc", "imputed"}
    facet_cols = _infer_facet_cols(obs_df, known)
    panels = _iter_facets(obs_df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")

    vars_all = _ordered_levels(obs_df["variable"]) if "variable" in obs_df.columns else ["series"]
    colors = _open_palette("hue", n=max(1, len(vars_all)))
    fills = _open_palette("hue", n=max(1, len(vars_all)), alpha=0.22)

    for idx, (_, sub_obs) in enumerate(panels):
        r, c = coords[idx]
        sub_fit = fit_df
        for fc in facet_cols:
            if fc in sub_fit.columns and not sub_obs.empty:
                sub_fit = sub_fit[sub_fit[fc] == sub_obs[fc].iloc[0]]

        for vi, var in enumerate(vars_all):
            vo = sub_obs[sub_obs["variable"] == var].sort_values("date") if "variable" in sub_obs.columns else sub_obs.sort_values("date")
            vf = sub_fit[sub_fit["variable"] == var].sort_values("date") if "variable" in sub_fit.columns else sub_fit.sort_values("date")
            col = colors[vi % len(colors)]
            fcol = fills[vi % len(fills)]
            disp = _plotly_text(var)
            if not vo.empty:
                fig.add_trace(
                    go.Scatter(
                        x=vo["date"],
                        y=vo["conc"],
                        mode="lines+markers",
                        line=dict(color=col, width=1, dash="dot"),
                        marker=dict(size=4, color=col),
                        name=f"{disp} obs",
                        legendgroup=str(var),
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )
            vf_clean = vf.dropna(subset=["pred"])
            if not vf_clean.empty:
                if "lower" in vf_clean.columns and "upper" in vf_clean.columns:
                    _add_ci_ribbon(
                        fig,
                        vf_clean["date"],
                        vf_clean["lower"],
                        vf_clean["upper"],
                        fcol,
                        row=r,
                        col=c,
                        legendgroup=str(var),
                    )
                fig.add_trace(
                    go.Scatter(
                        x=vf_clean["date"],
                        y=vf_clean["pred"],
                        mode="lines",
                        line=dict(color=col, width=2.4),
                        name=f"{disp} smooth",
                        legendgroup=str(var),
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )

    fig.update_xaxes(title_text="date")
    fig.update_yaxes(title_text="concentration")
    return fig


def _render_trend_level(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    cols = list(df.columns)
    x_col, y_col = cols[0], cols[1]
    n_idx = cols.index("n")
    val_col = cols[n_idx - 1]
    facet_cols = cols[2 : n_idx - 1][:2]

    is_cat = isinstance(df[val_col].dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(df[val_col])
    if is_cat:
        df["_z_num"] = pd.Categorical(df[val_col]).codes.astype(float)
        df.loc[df[val_col].isna(), "_z_num"] = np.nan
    else:
        df["_z_num"] = pd.to_numeric(df[val_col], errors="coerce")

    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")
    cscale = _open_colorscale("default", n=16)

    x_levels = [str(v) for v in _ordered_levels(df[x_col])]
    y_levels = [str(v) for v in _ordered_levels(df[y_col])]
    fin = df["_z_num"].dropna().to_numpy(dtype=float)
    zmin, zmax = (float(np.min(fin)), float(np.max(fin))) if len(fin) else (0.0, 1.0)

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        sub_s = sub.copy()
        sub_s["_x"] = sub_s[x_col].astype(str)
        sub_s["_y"] = sub_s[y_col].astype(str)
        piv_z = sub_s.pivot_table(index="_y", columns="_x", values="_z_num", aggfunc="mean").reindex(index=y_levels, columns=x_levels)
        piv_n = sub_s.pivot_table(index="_y", columns="_x", values="n", aggfunc="sum").reindex(index=y_levels, columns=x_levels)
        fig.add_trace(
            go.Heatmap(
                x=x_levels,
                y=y_levels,
                z=piv_z.to_numpy(dtype=float),
                colorscale=cscale,
                zmin=zmin,
                zmax=zmax,
                showscale=(idx == 0),
                colorbar=dict(title=_plotly_text(val_col)) if idx == 0 else None,
                customdata=piv_n.to_numpy(dtype=float),
                hovertemplate=(
                    f"{_plotly_text(x_col)}: %{{x}}<br>"
                    f"{_plotly_text(y_col)}: %{{y}}<br>"
                    f"{_plotly_text(val_col)}: %{{z:.2f}}<br>"
                    "n: %{customdata:.0f}<extra></extra>"
                ),
            ),
            row=r,
            col=c,
        )

    fig.update_xaxes(title_text=_plotly_text(x_col))
    fig.update_yaxes(title_text=_plotly_text(y_col))
    return fig


# =============================================================================
# 5. Model Evaluation Plots (TaylorDiagram, conditionalQuantile, conditionalEval)
# =============================================================================


def _render_taylor_diagram(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    known = {"group", "R", "sd.obs", "sd.mod", "newgrp", "MyGroupVar", "taylor_mod_id"}
    facet_cols = _infer_facet_cols(df, known)
    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="polar")

    pos_only = not bool((df["R"] < 0).any())
    grp_col = "group" if "group" in df.columns else "newgrp"
    grp_levels = _ordered_levels(df[grp_col])
    colors = _open_palette("Set1", n=max(1, len(grp_levels)))
    col_map = {g: colors[i % len(colors)] for i, g in enumerate(grp_levels)}

    r_max = float(max(df["sd.obs"].max(), df["sd.mod"].max()) * 1.15) if not df.empty else 1.0
    cor_ticks = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
    if not pos_only:
        cor_ticks = [-0.99, -0.95, -0.9, -0.8, -0.6, -0.4, -0.2] + cor_ticks

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        sd_obs = float(sub["sd.obs"].iloc[0]) if not sub.empty else 1.0

        # Reference SD arc & observed star
        ang_arc = np.linspace(0.0, 90.0 if pos_only else 180.0, 180)
        fig.add_trace(
            go.Scatterpolar(
                r=np.full_like(ang_arc, sd_obs),
                theta=ang_arc,
                mode="lines",
                line=dict(color="rgba(0,0,0,0.4)", width=1.2, dash="dash"),
                name="ref SD" if idx == 0 else None,
                showlegend=(idx == 0),
                hoverinfo="skip",
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatterpolar(
                r=[sd_obs],
                theta=[0.0],
                mode="markers",
                marker=dict(symbol="star", size=12, color="#111111"),
                name="Observed",
                legendgroup="Observed",
                showlegend=(idx == 0),
                hovertemplate=f"Observed<br>SD: {sd_obs:.2f}<br>R: 1.00<extra></extra>",
            ),
            row=r,
            col=c,
        )

        for g in grp_levels:
            sg = sub[sub[grp_col] == g]
            if sg.empty:
                continue
            r_vals = sg["sd.mod"].to_numpy(dtype=float)
            cor_vals = np.clip(sg["R"].to_numpy(dtype=float), -1.0, 1.0)
            theta_vals = np.degrees(np.arccos(cor_vals))
            fig.add_trace(
                go.Scatterpolar(
                    r=r_vals,
                    theta=theta_vals,
                    mode="markers",
                    marker=dict(size=10, color=col_map[g]),
                    name=_plotly_text(g),
                    legendgroup=str(g),
                    showlegend=(idx == 0),
                    customdata=cor_vals,
                    hovertemplate=(
                        f"{_plotly_text(g)}<br>"
                        "SD(mod): %{r:.2f}<br>"
                        "R: %{customdata:.3f}<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )

    fig.update_polars(
        sector=[0, 90] if pos_only else [0, 180],
        angularaxis=dict(
            direction="counterclockwise",
            rotation=0,
            tickmode="array",
            tickvals=[math.degrees(math.acos(v)) for v in cor_ticks],
            ticktext=[f"{v:g}" for v in cor_ticks],
        ),
        radialaxis=dict(range=[0, r_max], title="Standard deviation"),
    )
    return fig


def _render_conditional_quantile(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    facet_cols = [c for c in df.columns if c not in {"cq", "default"}]
    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        cq_item = sub["cq"].iloc[0]
        qdf = cq_item["quant"]
        orng = cq_item["obs_range"]

        # 10/90th outer bands + 25/75th inner band
        _add_ci_ribbon(fig, qdf["x"], qdf["q3"], qdf["q4"], "rgba(253,174,97,0.40)", row=r, col=c, legendgroup="10/90")
        _add_ci_ribbon(fig, qdf["x"], qdf["q1"], qdf["q2"], "rgba(43,131,186,0.45)", row=r, col=c, legendgroup="25/75")

        fig.add_trace(
            go.Scatter(
                x=qdf["x"],
                y=qdf["med"],
                mode="lines",
                line=dict(color="#d7191c", width=2),
                name="median",
                legendgroup="median",
                showlegend=(idx == 0),
            ),
            row=r,
            col=c,
        )
        omin = float(orng["obs_min"].iloc[0])
        omax = float(orng["obs_max"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=[omin, omax],
                y=[omin, omax],
                mode="lines",
                line=dict(color="#111111", width=1.4, dash="dash"),
                name="1:1 line",
                legendgroup="ideal",
                showlegend=(idx == 0),
            ),
            row=r,
            col=c,
        )

    fig.update_xaxes(title_text="predicted value")
    fig.update_yaxes(title_text="observed value")
    return fig


def _render_conditional_eval(result: OpenairResult, **_: Any) -> go.Figure:
    df = result.data.copy()
    if "Freq" in df.columns:
        known = {"pred.cut", "Freq"}
        rem = [c for c in df.columns if c not in known]
        stat_col = rem[-1] if rem else "group"
        facet_cols = rem[:-1][:2]
        panels = _iter_facets(df, facet_cols)
        fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")
        levels = _ordered_levels(df[stat_col])
        colors = _open_palette("default", n=max(1, len(levels)))
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            for li, lv in enumerate(levels):
                sl = sub[sub[stat_col] == lv]
                fig.add_trace(
                    go.Bar(
                        x=sl["pred.cut"],
                        y=sl["Freq"],
                        name=_plotly_text(lv),
                        legendgroup=str(lv),
                        showlegend=(idx == 0),
                        marker_color=colors[li % len(colors)],
                    ),
                    row=r,
                    col=c,
                )
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title_text="predicted value")
        fig.update_yaxes(title_text="frequency")
        return fig

    known = {"pred.cut", "mean", "lower", "upper", "statistic", "group"}
    extra_facets = _infer_facet_cols(df, known)
    facet_cols = ["statistic"] + extra_facets[:1] if "statistic" in df.columns else extra_facets
    panels = _iter_facets(df, facet_cols)
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type="xy")

    g_levels = _ordered_levels(df["group"]) if "group" in df.columns else ["all"]
    colors = _open_palette("hue", n=max(1, len(g_levels)))
    fills = _open_palette("hue", n=max(1, len(g_levels)), alpha=0.22)

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        for gi, g in enumerate(g_levels):
            sg = sub[sub["group"] == g].sort_values("pred.cut") if "group" in sub.columns else sub.sort_values("pred.cut")
            if sg.empty:
                continue
            col = colors[gi % len(colors)]
            _add_ci_ribbon(fig, sg["pred.cut"], sg["lower"], sg["upper"], fills[gi % len(fills)], row=r, col=c, legendgroup=str(g))
            fig.add_trace(
                go.Scatter(
                    x=sg["pred.cut"],
                    y=sg["mean"],
                    mode="lines+markers",
                    line=dict(color=col, width=2),
                    marker=dict(size=5),
                    name=_plotly_text(g),
                    legendgroup=str(g),
                    showlegend=(idx == 0),
                ),
                row=r,
                col=c,
            )

    fig.update_xaxes(title_text="predicted value")
    fig.update_yaxes(title_text="statistic")
    return fig


# =============================================================================
# 6. Trajectory Plots (trajPlot, trajLevel, trajCluster)
# =============================================================================


def _render_traj_plot(result: OpenairResult, *, view_3d: bool = False) -> go.Figure:
    df = result.data.copy()
    known = {"date", "date2", "lat", "lon", "hour.inc", "theGroup", "len", "height", "pressure"}
    facet_cols = [c for c in df.columns if c not in known and not pd.api.types.is_numeric_dtype(df[c])][:2]
    panels = _iter_facets(df, facet_cols)
    spec = "scene" if view_3d else "geo"
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type=spec)

    grp_col = "theGroup" if "theGroup" in df.columns else None
    groups = _ordered_levels(df[grp_col]) if grp_col else ["trajectory"]
    colors = _open_palette("hue", n=max(1, len(groups)))
    col_map = {g: colors[i % len(colors)] for i, g in enumerate(groups)}

    z_col = "height" if "height" in df.columns else ("pressure" if "pressure" in df.columns else "hour.inc")

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        for g in groups:
            sg = sub[sub[grp_col] == g] if grp_col else sub
            if sg.empty:
                continue
            lons: list[Any] = []
            lats: list[Any] = []
            zs: list[Any] = []
            for _, tdf in sg.groupby("date", sort=False):
                tdf = tdf.sort_values("hour.inc")
                lons.extend(tdf["lon"].tolist() + [None])
                lats.extend(tdf["lat"].tolist() + [None])
                zs.extend(tdf[z_col].tolist() + [None])

            if view_3d:
                fig.add_trace(
                    go.Scatter3d(
                        x=lons,
                        y=lats,
                        z=zs,
                        mode="lines",
                        line=dict(color=col_map[g], width=3),
                        name=_plotly_text(g),
                        legendgroup=str(g),
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )
            else:
                fig.add_trace(
                    go.Scattergeo(
                        lon=lons,
                        lat=lats,
                        mode="lines",
                        line=dict(color=col_map[g], width=1.6),
                        name=_plotly_text(g),
                        legendgroup=str(g),
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )

    if view_3d:
        fig.update_scenes(xaxis_title="Longitude (°)", yaxis_title="Latitude (°)", zaxis_title=_plotly_text(z_col))
    else:
        fig.update_geos(
            fitbounds="locations",
            showland=True,
            landcolor="rgb(242,242,242)",
            showcountries=True,
            countrycolor="rgb(190,190,190)",
            showcoastlines=True,
        )
    return fig


def _render_traj_level(result: OpenairResult, *, view_3d: bool = False) -> go.Figure:
    df = result.data.copy()
    base_known = {"statistic", "xgrid", "ygrid", "count"}
    rem = [c for c in df.columns if c not in base_known]
    val_col = rem[-1] if rem else "count"
    facet_cols = rem[:-1][:2]
    panels = _iter_facets(df, facet_cols)
    spec = "scene" if view_3d else "geo"
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type=spec)

    is_cat = isinstance(df[val_col].dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(df[val_col])
    if is_cat:
        levels = _ordered_levels(df[val_col])
        colors = _open_palette("default", n=max(1, len(levels)))
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            for li, lv in enumerate(levels):
                sl = sub[sub[val_col] == lv]
                if sl.empty:
                    continue
                if view_3d:
                    fig.add_trace(
                        go.Scatter3d(
                            x=sl["xgrid"],
                            y=sl["ygrid"],
                            z=sl["count"],
                            mode="markers",
                            marker=dict(size=7, color=colors[li % len(colors)]),
                            name=_plotly_text(lv),
                            legendgroup=str(lv),
                            showlegend=(idx == 0),
                        ),
                        row=r,
                        col=c,
                    )
                else:
                    fig.add_trace(
                        go.Scattergeo(
                            lon=sl["xgrid"],
                            lat=sl["ygrid"],
                            mode="markers",
                            marker=dict(symbol="square", size=12, color=colors[li % len(colors)]),
                            name=_plotly_text(lv),
                            legendgroup=str(lv),
                            showlegend=(idx == 0),
                            customdata=sl["count"],
                            hovertemplate=f"{_plotly_text(val_col)}: {_plotly_text(lv)}<br>lon: %{{lon}}<br>lat: %{{lat}}<br>count: %{{customdata}}<extra></extra>",
                        ),
                        row=r,
                        col=c,
                    )
    else:
        cscale = _open_colorscale("default", n=16)
        vals = pd.to_numeric(df[val_col], errors="coerce").dropna().to_numpy(dtype=float)
        cmin, cmax = (float(np.min(vals)), float(np.max(vals))) if len(vals) else (0.0, 1.0)
        for idx, (_, sub) in enumerate(panels):
            r, c = coords[idx]
            if view_3d:
                fig.add_trace(
                    go.Scatter3d(
                        x=sub["xgrid"],
                        y=sub["ygrid"],
                        z=sub[val_col],
                        mode="markers",
                        marker=dict(size=7, color=sub[val_col], colorscale=cscale, cmin=cmin, cmax=cmax, showscale=(idx == 0)),
                        showlegend=False,
                    ),
                    row=r,
                    col=c,
                )
            else:
                fig.add_trace(
                    go.Scattergeo(
                        lon=sub["xgrid"],
                        lat=sub["ygrid"],
                        mode="markers",
                        marker=dict(
                            symbol="square",
                            size=12,
                            color=sub[val_col],
                            colorscale=cscale,
                            cmin=cmin,
                            cmax=cmax,
                            showscale=(idx == 0),
                            colorbar=dict(title=_plotly_text(val_col)) if idx == 0 else None,
                        ),
                        customdata=sub["count"],
                        hovertemplate=f"lon: %{{lon}}<br>lat: %{{lat}}<br>{_plotly_text(val_col)}: %{{marker.color:.2f}}<br>count: %{{customdata}}<extra></extra>",
                        showlegend=False,
                    ),
                    row=r,
                    col=c,
                )

    if view_3d:
        fig.update_scenes(xaxis_title="Longitude (°)", yaxis_title="Latitude (°)", zaxis_title=_plotly_text(val_col))
    else:
        fig.update_geos(
            fitbounds="locations",
            showland=True,
            landcolor="rgb(242,242,242)",
            showcountries=True,
            showcoastlines=True,
        )
    return fig


def _render_traj_cluster(result: OpenairResult, *, view_3d: bool = False) -> go.Figure:
    df = result.data["results"].copy()
    known = {"cluster", "hour.inc", "lat", "lon", "date", "n", "freq"}
    facet_cols = _infer_facet_cols(df, known)
    panels = _iter_facets(df, facet_cols)
    spec = "scene" if view_3d else "geo"
    fig, _, _, coords = _create_facet_figure([p[0] for p in panels], spec_type=spec)

    cl_levels = sorted(df["cluster"].astype(str).unique().tolist())
    colors = _open_palette("Set1", n=max(1, len(cl_levels)))
    col_map = {cl: colors[i % len(colors)] for i, cl in enumerate(cl_levels)}

    for idx, (_, sub) in enumerate(panels):
        r, c = coords[idx]
        for cl in cl_levels:
            sc = sub[sub["cluster"].astype(str) == cl].sort_values("hour.inc")
            if sc.empty:
                continue
            freq = float(sc["freq"].iloc[0]) if "freq" in sc.columns and pd.notna(sc["freq"].iloc[0]) else 0.0
            label = f"{cl} ({freq:.1f}%)"
            if view_3d:
                fig.add_trace(
                    go.Scatter3d(
                        x=sc["lon"],
                        y=sc["lat"],
                        z=sc["hour.inc"],
                        mode="lines+markers",
                        line=dict(color=col_map[cl], width=4),
                        marker=dict(size=3),
                        name=label,
                        legendgroup=cl,
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )
            else:
                fig.add_trace(
                    go.Scattergeo(
                        lon=sc["lon"],
                        lat=sc["lat"],
                        mode="lines+markers",
                        line=dict(color=col_map[cl], width=2.5),
                        marker=dict(size=4),
                        name=label,
                        legendgroup=cl,
                        showlegend=(idx == 0),
                    ),
                    row=r,
                    col=c,
                )

    if view_3d:
        fig.update_scenes(xaxis_title="Longitude (°)", yaxis_title="Latitude (°)", zaxis_title="hour.inc")
    else:
        fig.update_geos(
            fitbounds="locations",
            showland=True,
            landcolor="rgb(242,242,242)",
            showcountries=True,
            showcoastlines=True,
        )
    return fig


# =============================================================================
# 7. Public Dispatch & Convenience API
# =============================================================================

_DISPATCH: dict[str, Callable[..., go.Figure]] = {
    "windRose": _render_wind_rose,
    "pollutionRose": _render_wind_rose,
    "polarPlot": _render_polar_surface,
    "polarDiff": _render_polar_surface,
    "polarCluster": _render_polar_cluster,
    "polarFreq": _render_polar_freq,
    "polarAnnulus": _render_polar_annulus,
    "percentileRose": _render_percentile_rose,
    "timePlot": _render_time_plot,
    "timeProp": _render_time_prop,
    "timeVariation": _render_time_variation,
    "variationPlot": _render_variation_plot,
    "calendarPlot": _render_calendar_plot,
    "scatterPlot": _render_scatter_plot,
    "distPlot": _render_dist_plot,
    "corPlot": _render_cor_plot,
    "TaylorDiagram": _render_taylor_diagram,
    "conditionalQuantile": _render_conditional_quantile,
    "conditionalEval": _render_conditional_eval,
    "TheilSen": _render_theil_sen,
    "smoothTrend": _render_smooth_trend,
    "trendLevel": _render_trend_level,
    "trajPlot": _render_traj_plot,
    "trajLevel": _render_traj_level,
    "trajCluster": _render_traj_cluster,
}


def to_plotly(
    result: OpenairResult,
    *,
    view_3d: bool = False,
    height: int | None = None,
    width: int | None = None,
    template: str = "plotly_white",
    title: str | None = None,
) -> go.Figure:
    """Convert an :class:`OpenairResult` into an interactive Plotly ``Figure``.

    Parameters
    ----------
    result:
        Output from any ``pytopenair`` plotting function.
    view_3d:
        When ``True``, render 3D ``go.Surface`` or ``go.Scatter3d`` for supported
        spatial/polar/trajectory plots (``polarPlot``, ``polarDiff``, ``polarCluster``,
        ``polarAnnulus``, ``trajPlot``, ``trajLevel``, ``trajCluster``).
    height, width:
        Optional figure dimensions in pixels.
    template:
        Plotly template name (default ``"plotly_white"``).
    title:
        Optional figure title (formatted with ``quickText`` HTML subscripts).
    """
    if not isinstance(result, OpenairResult):
        raise TypeError(f"Expected an OpenairResult, got {type(result).__name__}.")

    kind = result.plot_kind
    if kind == "rasterScatter":
        if "plotly_figure" in result.extra:
            fig = go.Figure(result.extra["plotly_figure"])
        else:
            fig = result.to_plotly()
    else:
        renderer = _DISPATCH.get(kind)
        if renderer is None:
            raise ValueError(f"Unsupported OpenairResult plot_kind: {kind!r}.")

        fig = renderer(result, view_3d=view_3d)

    layout_kw: dict[str, Any] = {"template": template}
    if height is not None:
        layout_kw["height"] = height
    if width is not None:
        layout_kw["width"] = width
    if title is not None:
        layout_kw["title"] = _plotly_text(title)
    fig.update_layout(**layout_kw)
    return fig


def polarPlot3D(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    *,
    height: int | None = None,
    width: int | None = None,
    template: str = "plotly_white",
    title: str | None = None,
    **kwargs: Any,
) -> go.Figure:
    """Render an interactive 3D polar concentration surface via ``polarPlot(..., plot=False)``."""
    from pytopenair.plots.polar_plot import polarPlot

    res = polarPlot(mydata, pollutant=pollutant, plot=False, **kwargs)
    return to_plotly(
        res,
        view_3d=True,
        height=height,
        width=width,
        template=template,
        title=title,
    )


__all__ = ["to_plotly", "polarPlot3D"]
