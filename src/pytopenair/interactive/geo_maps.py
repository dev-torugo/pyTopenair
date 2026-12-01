"""Interactive geospatial maps for trajectories and monitoring sites (Folium & PyDeck)."""

from __future__ import annotations

import base64
import html
import io
import math
from typing import Any, Sequence

import branca.colormap as bcm
import folium
from folium.plugins import MarkerCluster, TimestampedGeoJson
import numpy as np
import pandas as pd
import pydeck as pdk

from pytopenair.core.colors import _col2rgba, openColours
from pytopenair.core.generics import OpenairResult
from pytopenair.plots.polar_plot import polarPlot
from pytopenair.plots.traj_plots import trajCluster, trajLevel, trajPlot
from pytopenair.plots.wind_rose import pollutionRose, windRose

_VALID_BACKENDS = ("folium", "pydeck")


# ---------------------------------------------------------------------------
# Internal colour & geometry helpers
# ---------------------------------------------------------------------------


def _hex6(color: str) -> str:
    """Convert any R colour name or ``#RRGGBB[AA]`` string to ``#RRGGBB``."""
    rgba = _col2rgba(color)
    if rgba is None:
        return color[:7] if color.startswith("#") and len(color) >= 7 else "#3288BD"
    return f"#{rgba[0]:02X}{rgba[1]:02X}{rgba[2]:02X}"


def _rgba_bytes(color: str, alpha: int = 215) -> list[int]:
    """Convert a colour string to ``[r, g, b, a]`` integer bytes for PyDeck."""
    rgba = _col2rgba(color)
    if rgba is None:
        return [50, 136, 189, alpha]
    r, g, b, a = rgba
    return [int(r), int(g), int(b), int(alpha if a == 255 else a)]


def _palette_hex6(scheme: str | Sequence[str], n: int) -> list[str]:
    return [_hex6(c) for c in openColours(scheme=scheme, n=max(1, int(n)))]


def _normalize_backend(backend: str) -> str:
    b = str(backend).strip().lower()
    if b not in _VALID_BACKENDS:
        raise ValueError(f"`backend` must be one of {_VALID_BACKENDS}, got {backend!r}.")
    return b


def _compute_center_zoom(
    lats: Sequence[float] | np.ndarray,
    lons: Sequence[float] | np.ndarray,
    zoom_start: int | None = None,
) -> tuple[float, float, int]:
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    valid = np.isfinite(lat_arr) & np.isfinite(lon_arr)
    if not np.any(valid):
        return 51.5, -0.1, int(zoom_start) if zoom_start is not None else 5

    lat_v = lat_arr[valid]
    lon_v = lon_arr[valid]
    c_lat = float(0.5 * (np.min(lat_v) + np.max(lat_v)))
    c_lon = float(0.5 * (np.min(lon_v) + np.max(lon_v)))
    if zoom_start is not None:
        return c_lat, c_lon, int(zoom_start)

    span = max(float(np.max(lat_v) - np.min(lat_v)), float(np.max(lon_v) - np.min(lon_v)))
    if span <= 0.15:
        zoom = 11
    elif span <= 0.6:
        zoom = 9
    elif span <= 2.5:
        zoom = 7
    elif span <= 8.0:
        zoom = 5
    elif span <= 25.0:
        zoom = 4
    else:
        zoom = 3
    return c_lat, c_lon, zoom


def _pydeck_map_style(tiles: str) -> str:
    t = str(tiles).lower()
    if "dark" in t:
        return pdk.map_styles.CARTO_DARK
    if "road" in t or "street" in t:
        return pdk.map_styles.CARTO_ROAD
    return pdk.map_styles.CARTO_LIGHT


def _add_html_legend(m: folium.Map, title: str, items: Sequence[tuple[str, str]]) -> None:
    rows = []
    for label, color in items:
        rows.append(
            "<div style='display:flex;align-items:center;margin:2px 0;'>"
            f"<span style='display:inline-block;width:12px;height:12px;margin-right:6px;"
            f"background:{html.escape(color)};border:1px solid #444;border-radius:2px;'></span>"
            f"<span>{html.escape(str(label))}</span>"
            "</div>"
        )
    body = "".join(rows)
    legend_html = (
        "<div style='position:fixed;bottom:24px;right:24px;z-index:9999;"
        "background:rgba(255,255,255,0.92);padding:8px 12px;border-radius:6px;"
        "border:1px solid #bbb;box-shadow:0 1px 4px rgba(0,0,0,0.2);"
        "font-family:sans-serif;font-size:12px;line-height:1.35;color:#222;'>"
        f"<div style='font-weight:600;margin-bottom:4px;'>{html.escape(title)}</div>"
        f"{body}</div>"
    )
    m.get_root().html.add_child(folium.Element(legend_html))


def _add_continuous_colormap(
    m: folium.Map,
    palette: Sequence[str],
    vmin: float,
    vmax: float,
    caption: str,
) -> bcm.LinearColormap:
    lo = float(vmin)
    hi = float(vmax)
    if not np.isfinite(lo) or not np.isfinite(hi):
        lo, hi = 0.0, 1.0
    if lo >= hi:
        hi = lo + 1e-6
    cmap = bcm.LinearColormap(colors=list(palette), vmin=lo, vmax=hi, caption=caption)
    cmap.add_to(m)
    return cmap


def _add_receptor_markers_folium(m: folium.Map, df: pd.DataFrame) -> None:
    if len(df) == 0 or "lat" not in df.columns or "lon" not in df.columns:
        return
    if "hour.inc" in df.columns:
        orig = df[df["hour.inc"] == 0][["lat", "lon"]].drop_duplicates()
        if len(orig) == 0:
            min_abs = float(df["hour.inc"].abs().min())
            orig = df[df["hour.inc"].abs() == min_abs][["lat", "lon"]].drop_duplicates()
    else:
        orig = df[["lat", "lon"]].drop_duplicates().head(1)

    for _, row in orig.iterrows():
        lat_v, lon_v = float(row["lat"]), float(row["lon"])
        if np.isfinite(lat_v) and np.isfinite(lon_v):
            folium.Marker(
                location=[lat_v, lon_v],
                tooltip=f"Receptor ({lat_v:.3f}, {lon_v:.3f})",
                popup=f"<b>Receptor</b><br>Lat: {lat_v:.4f}<br>Lon: {lon_v:.4f}",
                icon=folium.Icon(color="black", icon="star"),
            ).add_to(m)


def _detect_result_kind(result: OpenairResult) -> str:
    kind = result.plot_kind.lower()
    if kind in ("trajplot", "trajlevel", "trajcluster"):
        return kind
    if isinstance(result.data, dict) and "results" in result.data and "traj" in result.data:
        return "trajcluster"
    if isinstance(result.data, pd.DataFrame):
        cols = set(result.data.columns)
        if {"xgrid", "ygrid", "statistic"}.issubset(cols):
            return "trajlevel"
        if {"lat", "lon", "hour.inc", "date"}.issubset(cols):
            return "trajplot"
    raise ValueError(
        f"Unsupported OpenairResult for `to_map` (call={result.call!r}). "
        "Expected result from `trajPlot`, `trajLevel`, or `trajCluster`."
    )


def _scale_elevations(values: np.ndarray, max_height_m: float = 120_000.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    vmin = float(np.min(arr)) if len(arr) else 0.0
    vmax = float(np.max(arr)) if len(arr) else 0.0
    span = vmax - vmin
    if span <= 0.0:
        return np.full(len(arr), max_height_m * 0.25 if vmax > 0 else 0.0, dtype=np.float64)
    return ((arr - vmin) / span) * float(max_height_m)


def _infer_traj_period(df: pd.DataFrame) -> str:
    if "date2" not in df.columns or len(df) < 2:
        return "PT1H"
    diffs_s: list[float] = []
    for _, grp in df.groupby("date", sort=False):
        ts = pd.to_datetime(grp["date2"]).sort_values().astype("int64") // 10**9
        d = np.diff(ts.to_numpy(dtype=np.int64))
        d = d[d > 0]
        if len(d):
            diffs_s.append(float(np.median(d)))
    if not diffs_s:
        return "PT1H"
    step_s = max(60, int(round(float(np.median(diffs_s)))))
    if step_s % 86400 == 0:
        return f"P{step_s // 86400}D"
    if step_s % 3600 == 0:
        return f"PT{step_s // 3600}H"
    return f"PT{max(1, step_s // 60)}M"


def _format_iso_utc(ts: pd.Timestamp) -> str:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Trajectory mapping implementations
# ---------------------------------------------------------------------------


def _traj_color_column(df: pd.DataFrame) -> str:
    structural = {"date", "date2", "lat", "lon", "hour.inc", "len", "theGroup"}
    candidates = [c for c in df.columns if c not in structural]
    for c in candidates:
        if pd.api.types.is_numeric_dtype(df[c]):
            return c
    if candidates:
        return candidates[0]
    return "date"


def _traj_group_cols(df: pd.DataFrame, val_col: str) -> list[str]:
    structural = {"date", "date2", "lat", "lon", "hour.inc", "len", "theGroup", val_col}
    extra_cats = [
        c for c in df.columns if c not in structural and not pd.api.types.is_numeric_dtype(df[c])
    ]
    if extra_cats and df.groupby("date")["hour.inc"].apply(lambda s: s.duplicated().any()).any():
        return ["date", *extra_cats]
    return ["date"]


def _trajplot_to_map(
    df: pd.DataFrame,
    *,
    tiles: str,
    animate: bool,
    zoom_start: int | None,
    backend: str,
    height_col: str | None,
) -> folium.Map | pdk.Deck:
    work = df.dropna(subset=["lat", "lon"]).copy()
    if len(work) == 0:
        raise ValueError("Trajectory DataFrame contains no valid coordinates.")

    work = work.sort_values(["date", "hour.inc"], kind="mergesort").reset_index(drop=True)
    val_col = _traj_color_column(work)
    group_cols = _traj_group_cols(work, val_col)

    is_datetime = pd.api.types.is_datetime64_any_dtype(work[val_col])
    is_numeric = pd.api.types.is_numeric_dtype(work[val_col]) and not is_datetime

    if is_numeric or is_datetime:
        pal100 = _palette_hex6("default", 100)
        if is_datetime:
            raw_num = pd.to_datetime(work[val_col]).astype("int64").to_numpy(dtype=np.float64)
        else:
            raw_num = work[val_col].to_numpy(dtype=np.float64)
        finite = raw_num[np.isfinite(raw_num)]
        vmin = float(np.min(finite)) if len(finite) else 0.0
        vmax = float(np.max(finite)) if len(finite) else 1.0
        span = vmax - vmin if vmax > vmin else 1.0

        def _val_to_hex(v: float) -> str:
            if not np.isfinite(v):
                return "#808080"
            idx = int(np.clip(round(((v - vmin) / span) * 99), 0, 99))
            return pal100[idx]

        col_map: dict[str, str] = {}
        levels: list[str] = []
    else:
        if isinstance(work[val_col].dtype, pd.CategoricalDtype):
            levels = [str(lv) for lv in work[val_col].cat.categories]
        else:
            levels = sorted(work[val_col].dropna().astype(str).unique().tolist())
        pal = _palette_hex6("default" if len(levels) > 9 else "Set1", max(1, len(levels)))
        col_map = {lv: pal[i] for i, lv in enumerate(levels)}
        vmin, vmax, span, pal100 = 0.0, 1.0, 1.0, pal

    c_lat, c_lon, zoom = _compute_center_zoom(work["lat"], work["lon"], zoom_start)

    if backend == "pydeck":
        use_3d = height_col is not None and height_col in work.columns and pd.api.types.is_numeric_dtype(work[height_col])
        if use_3d:
            work["_elev"] = _scale_elevations(work[height_col].to_numpy(dtype=np.float64), max_height_m=80_000.0)

        records: list[dict[str, Any]] = []
        for _, grp in work.groupby(group_cols, sort=False, observed=True):
            grp = grp.sort_values("hour.inc", kind="mergesort")
            if use_3d:
                path = [
                    [float(lo), float(la), float(el)]
                    for lo, la, el in zip(grp["lon"], grp["lat"], grp["_elev"])
                ]
            else:
                path = [[float(lo), float(la)] for lo, la in zip(grp["lon"], grp["lat"])]

            if is_datetime:
                v = float(pd.to_datetime(grp[val_col]).astype("int64").mean())
                hex_c = _val_to_hex(v)
                label_val = str(grp[val_col].iloc[0])
            elif is_numeric:
                v = float(np.nanmean(grp[val_col].to_numpy(dtype=np.float64)))
                hex_c = _val_to_hex(v)
                label_val = f"{v:.3g}"
            else:
                key = str(grp[val_col].iloc[0])
                hex_c = col_map.get(key, "#3288BD")
                label_val = key

            records.append(
                {
                    "path": path,
                    "color": _rgba_bytes(hex_c, alpha=215),
                    "date": str(grp["date"].iloc[0]),
                    "value": label_val,
                }
            )

        orig = work[work["hour.inc"] == 0][["lat", "lon"]].drop_duplicates()
        orig_records = [{"position": [float(r["lon"]), float(r["lat"])]} for _, r in orig.iterrows()]

        layers = [
            pdk.Layer(
                "PathLayer",
                data=records,
                get_path="path",
                get_color="color",
                width_scale=20,
                width_min_pixels=2,
                pickable=True,
            )
        ]
        if orig_records:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=orig_records,
                    get_position="position",
                    get_fill_color=[0, 0, 0, 255],
                    get_radius=12000,
                    radius_min_pixels=5,
                )
            )

        return pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=c_lat,
                longitude=c_lon,
                zoom=zoom,
                pitch=45 if use_3d else 0,
            ),
            map_provider="carto",
            map_style=_pydeck_map_style(tiles),
            tooltip={"text": f"Date: {{date}}\n{val_col}: {{value}}"},
        )

    # Folium backend
    m = folium.Map(location=[c_lat, c_lon], zoom_start=zoom, tiles=tiles)

    if animate:
        time_col = "date2" if "date2" in work.columns else "date"
        features: list[dict[str, Any]] = []
        for _, grp in work.groupby(group_cols, sort=False, observed=True):
            grp = grp.sort_values("hour.inc", kind="mergesort")
            coords = [[float(lo), float(la)] for lo, la in zip(grp["lon"], grp["lat"])]
            times = [_format_iso_utc(t) for t in pd.to_datetime(grp[time_col])]
            if len(coords) < 2:
                continue

            if is_datetime:
                v = float(pd.to_datetime(grp[val_col]).astype("int64").mean())
                hex_c = _val_to_hex(v)
                val_txt = str(grp[val_col].iloc[0])
            elif is_numeric:
                v = float(np.nanmean(grp[val_col].to_numpy(dtype=np.float64)))
                hex_c = _val_to_hex(v)
                val_txt = f"{v:.3g}"
            else:
                key = str(grp[val_col].iloc[0])
                hex_c = col_map.get(key, "#3288BD")
                val_txt = key

            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": {
                        "times": times,
                        "style": {"color": hex_c, "weight": 3, "opacity": 0.85},
                        "popup": (
                            f"<b>Arrival:</b> {html.escape(str(grp['date'].iloc[0]))}<br>"
                            f"<b>{html.escape(val_col)}:</b> {html.escape(val_txt)}"
                        ),
                    },
                }
            )

        TimestampedGeoJson(
            {"type": "FeatureCollection", "features": features},
            period=_infer_traj_period(work),
            add_last_point=True,
            auto_play=False,
            loop=True,
            max_speed=10,
            loop_button=True,
            time_slider_drag_update=True,
        ).add_to(m)
    else:
        cmap_obj = None
        if is_numeric:
            cmap_obj = bcm.LinearColormap(colors=pal100, vmin=vmin, vmax=vmax)

        for _, grp in work.groupby(group_cols, sort=False, observed=True):
            grp = grp.sort_values("hour.inc", kind="mergesort")
            coords = list(zip(grp["lat"].astype(float), grp["lon"].astype(float)))
            if len(coords) < 2:
                continue

            if is_numeric and grp[val_col].nunique(dropna=True) > 1 and cmap_obj is not None:
                vals_arr = grp[val_col].to_numpy(dtype=np.float64)
                folium.ColorLine(
                    positions=coords,
                    colors=vals_arr,
                    colormap=cmap_obj,
                    weight=3,
                    opacity=0.85,
                ).add_to(m)
            else:
                if is_datetime:
                    v = float(pd.to_datetime(grp[val_col]).astype("int64").mean())
                    hex_c = _val_to_hex(v)
                    val_txt = str(grp[val_col].iloc[0])
                elif is_numeric:
                    v = float(np.nanmean(grp[val_col].to_numpy(dtype=np.float64)))
                    hex_c = _val_to_hex(v)
                    val_txt = f"{v:.3g}"
                else:
                    key = str(grp[val_col].iloc[0])
                    hex_c = col_map.get(key, "#3288BD")
                    val_txt = key

                folium.PolyLine(
                    locations=coords,
                    color=hex_c,
                    weight=3,
                    opacity=0.82,
                    tooltip=f"{grp['date'].iloc[0]} | {val_col}: {val_txt}",
                    popup=(
                        f"<b>Arrival:</b> {html.escape(str(grp['date'].iloc[0]))}<br>"
                        f"<b>{html.escape(val_col)}:</b> {html.escape(val_txt)}<br>"
                        f"<b>Points:</b> {len(coords)}"
                    ),
                ).add_to(m)

    _add_receptor_markers_folium(m, work)

    if is_numeric:
        _add_continuous_colormap(m, pal100, vmin, vmax, caption=val_col)
    elif is_datetime:
        d_min = str(pd.to_datetime(work[val_col]).min())[:10]
        d_max = str(pd.to_datetime(work[val_col]).max())[:10]
        _add_html_legend(
            m,
            "Trajectory Date",
            [(d_min, pal100[0]), (d_max, pal100[-1])],
        )
    elif len(levels) > 1:
        _add_html_legend(m, val_col, [(lv, col_map[lv]) for lv in levels])

    return m


def _trajlevel_value_col(df: pd.DataFrame) -> str:
    structural = {"statistic", "percentile", "sigma", "combine", "xgrid", "ygrid", "count"}
    candidates = [c for c in df.columns if c not in structural]
    if not candidates:
        raise ValueError("Could not infer value column from `trajLevel` result.")
    return candidates[-1]


def _trajlevel_to_map(
    df: pd.DataFrame,
    *,
    tiles: str,
    zoom_start: int | None,
    backend: str,
    height_col: str | None,
) -> folium.Map | pdk.Deck:
    work = df.dropna(subset=["xgrid", "ygrid"]).copy()
    if len(work) == 0:
        raise ValueError("`trajLevel` DataFrame contains no grid cells.")

    val_col = _trajlevel_value_col(work)
    stat = str(work["statistic"].iloc[0]).lower() if "statistic" in work.columns else "frequency"

    xs_u = np.sort(work["xgrid"].unique().astype(np.float64))
    ys_u = np.sort(work["ygrid"].unique().astype(np.float64))
    dx = float(np.min(np.diff(xs_u))) if len(xs_u) > 1 else 1.0
    dy = float(np.min(np.diff(ys_u))) if len(ys_u) > 1 else dx

    is_discrete = isinstance(work[val_col].dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(work[val_col])
    if is_discrete:
        if isinstance(work[val_col].dtype, pd.CategoricalDtype):
            levels = [str(lv) for lv in work[val_col].cat.categories]
        else:
            levels = sorted(work[val_col].dropna().astype(str).unique().tolist())
        pal = _palette_hex6("default", max(1, len(levels)))
        col_map = {lv: pal[i] for i, lv in enumerate(levels)}
        vmin, vmax, span, pal100 = 0.0, 1.0, 1.0, pal
    else:
        vals = work[val_col].to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        vmin = float(np.min(finite)) if len(finite) else 0.0
        vmax = float(np.max(finite)) if len(finite) else 1.0
        span = vmax - vmin if vmax > vmin else 1.0
        pal100 = _palette_hex6("default", 100)
        col_map = {}
        levels = []

    def _row_color(v: Any) -> str:
        if pd.isna(v):
            return "#CCCCCC"
        if is_discrete:
            return col_map.get(str(v), "#CCCCCC")
        idx = int(np.clip(round(((float(v) - vmin) / span) * 99), 0, 99))
        return pal100[idx]

    c_lat, c_lon, zoom = _compute_center_zoom(work["ygrid"], work["xgrid"], zoom_start)

    if backend == "pydeck":
        if height_col is not None and height_col in work.columns and pd.api.types.is_numeric_dtype(work[height_col]):
            raw_elev = work[height_col].to_numpy(dtype=np.float64)
            elev_label = height_col
        elif not is_discrete:
            raw_elev = work[val_col].to_numpy(dtype=np.float64)
            elev_label = val_col
        elif "count" in work.columns:
            raw_elev = work["count"].to_numpy(dtype=np.float64)
            elev_label = "count"
        elif isinstance(work[val_col].dtype, pd.CategoricalDtype):
            raw_elev = (work[val_col].cat.codes + 1).to_numpy(dtype=np.float64)
            elev_label = val_col
        else:
            raw_elev = np.ones(len(work), dtype=np.float64)
            elev_label = val_col

        elev_m = _scale_elevations(raw_elev, max_height_m=150_000.0)
        cos_lat = max(0.2, math.cos(math.radians(c_lat)))
        radius_m = float(min(dx * cos_lat, dy) * 111_320.0 * 0.45)

        records = []
        for idx_r, (_, row) in enumerate(work.iterrows()):
            val = row[val_col]
            hex_c = _row_color(val)
            records.append(
                {
                    "position": [float(row["xgrid"]), float(row["ygrid"])],
                    "color": _rgba_bytes(hex_c, alpha=210),
                    "elevation": float(elev_m[idx_r]),
                    "value": f"{val:.3g}" if isinstance(val, (int, float, np.number)) else str(val),
                    "elev_val": f"{raw_elev[idx_r]:.3g}",
                }
            )

        layer = pdk.Layer(
            "ColumnLayer",
            data=records,
            get_position="position",
            get_elevation="elevation",
            get_fill_color="color",
            radius=radius_m,
            elevation_scale=1,
            extruded=True,
            pickable=True,
            auto_highlight=True,
        )
        return pdk.Deck(
            layers=[layer],
            initial_view_state=pdk.ViewState(
                latitude=c_lat,
                longitude=c_lon,
                zoom=zoom,
                pitch=45,
            ),
            map_provider="carto",
            map_style=_pydeck_map_style(tiles),
            tooltip={"text": f"{stat.upper()} ({val_col}): {{value}}\n{elev_label}: {{elev_val}}"},
        )

    # Folium backend
    m = folium.Map(location=[c_lat, c_lon], zoom_start=zoom, tiles=tiles)
    structural = {"statistic", "percentile", "sigma", "combine", "xgrid", "ygrid", "count", val_col}
    type_cols = [c for c in work.columns if c not in structural]

    def _add_cells(target: Any, sub_df: pd.DataFrame) -> None:
        hx = dx / 2.0
        hy = dy / 2.0
        for _, row in sub_df.iterrows():
            val = row[val_col]
            if pd.isna(val):
                continue
            xc = float(row["xgrid"])
            yc = float(row["ygrid"])
            hex_c = _row_color(val)
            val_txt = f"{val:.3g}" if isinstance(val, (int, float, np.number)) else str(val)
            cnt_html = f"<br><b>Count:</b> {int(row['count'])}" if "count" in sub_df.columns and pd.notna(row["count"]) else ""
            folium.Rectangle(
                bounds=[[yc - hy, xc - hx], [yc + hy, xc + hx]],
                color=hex_c,
                weight=0.5,
                opacity=0.8,
                fill=True,
                fill_color=hex_c,
                fill_opacity=0.68,
                tooltip=f"{stat.upper()} ({val_col}): {val_txt}",
                popup=(
                    f"<b>Statistic:</b> {html.escape(stat.upper())}<br>"
                    f"<b>{html.escape(val_col)}:</b> {html.escape(val_txt)}"
                    f"{cnt_html}<br>"
                    f"<b>Center:</b> ({yc:.2f}, {xc:.2f})"
                ),
            ).add_to(target)

    if type_cols:
        for i_grp, (keys, sub_df) in enumerate(work.groupby(type_cols, sort=False, observed=True)):
            label = ", ".join(str(k) for k in keys) if isinstance(keys, tuple) else str(keys)
            fg = folium.FeatureGroup(name=label, show=(i_grp == 0)).add_to(m)
            _add_cells(fg, sub_df)
        folium.LayerControl(collapsed=False).add_to(m)
    else:
        _add_cells(m, work)

    if is_discrete:
        _add_html_legend(m, f"{stat.upper()} ({val_col})", [(lv, col_map[lv]) for lv in levels])
    else:
        _add_continuous_colormap(m, pal100, vmin, vmax, caption=f"{stat.upper()} — {val_col}")

    return m


def _trajcluster_to_map(
    result: OpenairResult,
    *,
    tiles: str,
    zoom_start: int | None,
    backend: str,
) -> folium.Map | pdk.Deck:
    if not isinstance(result.data, dict) or "results" not in result.data:
        raise ValueError("`trajCluster` result must contain `data['results']`.")

    res_df = result.data["results"].dropna(subset=["lat", "lon"]).copy()
    if len(res_df) == 0:
        raise ValueError("`trajCluster` results contain no valid coordinates.")

    clusters = sorted(res_df["cluster"].dropna().astype(str).unique().tolist())
    pal_scheme = "Set1" if len(clusters) <= 9 else "hue"
    pal = _palette_hex6(pal_scheme, max(1, len(clusters)))
    col_map = {cl: pal[i] for i, cl in enumerate(clusters)}

    structural = {"cluster", "hour.inc", "lat", "lon", "date", "n", "freq"}
    type_cols = [c for c in res_df.columns if c not in structural]
    end_group = ["cluster"] + type_cols

    ordered = res_df.sort_values(end_group + ["hour.inc"], kind="mergesort")
    line_ends = ordered.groupby(end_group, observed=True, as_index=False).first()
    if len(line_ends[["lon", "lat"]].drop_duplicates()) <= 1 and len(ordered) > len(line_ends):
        line_ends = ordered.groupby(end_group, observed=True, as_index=False).last()

    c_lat, c_lon, zoom = _compute_center_zoom(res_df["lat"], res_df["lon"], zoom_start)

    if backend == "pydeck":
        path_records = []
        for keys, grp in res_df.groupby(end_group, sort=False, observed=True):
            grp = grp.sort_values("hour.inc", kind="mergesort")
            cl = str(grp["cluster"].iloc[0])
            freq = float(grp["freq"].iloc[0]) if "freq" in grp.columns else 0.0
            path_records.append(
                {
                    "path": [[float(lo), float(la)] for lo, la in zip(grp["lon"], grp["lat"])],
                    "color": _rgba_bytes(col_map.get(cl, "#E41A1C"), alpha=230),
                    "cluster": cl,
                    "freq": f"{freq:.1f}%",
                }
            )

        label_records = [
            {
                "position": [float(r["lon"]), float(r["lat"])],
                "text": f"{r['cluster']} ({float(r['freq']):.1f}%)" if "freq" in line_ends.columns else str(r["cluster"]),
            }
            for _, r in line_ends.iterrows()
        ]
        orig = res_df[res_df["hour.inc"] == 0][["lat", "lon"]].drop_duplicates()
        orig_records = [{"position": [float(r["lon"]), float(r["lat"])]} for _, r in orig.iterrows()]

        layers = [
            pdk.Layer(
                "PathLayer",
                data=path_records,
                get_path="path",
                get_color="color",
                width_scale=20,
                width_min_pixels=3,
                pickable=True,
            ),
            pdk.Layer(
                "TextLayer",
                data=label_records,
                get_position="position",
                get_text="text",
                get_size=14,
                get_color=[20, 20, 20, 255],
                get_alignment_baseline="'bottom'",
            ),
        ]
        if orig_records:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=orig_records,
                    get_position="position",
                    get_fill_color=[0, 0, 0, 255],
                    get_radius=12000,
                    radius_min_pixels=5,
                )
            )

        return pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(latitude=c_lat, longitude=c_lon, zoom=zoom, pitch=0),
            map_provider="carto",
            map_style=_pydeck_map_style(tiles),
            tooltip={"text": "Cluster {cluster} ({freq})"},
        )

    # Folium backend
    m = folium.Map(location=[c_lat, c_lon], zoom_start=zoom, tiles=tiles)

    def _add_cluster_group(target: Any, sub_df: pd.DataFrame, ends_df: pd.DataFrame) -> None:
        for _, grp in sub_df.groupby("cluster", sort=True, observed=True):
            grp = grp.sort_values("hour.inc", kind="mergesort")
            cl = str(grp["cluster"].iloc[0])
            freq = float(grp["freq"].iloc[0]) if "freq" in grp.columns else 0.0
            n_pts = int(grp["n"].iloc[0]) if "n" in grp.columns else len(grp)
            hex_c = col_map.get(cl, "#E41A1C")
            coords = list(zip(grp["lat"].astype(float), grp["lon"].astype(float)))
            if len(coords) >= 2:
                folium.PolyLine(
                    locations=coords,
                    color=hex_c,
                    weight=4,
                    opacity=0.9,
                    tooltip=f"{cl} ({freq:.1f}%)",
                    popup=f"<b>Cluster {html.escape(cl)}</b><br>Frequency: {freq:.1f}%<br>Points: {n_pts}",
                ).add_to(target)

        for _, row in ends_df.iterrows():
            cl = str(row["cluster"])
            freq = float(row["freq"]) if "freq" in ends_df.columns else 0.0
            hex_c = col_map.get(cl, "#E41A1C")
            label_html = (
                f"<div style='background:rgba(255,255,255,0.88);border:1px solid {hex_c};"
                f"border-radius:4px;padding:1px 4px;font-size:11px;font-weight:600;"
                f"color:#111;white-space:nowrap;'>{html.escape(cl)} ({freq:.1f}%)</div>"
            )
            folium.Marker(
                location=[float(row["lat"]), float(row["lon"])],
                icon=folium.DivIcon(html=label_html, icon_anchor=(20, 10)),
            ).add_to(target)

    if type_cols:
        for i_grp, (keys, sub_df) in enumerate(res_df.groupby(type_cols, sort=False, observed=True)):
            label = ", ".join(str(k) for k in keys) if isinstance(keys, tuple) else str(keys)
            mask = pd.Series(True, index=line_ends.index)
            k_tuple = keys if isinstance(keys, tuple) else (keys,)
            for tc, kv in zip(type_cols, k_tuple):
                mask &= line_ends[tc].astype(str) == str(kv)
            fg = folium.FeatureGroup(name=label, show=(i_grp == 0)).add_to(m)
            _add_cluster_group(fg, sub_df, line_ends[mask])
        folium.LayerControl(collapsed=False).add_to(m)
    else:
        _add_cluster_group(m, res_df, line_ends)

    _add_receptor_markers_folium(m, res_df)

    freq_map: dict[str, str] = {}
    for cl in clusters:
        sub_c = res_df[res_df["cluster"].astype(str) == cl]
        if "freq" in sub_c.columns and len(sub_c) > 0:
            freq_map[cl] = f"{cl} ({float(sub_c['freq'].iloc[0]):.1f}%)"
        else:
            freq_map[cl] = cl
    _add_html_legend(m, "Trajectory Clusters", [(freq_map[cl], col_map[cl]) for cl in clusters])
    return m


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def to_map(
    result: OpenairResult,
    *,
    tiles: str = "CartoDB positron",
    animate: bool = False,
    zoom_start: int | None = None,
    backend: str = "folium",
    height_col: str | None = None,
) -> folium.Map | pdk.Deck:
    """Convert a trajectory ``OpenairResult`` into an interactive Folium or PyDeck map.

    Supports results produced by :func:`trajPlot`, :func:`trajLevel`, and
    :func:`trajCluster`.
    """
    if not isinstance(result, OpenairResult):
        raise TypeError(f"`result` must be an OpenairResult, got {type(result).__name__}.")

    b = _normalize_backend(backend)
    kind = _detect_result_kind(result)

    if kind == "trajplot":
        return _trajplot_to_map(
            result.data,
            tiles=tiles,
            animate=animate,
            zoom_start=zoom_start,
            backend=b,
            height_col=height_col,
        )
    if kind == "trajlevel":
        return _trajlevel_to_map(
            result.data,
            tiles=tiles,
            zoom_start=zoom_start,
            backend=b,
            height_col=height_col,
        )
    return _trajcluster_to_map(
        result,
        tiles=tiles,
        zoom_start=zoom_start,
        backend=b,
    )


def trajMap(
    mydata: pd.DataFrame,
    pollutant: str | None = None,
    kind: str = "trajPlot",
    animate: bool = True,
    backend: str = "folium",
    **kwargs: Any,
) -> folium.Map | pdk.Deck:
    """Compute a trajectory analysis and render it as an interactive geospatial map.

    Parameters
    ----------
    mydata : pd.DataFrame
        HYSPLIT trajectory DataFrame containing ``date``, ``date2``, ``hour.inc``,
        ``lat``, and ``lon``.
    pollutant : str, optional
        Pollutant or variable name used for colouring/gridding.
    kind : {'trajPlot', 'trajLevel', 'trajCluster'}
        Trajectory computation to perform before mapping.
    animate : bool, default True
        When ``kind='trajPlot'`` and ``backend='folium'``, animate arrival
        trajectories with ``TimestampedGeoJson``.
    backend : {'folium', 'pydeck'}, default 'folium'
        Interactive mapping backend.
    **kwargs
        Additional keyword arguments forwarded to :func:`to_map` (``tiles``,
        ``zoom_start``, ``height_col``) or the underlying trajectory function.
    """
    kw = dict(kwargs)
    tiles = kw.pop("tiles", "CartoDB positron")
    zoom_start = kw.pop("zoom_start", None)
    height_col = kw.pop("height_col", None)
    kw["plot"] = False

    kind_norm = str(kind).strip().lower()
    if kind_norm == "trajplot":
        res = trajPlot(mydata, pollutant=pollutant, **kw)
    elif kind_norm == "trajlevel":
        res = trajLevel(mydata, pollutant=pollutant or "height", **kw)
    elif kind_norm == "trajcluster":
        res = trajCluster(mydata, **kw)
    else:
        raise ValueError(
            f"`kind` must be 'trajPlot', 'trajLevel', or 'trajCluster', got {kind!r}."
        )

    try:
        return to_map(
            res,
            tiles=tiles,
            animate=animate,
            zoom_start=zoom_start,
            backend=backend,
            height_col=height_col,
        )
    finally:
        res.close()


def metaMap(
    meta_df: pd.DataFrame,
    *,
    colour_by: str | None = "site_type",
    tiles: str = "CartoDB positron",
    cluster_markers: bool = True,
    zoom_start: int = 6,
) -> folium.Map:
    """Render an interactive Leaflet map of monitoring sites from ``importMeta()``."""
    if not isinstance(meta_df, pd.DataFrame):
        raise TypeError("`meta_df` must be a pandas DataFrame.")

    lat_col = "latitude" if "latitude" in meta_df.columns else ("lat" if "lat" in meta_df.columns else None)
    lon_col = "longitude" if "longitude" in meta_df.columns else ("lon" if "lon" in meta_df.columns else None)
    if lat_col is None or lon_col is None:
        raise KeyError("`meta_df` must contain 'latitude'/'longitude' (or 'lat'/'lon') columns.")

    work = meta_df.dropna(subset=[lat_col, lon_col]).copy()
    if len(work) == 0:
        raise ValueError("No valid site coordinates found in `meta_df`.")

    c_lat, c_lon, zoom = _compute_center_zoom(work[lat_col], work[lon_col], zoom_start=zoom_start)
    m = folium.Map(location=[c_lat, c_lon], zoom_start=zoom, tiles=tiles)

    has_colour = colour_by is not None and colour_by in work.columns
    is_num_col = bool(has_colour and pd.api.types.is_numeric_dtype(work[colour_by]))

    if has_colour and is_num_col:
        vals = work[colour_by].to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        vmin = float(np.min(finite)) if len(finite) else 0.0
        vmax = float(np.max(finite)) if len(finite) else 1.0
        span = vmax - vmin if vmax > vmin else 1.0
        pal100 = _palette_hex6("default", 100)

        def _site_col(v: Any) -> str:
            if pd.isna(v) or not np.isfinite(float(v)):
                return "#808080"
            return pal100[int(np.clip(round(((float(v) - vmin) / span) * 99), 0, 99))]

        col_map: dict[str, str] = {}
        levels: list[str] = []
    elif has_colour:
        series_str = work[colour_by].fillna("Unknown").astype(str)
        levels = sorted(series_str.unique().tolist())
        pal_scheme = "Set1" if len(levels) <= 9 else "hue"
        pal = _palette_hex6(pal_scheme, max(1, len(levels)))
        col_map = {lv: pal[i] for i, lv in enumerate(levels)}

        def _site_col(v: Any) -> str:
            key = "Unknown" if pd.isna(v) else str(v)
            return col_map.get(key, "#3288BD")
    else:
        col_map = {}
        levels = []

        def _site_col(v: Any) -> str:
            return "#3288BD"

    container: Any = MarkerCluster(name="Monitoring Sites").add_to(m) if cluster_markers else m

    popup_fields = [
        c for c in ("site", "code", "source", "site_type", "variable", "distance_km", "start_date", "end_date")
        if c in work.columns
    ]

    for _, row in work.iterrows():
        lat_v = float(row[lat_col])
        lon_v = float(row[lon_col])
        hex_c = _site_col(row[colour_by]) if has_colour else "#3288BD"
        site_name = str(row["site"]) if "site" in work.columns and pd.notna(row["site"]) else (
            str(row["code"]) if "code" in work.columns and pd.notna(row["code"]) else "Site"
        )

        rows_html = []
        for fld in popup_fields:
            val = row[fld]
            if pd.notna(val):
                fmt_val = f"{float(val):.2f}" if fld == "distance_km" else str(val)
                rows_html.append(
                    f"<tr><th style='text-align:left;padding:2px 6px;'>{html.escape(fld)}</th>"
                    f"<td style='padding:2px 6px;'>{html.escape(fmt_val)}</td></tr>"
                )
        rows_html.append(
            f"<tr><th style='text-align:left;padding:2px 6px;'>coords</th>"
            f"<td style='padding:2px 6px;'>{lat_v:.4f}, {lon_v:.4f}</td></tr>"
        )
        popup_html = (
            f"<div style='font-family:sans-serif;font-size:12px;'>"
            f"<div style='font-weight:600;margin-bottom:4px;'>{html.escape(site_name)}</div>"
            f"<table style='border-collapse:collapse;'>{''.join(rows_html)}</table></div>"
        )

        folium.CircleMarker(
            location=[lat_v, lon_v],
            radius=7,
            color="#222222",
            weight=1.2,
            fill=True,
            fill_color=hex_c,
            fill_opacity=0.88,
            tooltip=site_name,
            popup=folium.Popup(popup_html, max_width=320),
        ).add_to(container)

    if has_colour and is_num_col:
        _add_continuous_colormap(m, pal100, vmin, vmax, caption=colour_by)
    elif has_colour and len(levels) > 0:
        _add_html_legend(m, colour_by, [(lv, col_map[lv]) for lv in levels])

    return m


def _render_polar_marker_b64(
    sub_df: pd.DataFrame,
    *,
    kind_norm: str,
    pollutant: str,
    icon_size: int,
    plot_kwargs: dict[str, Any],
) -> str:
    kw = dict(plot_kwargs)
    kw.setdefault("key_position", "none")
    kw.setdefault("annotate", False)
    kw["plot"] = False

    if kind_norm == "polarplot":
        res = polarPlot(sub_df, pollutant=pollutant, **kw)
    elif kind_norm == "windrose":
        res = windRose(sub_df, **kw)
    else:
        res = pollutionRose(sub_df, pollutant=pollutant, **kw)

    fig = res.plot
    try:
        fig.patch.set_alpha(0.0)
        for ax in fig.get_axes():
            ax.patch.set_alpha(0.0)
            ax.set_yticklabels([])
            ax.grid(alpha=0.25, linewidth=0.5)
        buf = io.BytesIO()
        fig.savefig(
            buf,
            format="png",
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.02,
            dpi=max(80, int(icon_size)),
        )
        return base64.b64encode(buf.getvalue()).decode("ascii")
    finally:
        res.close()


def _station_popup_html(
    site_row: pd.Series,
    sub_df: pd.DataFrame,
    *,
    station_label: str,
    pollutant: str,
    lat_v: float,
    lon_v: float,
) -> str:
    meta_rows = []
    for fld in ("site", "code", "site_type", "source"):
        if fld in site_row.index and pd.notna(site_row[fld]):
            meta_rows.append(
                f"<tr><th style='text-align:left;padding:2px 6px;'>{html.escape(fld)}</th>"
                f"<td style='padding:2px 6px;'>{html.escape(str(site_row[fld]))}</td></tr>"
            )
    meta_rows.append(
        f"<tr><th style='text-align:left;padding:2px 6px;'>coords</th>"
        f"<td style='padding:2px 6px;'>{lat_v:.4f}, {lon_v:.4f}</td></tr>"
    )

    stat_rows = [
        f"<tr><th style='text-align:left;padding:2px 6px;'>n</th>"
        f"<td style='padding:2px 6px;'>{len(sub_df)}</td></tr>"
    ]
    if pollutant in sub_df.columns:
        vals = pd.to_numeric(sub_df[pollutant], errors="coerce").dropna()
        if len(vals) > 0:
            stat_rows.extend(
                [
                    f"<tr><th style='text-align:left;padding:2px 6px;'>{html.escape(pollutant)} mean</th>"
                    f"<td style='padding:2px 6px;'>{float(vals.mean()):.2f}</td></tr>",
                    f"<tr><th style='text-align:left;padding:2px 6px;'>{html.escape(pollutant)} median</th>"
                    f"<td style='padding:2px 6px;'>{float(vals.median()):.2f}</td></tr>",
                    f"<tr><th style='text-align:left;padding:2px 6px;'>{html.escape(pollutant)} max</th>"
                    f"<td style='padding:2px 6px;'>{float(vals.max()):.2f}</td></tr>",
                ]
            )
    if "ws" in sub_df.columns:
        ws_vals = pd.to_numeric(sub_df["ws"], errors="coerce").dropna()
        if len(ws_vals) > 0:
            stat_rows.append(
                f"<tr><th style='text-align:left;padding:2px 6px;'>ws mean</th>"
                f"<td style='padding:2px 6px;'>{float(ws_vals.mean()):.2f} m/s</td></tr>"
            )

    return (
        "<div style='font-family:sans-serif;font-size:12px;'>"
        f"<div style='font-weight:600;margin-bottom:4px;'>{html.escape(station_label)}</div>"
        f"<table style='border-collapse:collapse;'>{''.join(meta_rows + stat_rows)}</table></div>"
    )


def polarMap(
    mydata: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    pollutant: str = "nox",
    kind: str = "polarPlot",
    site_col: str = "site",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    icon_size: int = 120,
    tiles: str = "CartoDB positron",
    **plot_kwargs: Any,
) -> folium.Map:
    """Place miniature ``polarPlot`` / ``windRose`` markers at monitoring sites on a Folium map."""
    kind_norm = str(kind).strip().lower()
    if kind_norm not in ("polarplot", "windrose", "pollutionrose"):
        raise ValueError(
            f"`kind` must be 'polarPlot', 'windRose', or 'pollutionRose', got {kind!r}."
        )

    if lat_col not in meta.columns or lon_col not in meta.columns:
        raise KeyError(f"`meta` must contain {lat_col!r} and {lon_col!r} columns.")

    dedup_cols = [c for c in (site_col, lat_col, lon_col) if c in meta.columns]
    meta_clean = meta.dropna(subset=[lat_col, lon_col]).drop_duplicates(subset=dedup_cols).reset_index(drop=True)
    if len(meta_clean) == 0:
        raise ValueError("`meta` contains no stations with valid coordinates.")

    matched: list[tuple[pd.Series, pd.DataFrame, str]] = []
    if site_col in mydata.columns and site_col in meta_clean.columns:
        for _, row in meta_clean.iterrows():
            s_val = row[site_col]
            sub = mydata[mydata[site_col] == s_val]
            if len(sub) > 0:
                matched.append((row, sub, str(s_val)))
    elif "code" in mydata.columns and "code" in meta_clean.columns:
        for _, row in meta_clean.iterrows():
            c_val = row["code"]
            sub = mydata[mydata["code"] == c_val]
            if len(sub) > 0:
                label = str(row[site_col]) if site_col in meta_clean.columns and pd.notna(row[site_col]) else str(c_val)
                matched.append((row, sub, label))
    elif len(meta_clean) == 1:
        row = meta_clean.iloc[0]
        label = str(row[site_col]) if site_col in meta_clean.columns and pd.notna(row[site_col]) else "Station"
        if len(mydata) > 0:
            matched.append((row, mydata, label))
    else:
        raise KeyError(
            f"Column {site_col!r} not found in `mydata` for matching multiple stations in `meta`."
        )

    if not matched:
        raise ValueError("No matching stations with observations found between `mydata` and `meta`.")

    lats = [float(r[lat_col]) for r, _, _ in matched]
    lons = [float(r[lon_col]) for r, _, _ in matched]
    c_lat, c_lon, zoom = _compute_center_zoom(lats, lons)
    m = folium.Map(location=[c_lat, c_lon], zoom_start=zoom, tiles=tiles)

    px = int(icon_size)
    for row, sub_df, label in matched:
        lat_v = float(row[lat_col])
        lon_v = float(row[lon_col])
        b64 = _render_polar_marker_b64(
            sub_df,
            kind_norm=kind_norm,
            pollutant=pollutant,
            icon_size=px,
            plot_kwargs=plot_kwargs,
        )
        icon = folium.DivIcon(
            icon_size=(px, px),
            icon_anchor=(px // 2, px // 2),
            html=(
                f"<div style='width:{px}px;height:{px}px;'>"
                f"<img src='data:image/png;base64,{b64}' "
                "style='width:100%;height:100%;display:block;'/></div>"
            ),
        )
        popup_html = _station_popup_html(
            row,
            sub_df,
            station_label=label,
            pollutant=pollutant,
            lat_v=lat_v,
            lon_v=lon_v,
        )
        folium.Marker(
            location=[lat_v, lon_v],
            icon=icon,
            tooltip=label,
            popup=folium.Popup(popup_html, max_width=320),
        ).add_to(m)

    return m


__all__ = ["to_map", "trajMap", "metaMap", "polarMap"]
