"""Interactive HTML/Jupyter/Marimo explorer for ``pyTopenair`` datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
import html as html_lib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pytopenair.core.colors import openColours
from pytopenair.data import load_mydata

_PLOT_KINDS: tuple[str, ...] = (
    "timePlot",
    "windRose",
    "polarPlot",
    "scatterPlot",
    "calendarPlot",
    "timeVariation",
)
_TYPE_OPTIONS: tuple[str, ...] = ("default", "season", "weekday", "hour")
_AVG_TIMES: tuple[str, ...] = ("hour", "day", "week", "month")


def _hex_to_css(hex_col: str) -> str:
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


def _get_plotly_cdn_tag() -> str:
    snippet = go.Figure().to_html(include_plotlyjs="cdn", full_html=False)
    for line in snippet.splitlines():
        if "cdn.plot.ly" in line and "<script" in line:
            return line.strip()
    return '<script charset="utf-8" src="https://cdn.plot.ly/plotly-latest.min.js"></script>'


def _series_to_compact_list(series: pd.Series, decimals: int = 3) -> list[float | None]:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    rounded = np.round(arr, decimals)
    finite = np.isfinite(rounded)
    return [float(v) if ok else None for v, ok in zip(rounded.tolist(), finite.tolist())]


def _build_explorer_payload(
    mydata: pd.DataFrame,
    *,
    default_pollutant: str,
    default_plot: str,
    max_rows: int,
) -> tuple[dict[str, Any], list[str], str, dict[str, Any]]:
    if not isinstance(mydata, pd.DataFrame):
        raise TypeError("`mydata` must be a pandas DataFrame.")
    if mydata.empty:
        raise ValueError("`mydata` is empty; cannot launch explorer.")
    if "date" not in mydata.columns:
        raise KeyError("`mydata` must contain a `'date'` column.")
    if default_plot not in _PLOT_KINDS:
        raise ValueError(f"`default_plot` must be one of {_PLOT_KINDS}, got {default_plot!r}.")
    if max_rows <= 0:
        raise ValueError("`max_rows` must be a positive integer.")

    df = mydata.copy()
    dates = pd.to_datetime(df["date"], errors="coerce", utc=True)
    valid_date = dates.notna()
    if not valid_date.any():
        raise ValueError("`mydata['date']` contains no valid timestamps.")
    df = df.loc[valid_date].copy()
    df["date"] = dates.loc[valid_date]
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    numeric_cols: list[str] = []
    for col in df.columns:
        if col == "date":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].notna().any():
                numeric_cols.append(col)
        else:
            coerced = pd.to_numeric(df[col], errors="coerce")
            if coerced.notna().any():
                df[col] = coerced
                numeric_cols.append(col)

    if not numeric_cols:
        raise ValueError("`mydata` contains no numeric pollutant or meteorological columns.")

    pollutants = [c for c in numeric_cols if c not in ("ws", "wd")]
    if not pollutants:
        pollutants = list(numeric_cols)

    if default_pollutant in df.columns and default_pollutant in numeric_cols:
        resolved_pol = default_pollutant
    elif default_pollutant != "nox":
        raise KeyError(f"Requested `default_pollutant` {default_pollutant!r} not found as a numeric column.")
    else:
        resolved_pol = pollutants[0]

    if resolved_pol not in pollutants:
        pollutants.insert(0, resolved_pol)

    n_orig = len(df)
    if n_orig > max_rows:
        idx = np.linspace(0, n_orig - 1, max_rows, dtype=int)
        df = df.iloc[idx].reset_index(drop=True)

    series_dict: dict[str, list[float | None]] = {
        col: _series_to_compact_list(df[col]) for col in numeric_cols
    }

    iso_dates = df["date"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()

    turbo_cols = openColours("turbo", n=32)
    viridis_cols = openColours("viridis", n=32)
    default_cols = openColours("default", n=10)
    wind_cols = openColours("default", n=6)

    payload: dict[str, Any] = {
        "dates": iso_dates,
        "pollutants": pollutants,
        "numeric_cols": numeric_cols,
        "series": series_dict,
        "defaults": {
            "pollutant": resolved_pol,
            "plot_kind": default_plot,
            "type": "default",
            "avg_time": "day",
        },
        "palettes": {
            "default": [_hex_to_css(c) for c in default_cols],
            "wind": [_hex_to_css(c) for c in wind_cols],
            "turbo": [[i / 31.0, _hex_to_css(c)] for i, c in enumerate(turbo_cols)],
            "viridis": [[i / 31.0, _hex_to_css(c)] for i, c in enumerate(viridis_cols)],
        },
        "meta": {
            "n_rows_original": int(n_orig),
            "n_rows_embedded": int(len(df)),
            "has_wind": ("ws" in series_dict and "wd" in series_dict),
            "start_date": iso_dates[0],
            "end_date": iso_dates[-1],
        },
    }

    summary_stats = {
        "n_rows_original": int(n_orig),
        "n_rows_embedded": int(len(df)),
        "start_date": iso_dates[0][:10],
        "end_date": iso_dates[-1][:10],
        "pollutants": pollutants,
    }
    return payload, pollutants, resolved_pol, summary_stats


_DASHBOARD_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title_esc}</title>
  {plotly_cdn_tag}
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 20px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    .container {{
      max-width: 1280px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .header {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .header h1 {{
      margin: 0;
      font-size: 1.25rem;
      font-weight: 650;
    }}
    .meta-badges {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .badge {{
      background: #f1f5f9;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 4px 10px;
    }}
    .controls {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 20px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
    }}
    .control-group {{
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .control-group label {{
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .control-group select {{
      appearance: none;
      padding: 8px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #ffffff;
      color: var(--text);
      font-size: 0.92rem;
      cursor: pointer;
    }}
    .control-group select:focus {{
      outline: 2px solid var(--accent);
      outline-offset: 1px;
    }}
    .chart-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      min-height: 560px;
    }}
    #explorer-chart {{
      width: 100%;
      height: 540px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>{title_esc}</h1>
      </div>
      <div class="meta-badges" id="meta-badges"></div>
    </div>
    <div class="controls">
      <div class="control-group">
        <label for="sel-pollutant">Pollutant</label>
        <select id="sel-pollutant"></select>
      </div>
      <div class="control-group">
        <label for="sel-plot-kind">Plot Kind</label>
        <select id="sel-plot-kind"></select>
      </div>
      <div class="control-group">
        <label for="sel-type">Conditioning (type)</label>
        <select id="sel-type"></select>
      </div>
      <div class="control-group">
        <label for="sel-avg-time">Averaging (avg_time)</label>
        <select id="sel-avg-time"></select>
      </div>
    </div>
    <div class="chart-card">
      <div id="explorer-chart"></div>
    </div>
  </div>
  <script id="pytopenair-data" type="application/json">{json_payload}</script>
  <script>
    (function() {{
      const payload = JSON.parse(document.getElementById("pytopenair-data").textContent);
      const PLOT_KINDS = ["timePlot", "windRose", "polarPlot", "scatterPlot", "calendarPlot", "timeVariation"];
      const TYPES = ["default", "season", "weekday", "hour"];
      const AVG_TIMES = ["hour", "day", "week", "month"];
      const WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
      const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
      const SEASONS = ["winter", "spring", "summer", "autumn"];

      const selPol = document.getElementById("sel-pollutant");
      const selKind = document.getElementById("sel-plot-kind");
      const selType = document.getElementById("sel-type");
      const selAvg = document.getElementById("sel-avg-time");
      const badges = document.getElementById("meta-badges");
      const chartDiv = document.getElementById("explorer-chart");

      function populateSelect(el, options, value) {{
        el.innerHTML = "";
        options.forEach(opt => {{
          const o = document.createElement("option");
          o.value = opt;
          o.textContent = opt;
          if (opt === value) o.selected = true;
          el.appendChild(o);
        }});
      }}

      populateSelect(selPol, payload.pollutants, payload.defaults.pollutant);
      populateSelect(selKind, PLOT_KINDS, payload.defaults.plot_kind);
      populateSelect(selType, TYPES, payload.defaults.type);
      populateSelect(selAvg, AVG_TIMES, payload.defaults.avg_time);

      badges.innerHTML = [
        `<span class="badge">Rows: ${{payload.meta.n_rows_embedded.toLocaleString()}}${{payload.meta.n_rows_original > payload.meta.n_rows_embedded ? " / " + payload.meta.n_rows_original.toLocaleString() : ""}}</span>`,
        `<span class="badge">Range: ${{payload.meta.start_date.slice(0, 10)}} to ${{payload.meta.end_date.slice(0, 10)}}</span>`,
        `<span class="badge">Pollutants: ${{payload.pollutants.length}}</span>`
      ].join("");

      function isoWeekKey(d) {{
        const tmp = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()));
        const dayNum = tmp.getUTCDay() || 7;
        tmp.setUTCDate(tmp.getUTCDate() + 4 - dayNum);
        const yearStart = new Date(Date.UTC(tmp.getUTCFullYear(), 0, 1));
        const wk = Math.ceil((((tmp - yearStart) / 86400000) + 1) / 7);
        return `${{tmp.getUTCFullYear()}}-W${{String(wk).padStart(2, "0")}}`;
      }}

      function seasonOfMonth(m) {{
        if (m === 11 || m <= 1) return "winter";
        if (m <= 4) return "spring";
        if (m <= 7) return "summer";
        return "autumn";
      }}

      const rows = payload.dates.map((iso, i) => {{
        const d = new Date(iso);
        const y = d.getUTCFullYear();
        const m = d.getUTCMonth();
        const day = d.getUTCDate();
        const hr = d.getUTCHours();
        const wdIdx = (d.getUTCDay() + 6) % 7;
        const mm = String(m + 1).padStart(2, "0");
        const dd = String(day).padStart(2, "0");
        const hh = String(hr).padStart(2, "0");
        return {{
          i,
          iso,
          d,
          year: y,
          month: m,
          day,
          hour: hr,
          weekday: WEEKDAYS[wdIdx],
          season: seasonOfMonth(m),
          hourLabel: `${{hh}}:00`,
          bucketHour: `${{y}}-${{mm}}-${{dd}}T${{hh}}:00:00Z`,
          bucketDay: `${{y}}-${{mm}}-${{dd}}`,
          bucketWeek: isoWeekKey(d),
          bucketMonth: `${{y}}-${{mm}}-01`
        }};
      }});

      function getPanelKey(row, typeVal) {{
        if (typeVal === "season") return row.season;
        if (typeVal === "weekday") return row.weekday;
        if (typeVal === "hour") return row.hourLabel;
        return "all";
      }}

      function getPanelOrder(typeVal) {{
        if (typeVal === "season") return SEASONS;
        if (typeVal === "weekday") return WEEKDAYS;
        if (typeVal === "hour") return Array.from({{length: 24}}, (_, h) => `${{String(h).padStart(2, "0")}}:00`);
        return ["all"];
      }}

      function getBucketKey(row, avgTime) {{
        if (avgTime === "hour") return row.bucketHour;
        if (avgTime === "day") return row.bucketDay;
        if (avgTime === "week") return row.bucketWeek;
        return row.bucketMonth;
      }}

      function aggregate(pol, xPol, avgTime, typeVal) {{
        const polArr = payload.series[pol] || [];
        const xArr = xPol ? (payload.series[xPol] || []) : [];
        const wsArr = payload.series.ws || [];
        const wdArr = payload.series.wd || [];
        const byPanel = new Map();

        rows.forEach(r => {{
          const pKey = getPanelKey(r, typeVal);
          const bKey = getBucketKey(r, avgTime);
          if (!byPanel.has(pKey)) byPanel.set(pKey, new Map());
          const pMap = byPanel.get(pKey);
          if (!pMap.has(bKey)) {{
            pMap.set(bKey, {{
              t: bKey,
              sortDate: r.d.getTime(),
              sumV: 0, cntV: 0,
              sumX: 0, cntX: 0,
              sumWs: 0, cntWs: 0,
              sinWd: 0, cosWd: 0, cntWd: 0
            }});
          }}
          const acc = pMap.get(bKey);
          const v = polArr[r.i];
          if (v !== null && v !== undefined && Number.isFinite(v)) {{ acc.sumV += v; acc.cntV += 1; }}
          const xv = xArr[r.i];
          if (xv !== null && xv !== undefined && Number.isFinite(xv)) {{ acc.sumX += xv; acc.cntX += 1; }}
          const wsv = wsArr[r.i];
          if (wsv !== null && wsv !== undefined && Number.isFinite(wsv)) {{ acc.sumWs += wsv; acc.cntWs += 1; }}
          const wdv = wdArr[r.i];
          if (wdv !== null && wdv !== undefined && Number.isFinite(wdv)) {{
            const rad = (wdv * Math.PI) / 180.0;
            acc.sinWd += Math.sin(rad);
            acc.cosWd += Math.cos(rad);
            acc.cntWd += 1;
          }}
        }});

        const out = new Map();
        getPanelOrder(typeVal).forEach(pk => {{
          if (!byPanel.has(pk)) return;
          const entries = Array.from(byPanel.get(pk).values()).sort((a, b) => a.sortDate - b.sortDate);
          out.set(pk, entries.map(e => {{
            let wdMean = null;
            if (e.cntWd > 0) {{
              let deg = (Math.atan2(e.sinWd / e.cntWd, e.cosWd / e.cntWd) * 180.0) / Math.PI;
              if (deg < 0) deg += 360.0;
              wdMean = deg;
            }}
            return {{
              t: e.t,
              v: e.cntV > 0 ? e.sumV / e.cntV : null,
              x: e.cntX > 0 ? e.sumX / e.cntX : null,
              ws: e.cntWs > 0 ? e.sumWs / e.cntWs : null,
              wd: wdMean
            }};
          }}));
        }});
        return out;
      }}

      function noWindPlot(kind) {{
        Plotly.react(chartDiv, [], {{
          template: "plotly_white",
          title: `${{kind}} requires 'ws' and 'wd' columns`,
          annotations: [{{
            text: "Wind speed ('ws') and wind direction ('wd') are not present in this dataset.",
            showarrow: false,
            font: {{ size: 15, color: "#64748b" }}
          }}]
        }}, {{ responsive: true }});
      }}

      function renderTimePlot(pol, typeVal, avgTime) {{
        const grouped = aggregate(pol, null, avgTime, typeVal);
        const panels = Array.from(grouped.keys());
        const colors = payload.palettes.default;
        const traces = [];
        const layout = {{
          title: `timePlot: ${{pol}} (${{avgTime}}, type=${{typeVal}})`,
          template: "plotly_white",
          hovermode: "x unified"
        }};

        if (panels.length <= 1) {{
          const pts = grouped.get(panels[0]) || [];
          traces.push({{
            type: "scatter",
            mode: "lines",
            name: pol,
            x: pts.map(p => p.t),
            y: pts.map(p => p.v),
            line: {{ color: colors[0], width: 1.8 }}
          }});
          layout.xaxis = {{ title: "Date", rangeslider: {{ visible: true }} }};
          layout.yaxis = {{ title: pol }};
        }} else {{
          const ncols = panels.length <= 4 ? 2 : 4;
          const nrows = Math.ceil(panels.length / ncols);
          layout.grid = {{ rows: nrows, columns: ncols, pattern: "independent" }};
          layout.height = Math.max(540, nrows * 190);
          layout.showlegend = false;
          panels.forEach((pk, idx) => {{
            const pts = grouped.get(pk);
            const axSuffix = idx === 0 ? "" : String(idx + 1);
            traces.push({{
              type: "scatter",
              mode: "lines",
              name: pk,
              x: pts.map(p => p.t),
              y: pts.map(p => p.v),
              xaxis: "x" + axSuffix,
              yaxis: "y" + axSuffix,
              line: {{ color: colors[idx % colors.length], width: 1.5 }}
            }});
            layout["xaxis" + axSuffix] = {{ showticklabels: idx >= panels.length - ncols }};
            layout["yaxis" + axSuffix] = {{ title: pk }};
          }});
        }}
        Plotly.react(chartDiv, traces, layout, {{ responsive: true }});
      }}

      function renderWindRose(pol, typeVal, avgTime) {{
        if (!payload.meta.has_wind) return noWindPlot("windRose");
        const grouped = aggregate(pol, null, avgTime, typeVal);
        const panels = Array.from(grouped.keys()).slice(0, 8);
        const dirs = Array.from({{length: 12}}, (_, k) => k * 30);
        const dirLabels = dirs.map(d => `${{d}}°`);
        const wsBins = [
          {{ label: "0-2 m/s", lo: 0, hi: 2 }},
          {{ label: "2-4 m/s", lo: 2, hi: 4 }},
          {{ label: "4-6 m/s", lo: 4, hi: 6 }},
          {{ label: "6-8 m/s", lo: 6, hi: 8 }},
          {{ label: "8+ m/s", lo: 8, hi: Infinity }}
        ];
        const windColors = payload.palettes.wind;
        const traces = [];
        const ncols = panels.length === 1 ? 1 : (panels.length <= 4 ? 2 : 4);
        const nrows = Math.ceil(panels.length / ncols);
        const layout = {{
          title: `windRose (${{avgTime}}, type=${{typeVal}})`,
          template: "plotly_white",
          barmode: "stack",
          height: Math.max(540, nrows * 300),
          annotations: []
        }};

        panels.forEach((pk, pIdx) => {{
          const pts = (grouped.get(pk) || []).filter(p => p.ws !== null && p.wd !== null && p.ws > 0);
          const total = Math.max(pts.length, 1);
          const subplotName = pIdx === 0 ? "polar" : `polar${{pIdx + 1}}`;
          const col = pIdx % ncols;
          const row = Math.floor(pIdx / ncols);
          const pad = 0.06;
          const x0 = col / ncols + (ncols > 1 ? pad / 2 : 0);
          const x1 = (col + 1) / ncols - (ncols > 1 ? pad / 2 : 0);
          const y1 = 1.0 - row / nrows - (nrows > 1 ? pad / 2 : 0);
          const y0 = 1.0 - (row + 1) / nrows + (nrows > 1 ? pad / 2 : 0);

          layout[subplotName] = {{
            domain: {{ x: [x0, x1], y: [y0, y1] }},
            angularaxis: {{ direction: "clockwise", rotation: 90, tickvals: dirs, ticktext: dirLabels }},
            radialaxis: {{ ticksuffix: "%" }}
          }};
          if (panels.length > 1) {{
            layout.annotations.push({{
              text: `<b>${{pk}}</b>`,
              x: (x0 + x1) / 2,
              y: y1 + 0.02,
              xref: "paper",
              yref: "paper",
              showarrow: false
            }});
          }}

          wsBins.forEach((wb, bIdx) => {{
            const counts = new Array(12).fill(0);
            pts.forEach(p => {{
              if (p.ws >= wb.lo && p.ws < wb.hi) {{
                const sector = Math.floor(((p.wd + 15) % 360) / 30);
                counts[sector] += 1;
              }}
            }});
            traces.push({{
              type: "barpolar",
              name: wb.label,
              legendgroup: wb.label,
              showlegend: pIdx === 0,
              subplot: subplotName,
              r: counts.map(c => (100.0 * c) / total),
              theta: dirs,
              marker: {{ color: windColors[bIdx % windColors.length] }}
            }});
          }});
        }});

        Plotly.react(chartDiv, traces, layout, {{ responsive: true }});
      }}

      function renderPolarPlot(pol, typeVal, avgTime) {{
        if (!payload.meta.has_wind) return noWindPlot("polarPlot");
        const grouped = aggregate(pol, null, avgTime, typeVal);
        const panels = Array.from(grouped.keys()).slice(0, 4);
        const traces = [];
        const ncols = panels.length === 1 ? 1 : 2;
        const nrows = Math.ceil(panels.length / ncols);
        const layout = {{
          title: `polarPlot: ${{pol}} (${{avgTime}}, type=${{typeVal}})`,
          template: "plotly_white",
          height: Math.max(540, nrows * 340)
        }};
        if (panels.length > 1) {{
          layout.grid = {{ rows: nrows, columns: ncols, pattern: "independent" }};
        }}

        panels.forEach((pk, pIdx) => {{
          const pts = (grouped.get(pk) || []).filter(p => p.ws !== null && p.wd !== null && p.v !== null);
          const maxWs = Math.max(1, ...pts.map(p => p.ws));
          const nGrid = 23;
          const coords = Array.from({{length: nGrid}}, (_, k) => -maxWs + (2 * maxWs * k) / (nGrid - 1));
          const zMat = Array.from({{length: nGrid}}, () => new Array(nGrid).fill(null));
          const uvs = pts.map(p => {{
            const rad = (p.wd * Math.PI) / 180.0;
            return {{ u: p.ws * Math.sin(rad), v: p.ws * Math.cos(rad), val: p.v }};
          }});
          const bw = (maxWs * 0.28) * (maxWs * 0.28);

          for (let iy = 0; iy < nGrid; iy++) {{
            for (let ix = 0; ix < nGrid; ix++) {{
              const gx = coords[ix];
              const gy = coords[iy];
              if (Math.hypot(gx, gy) > maxWs * 1.02) continue;
              let num = 0, den = 0;
              for (let j = 0; j < uvs.length; j++) {{
                const dx = gx - uvs[j].u;
                const dy = gy - uvs[j].v;
                const d2 = dx * dx + dy * dy;
                if (d2 < bw * 6.0) {{
                  const w = Math.exp(-d2 / (2.0 * bw));
                  num += w * uvs[j].val;
                  den += w;
                }}
              }}
              if (den > 1e-4) zMat[iy][ix] = num / den;
            }}
          }}

          const axSuffix = pIdx === 0 ? "" : String(pIdx + 1);
          traces.push({{
            type: "contour",
            x: coords,
            y: coords,
            z: zMat,
            colorscale: payload.palettes.turbo,
            contours: {{ coloring: "heatmap", showlines: false }},
            colorbar: {{ title: pol, showscale: pIdx === 0 }},
            showscale: pIdx === 0,
            xaxis: "x" + axSuffix,
            yaxis: "y" + axSuffix,
            name: pk
          }});
          layout["xaxis" + axSuffix] = {{ title: panels.length > 1 ? `${{pk}} (W ← u → E)` : "u (W → E)", scaleanchor: "y" + axSuffix }};
          layout["yaxis" + axSuffix] = {{ title: "v (S → N)" }};
        }});

        Plotly.react(chartDiv, traces, layout, {{ responsive: true }});
      }}

      function renderScatterPlot(pol, typeVal, avgTime) {{
        const candidates = payload.pollutants.filter(p => p !== pol);
        const xPol = candidates.length > 0 ? candidates[0] : (payload.meta.has_wind ? "ws" : pol);
        const grouped = aggregate(pol, xPol, avgTime, typeVal);
        const panels = Array.from(grouped.keys()).slice(0, 8);
        const colors = payload.palettes.default;
        const traces = [];

        panels.forEach((pk, idx) => {{
          const pts = (grouped.get(pk) || []).filter(p => p.x !== null && p.v !== null);
          traces.push({{
            type: "scattergl",
            mode: "markers",
            name: pk === "all" ? `${{pol}} vs ${{xPol}}` : pk,
            x: pts.map(p => p.x),
            y: pts.map(p => p.v),
            marker: {{
              size: 6,
              opacity: 0.72,
              color: colors[idx % colors.length]
            }}
          }});
        }});

        Plotly.react(chartDiv, traces, {{
          title: `scatterPlot: ${{pol}} vs ${{xPol}} (${{avgTime}}, type=${{typeVal}})`,
          template: "plotly_white",
          xaxis: {{ title: xPol }},
          yaxis: {{ title: pol }}
        }}, {{ responsive: true }});
      }}

      function renderCalendarPlot(pol, typeVal) {{
        const grouped = aggregate(pol, null, "day", "default");
        const pts = (grouped.get("all") || []).filter(p => p.v !== null);
        const monthMap = new Map();
        pts.forEach(p => {{
          const ym = p.t.slice(0, 7);
          const day = parseInt(p.t.slice(8, 10), 10);
          if (!monthMap.has(ym)) monthMap.set(ym, new Array(31).fill(null));
          monthMap.get(ym)[day - 1] = p.v;
        }});
        const yLabels = Array.from(monthMap.keys()).slice(-24);
        const xLabels = Array.from({{length: 31}}, (_, i) => i + 1);
        const zMat = yLabels.map(ym => monthMap.get(ym));

        Plotly.react(chartDiv, [{{
          type: "heatmap",
          x: xLabels,
          y: yLabels,
          z: zMat,
          colorscale: payload.palettes.turbo,
          hoverongaps: false,
          colorbar: {{ title: pol }},
          hovertemplate: "Month: %{{y}}<br>Day: %{{x}}<br>" + pol + ": %{{z:.3g}}<extra></extra>"
        }}], {{
          title: `calendarPlot: daily ${{pol}} (type=${{typeVal}})`,
          template: "plotly_white",
          xaxis: {{ title: "Day of Month", dtick: 2 }},
          yaxis: {{ title: "Year-Month", type: "category", autorange: "reversed" }}
        }}, {{ responsive: true }});
      }}

      function renderTimeVariation(pol, typeVal) {{
        const polArr = payload.series[pol] || [];
        const colors = payload.palettes.default;

        function bucketStats(keys, keyFn) {{
          const buckets = new Map(keys.map(k => [k, []]));
          rows.forEach(r => {{
            const v = polArr[r.i];
            if (v !== null && v !== undefined && Number.isFinite(v)) {{
              const k = keyFn(r);
              if (buckets.has(k)) buckets.get(k).push(v);
            }}
          }});
          return keys.map(k => {{
            const arr = buckets.get(k);
            if (!arr.length) return {{ k, mean: null, lo: null, hi: null }};
            const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
            const variance = arr.reduce((a, b) => a + (b - mean) * (b - mean), 0) / Math.max(arr.length - 1, 1);
            const se = Math.sqrt(variance / arr.length);
            return {{ k, mean, lo: mean - 1.96 * se, hi: mean + 1.96 * se }};
          }});
        }}

        const hourKeys = Array.from({{length: 24}}, (_, h) => h);
        const hourStats = bucketStats(hourKeys, r => r.hour);
        const wdStats = bucketStats(WEEKDAYS, r => r.weekday);
        const moStats = bucketStats(MONTHS, r => MONTHS[r.month]);

        const panels = [
          {{ title: "Hour of Day", stats: hourStats, ax: "" }},
          {{ title: "Weekday", stats: wdStats, ax: "2" }},
          {{ title: "Month", stats: moStats, ax: "3" }}
        ];
        const traces = [];
        panels.forEach((p, idx) => {{
          const xs = p.stats.map(s => s.k);
          const col = colors[idx % colors.length];
          traces.push({{
            type: "scatter",
            mode: "lines",
            x: xs,
            y: p.stats.map(s => s.hi),
            line: {{ width: 0 }},
            showlegend: false,
            hoverinfo: "skip",
            xaxis: "x" + p.ax,
            yaxis: "y" + p.ax
          }});
          traces.push({{
            type: "scatter",
            mode: "lines",
            x: xs,
            y: p.stats.map(s => s.lo),
            fill: "tonexty",
            fillcolor: "rgba(37,99,235,0.16)",
            line: {{ width: 0 }},
            showlegend: false,
            hoverinfo: "skip",
            xaxis: "x" + p.ax,
            yaxis: "y" + p.ax
          }});
          traces.push({{
            type: "scatter",
            mode: "lines+markers",
            name: p.title,
            x: xs,
            y: p.stats.map(s => s.mean),
            line: {{ color: col, width: 2 }},
            marker: {{ size: 5, color: col }},
            xaxis: "x" + p.ax,
            yaxis: "y" + p.ax
          }});
        }});

        Plotly.react(chartDiv, traces, {{
          title: `timeVariation: ${{pol}} (mean & 95% CI, type=${{typeVal}})`,
          template: "plotly_white",
          grid: {{ rows: 1, columns: 3, pattern: "independent" }},
          xaxis: {{ title: "Hour" }},
          yaxis: {{ title: pol }},
          xaxis2: {{ title: "Weekday" }},
          yaxis2: {{ title: pol }},
          xaxis3: {{ title: "Month" }},
          yaxis3: {{ title: pol }}
        }}, {{ responsive: true }});
      }}

      function render() {{
        const pol = selPol.value;
        const kind = selKind.value;
        const typeVal = selType.value;
        const avgTime = selAvg.value;

        if (kind === "timePlot") renderTimePlot(pol, typeVal, avgTime);
        else if (kind === "windRose") renderWindRose(pol, typeVal, avgTime);
        else if (kind === "polarPlot") renderPolarPlot(pol, typeVal, avgTime);
        else if (kind === "scatterPlot") renderScatterPlot(pol, typeVal, avgTime);
        else if (kind === "calendarPlot") renderCalendarPlot(pol, typeVal);
        else if (kind === "timeVariation") renderTimeVariation(pol, typeVal);
      }}

      [selPol, selKind, selType, selAvg].forEach(el => el.addEventListener("change", render));
      render();
    }})();
  </script>
</body>
</html>
"""


@dataclass
class OpenairExplorer:
    """Rich interactive HTML/Jupyter/Marimo explorer for air quality data."""

    title: str
    payload: dict[str, Any]
    pollutants: list[str]
    default_pollutant: str
    default_plot: str
    summary_stats: dict[str, Any] = field(default_factory=dict)

    plot_kinds: tuple[str, ...] = _PLOT_KINDS
    types: tuple[str, ...] = _TYPE_OPTIONS
    avg_times: tuple[str, ...] = _AVG_TIMES

    def to_json(self) -> str:
        """Serialize the precomputed explorer payload to strict JSON."""
        return json.dumps(self.payload, allow_nan=False, separators=(",", ":"))

    def to_html(self, filename: str | Path | None = None, *, include_plotlyjs: str = "cdn") -> str:
        """Render a self-contained interactive HTML dashboard and optionally write to disk."""
        if include_plotlyjs == "cdn":
            plotly_tag = _get_plotly_cdn_tag()
        elif include_plotlyjs == "inline":
            from plotly.offline import get_plotlyjs

            plotly_tag = f"<script>{get_plotlyjs()}</script>"
        else:
            raise ValueError("`include_plotlyjs` must be 'cdn' or 'inline'.")

        safe_json = self.to_json().replace("</", "<\\/")
        html = _DASHBOARD_TEMPLATE.format(
            title_esc=html_lib.escape(self.title, quote=True),
            plotly_cdn_tag=plotly_tag,
            json_payload=safe_json,
        )
        if filename is not None:
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(html, encoding="utf-8")
        return html

    def _repr_html_(self) -> str:
        """Return an isolated iframe HTML representation for Jupyter and Marimo."""
        srcdoc = html_lib.escape(self.to_html(), quote=True)
        return (
            f'<iframe srcdoc="{srcdoc}" '
            'style="width:100%;height:740px;border:1px solid #e2e8f0;border-radius:10px;" '
            'sandbox="allow-scripts allow-same-origin"></iframe>'
        )

    def __repr__(self) -> str:
        n_rows = self.summary_stats.get("n_rows_embedded", len(self.payload.get("dates", [])))
        return (
            f"OpenairExplorer(title={self.title!r}, rows={n_rows}, "
            f"default_pollutant={self.default_pollutant!r}, default_plot={self.default_plot!r})"
        )


def explore(
    mydata: pd.DataFrame | None = None,
    *,
    title: str = "pyTopenair Explorer",
    default_pollutant: str = "nox",
    default_plot: str = "windRose",
    max_rows: int = 20000,
) -> OpenairExplorer:
    """Create an interactive :class:`OpenairExplorer` dashboard for ``mydata``."""
    df = load_mydata() if mydata is None else mydata
    payload, pollutants, resolved_pol, summary_stats = _build_explorer_payload(
        df,
        default_pollutant=default_pollutant,
        default_plot=default_plot,
        max_rows=int(max_rows),
    )
    return OpenairExplorer(
        title=title,
        payload=payload,
        pollutants=pollutants,
        default_pollutant=resolved_pol,
        default_plot=default_plot,
        summary_stats=summary_stats,
    )


_MARIMO_APP_SCRIPT = '''"""Reactive Marimo notebook for interactive pyTopenair exploration."""

import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pytopenair as oa
    return mo, oa


@app.cell
def _(oa):
    mydata = oa.load_mydata()
    return (mydata,)


@app.cell
def _(mo, mydata):
    pollutant_options = [
        col for col in mydata.select_dtypes(include="number").columns if col not in ("ws", "wd")
    ]
    pollutant_dd = mo.ui.dropdown(
        options=pollutant_options,
        value="nox" if "nox" in pollutant_options else pollutant_options[0],
        label="Pollutant",
    )
    type_dd = mo.ui.dropdown(
        options=["default", "season", "weekday", "hour"],
        value="default",
        label="Conditioning (type)",
    )
    avg_time_dd = mo.ui.dropdown(
        options=["hour", "day", "week", "month"],
        value="day",
        label="Averaging (avg_time)",
    )
    ws_int_slider = mo.ui.slider(
        start=1,
        stop=5,
        step=1,
        value=2,
        label="Wind Speed Bin Width (ws_int)",
    )
    angle_slider = mo.ui.slider(
        start=15,
        stop=45,
        step=15,
        value=30,
        label="Wind Sector Angle (deg)",
    )
    polar_stat_dd = mo.ui.dropdown(
        options=["mean", "median", "max", "cpf"],
        value="mean",
        label="polarPlot Statistic",
    )
    controls = mo.hstack(
        [pollutant_dd, type_dd, avg_time_dd, ws_int_slider, angle_slider, polar_stat_dd],
        wrap=True,
    )
    controls
    return (
        angle_slider,
        avg_time_dd,
        controls,
        polar_stat_dd,
        pollutant_dd,
        pollutant_options,
        type_dd,
        ws_int_slider,
    )


@app.cell
def _(angle_slider, avg_time_dd, mo, mydata, oa, polar_stat_dd, pollutant_dd, type_dd, ws_int_slider):
    cond_type = None if type_dd.value == "default" else type_dd.value
    wr_res = oa.windRose(
        mydata,
        ws_int=ws_int_slider.value,
        angle=angle_slider.value,
        type=cond_type,
        plot=False,
    )
    pp_res = oa.polarPlot(
        mydata,
        pollutant=pollutant_dd.value,
        statistic=polar_stat_dd.value,
        type=cond_type,
        plot=False,
    )
    tp_res = oa.timePlot(
        mydata,
        pollutant=pollutant_dd.value,
        avg_time=avg_time_dd.value,
        type=cond_type,
        plot=False,
    )
    stats_df = oa.aqStats(mydata, pollutant=pollutant_dd.value, type=cond_type)

    view = mo.ui.tabs(
        {
            "windRose": wr_res.plot,
            "polarPlot": pp_res.plot,
            "timePlot": tp_res.plot,
            "aqStats": mo.ui.table(stats_df),
        }
    )
    view
    return pp_res, stats_df, tp_res, view, wr_res


if __name__ == "__main__":
    app.run()
'''


def generate_marimo_app(output_path: str | Path | None = None) -> str:
    """Generate a runnable reactive Marimo notebook script wired to ``pytopenair``."""
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_MARIMO_APP_SCRIPT, encoding="utf-8")
    return _MARIMO_APP_SCRIPT


__all__ = ["OpenairExplorer", "explore", "generate_marimo_app"]
