"""Offline tests and benchmarks for density_3d and explorer interactive modules."""

from __future__ import annotations

import ast
import json
import re
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from pytopenair.core.generics import OpenairResult, is_openair
from pytopenair.interactive.density_3d import rasterScatter, trajPlot3D
from pytopenair.interactive.explorer import OpenairExplorer, explore, generate_marimo_app


def _make_large_scatter_df(n: int = 250_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nox = rng.lognormal(mean=3.5, sigma=0.7, size=n)
    no2 = 0.35 * nox + rng.normal(loc=15.0, scale=8.0, size=n)
    o3 = np.clip(90.0 - 0.3 * no2 + rng.normal(0.0, 6.0, size=n), 0.0, None)
    return pd.DataFrame({"nox": nox, "no2": no2, "o3": o3})


def _make_traj_df(n_days: int = 8, n_back: int = 18, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-03-01", periods=n_days, freq="D", tz="UTC")
    rows: list[dict[str, object]] = []
    for i, dt in enumerate(dates):
        ang = np.deg2rad(45.0 * i + rng.normal(0.0, 5.0))
        nox = 15.0 + 10.0 * (i % 4)
        for h in range(-n_back, 1):
            dist = abs(h) * 0.25
            rows.append(
                {
                    "date": dt,
                    "date2": dt + pd.Timedelta(hours=h),
                    "hour.inc": h,
                    "lon": -0.1 + dist * np.sin(ang),
                    "lat": 51.5 + dist * np.cos(ang),
                    "pressure": 1010.0 - 12.0 * abs(h),
                    "height": 200.0 + 80.0 * abs(h),
                    "nox": nox + 0.5 * abs(h),
                }
            )
    return pd.DataFrame(rows)


# =============================================================================
# rasterScatter tests & 250k-point benchmark
# =============================================================================


def test_raster_scatter_250k_benchmark_and_outputs():
    df = _make_large_scatter_df(n=250_000)

    t0 = time.perf_counter()
    res = rasterScatter(df, x="nox", y="no2", bins=250, log_color=True, cols="turbo", backend="plotly")
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0, f"rasterScatter on 250k points took too long: {elapsed:.3f}s"
    assert isinstance(res, OpenairResult)
    assert is_openair(res)
    assert res.call == "rasterScatter"
    assert res.plot_kind == "rasterScatter"

    # Binned grid DataFrame
    assert isinstance(res.data, pd.DataFrame)
    assert list(res.data.columns) == ["x", "y", "z"]
    assert len(res.data) == 250 * 250
    assert np.isclose(np.nansum(res.data["z"].to_numpy()), 250_000.0)

    # Matplotlib pcolormesh figure
    assert isinstance(res.plot, Figure)
    ax = res.plot.axes[0]
    assert any(isinstance(coll, QuadMesh) for coll in ax.collections)

    # Plotly Heatmap export & HTML export
    pfig = res.to_plotly()
    assert isinstance(pfig, go.Figure)
    assert len(pfig.data) == 1
    assert isinstance(pfig.data[0], go.Heatmap)
    assert pfig.layout.width == 800
    assert pfig.layout.height == 600
    assert "cdn.plot.ly" in res.to_html()
    res.close()


def test_raster_scatter_z_statistic_and_gaussian_smoothing():
    df = _make_large_scatter_df(n=10_000, seed=99)
    res_mean = rasterScatter(
        df,
        x="nox",
        y="no2",
        z="o3",
        statistic="mean",
        bins=(60, 40),
        smooth_sigma=1.2,
        log_color=False,
        cols="viridis",
        backend="matplotlib",
        title="Ozone mean surface",
    )
    assert isinstance(res_mean.data, pd.DataFrame)
    assert len(res_mean.data) == 60 * 40
    assert res_mean.data["z"].notna().any()
    assert isinstance(res_mean.plot, Figure)
    assert res_mean.plot.axes[0].get_title() == "Ozone mean surface"

    pfig = res_mean.to_plotly()
    assert isinstance(pfig, go.Figure)
    assert isinstance(pfig.data[0], go.Heatmap)
    assert pfig.layout.title.text == "Ozone mean surface"
    res_mean.close()


def test_raster_scatter_validation_errors():
    df = pd.DataFrame({"nox": [1.0, 2.0], "no2": [3.0, 4.0]})
    with pytest.raises(KeyError):
        rasterScatter(df, x="missing", y="no2")
    with pytest.raises(ValueError):
        rasterScatter(df, backend="invalid")
    with pytest.raises(ValueError):
        rasterScatter(df, statistic="mean")  # missing z
    with pytest.raises(ValueError):
        rasterScatter(df, bins=0)
    with pytest.raises(ValueError):
        rasterScatter(pd.DataFrame({"nox": [np.nan], "no2": [np.nan]}))


# =============================================================================
# trajPlot3D tests
# =============================================================================


def test_traj_plot_3d_pressure_reverses_z_and_pollutant():
    traj_df = _make_traj_df(n_days=6, n_back=12)
    fig = trajPlot3D(traj_df, z="pressure", pollutant="nox", cols="turbo")

    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 2
    assert all(isinstance(tr, go.Scatter3d) for tr in fig.data)
    assert fig.layout.scene.zaxis.autorange == "reversed"
    assert "Pressure" in fig.layout.scene.zaxis.title.text

    # Pollutant trace should carry colorscale & marker colors
    pol_traces = [tr for tr in fig.data if tr.name == "nox"]
    assert len(pol_traces) == 1
    assert pol_traces[0].marker.showscale is True


def test_traj_plot_3d_height_no_reverse_and_override():
    traj_df = _make_traj_df(n_days=4, n_back=10)
    fig_height = trajPlot3D(traj_df, z="height", pollutant=None, title="3D Height")
    assert isinstance(fig_height, go.Figure)
    assert all(isinstance(tr, go.Scatter3d) for tr in fig_height.data)
    assert fig_height.layout.scene.zaxis.autorange is None
    assert fig_height.layout.title.text == "3D Height"

    fig_forced = trajPlot3D(traj_df, z="height", reverse_z=True)
    assert fig_forced.layout.scene.zaxis.autorange == "reversed"

    with pytest.raises(KeyError):
        trajPlot3D(traj_df.drop(columns=["pressure"]), z="pressure")


# =============================================================================
# OpenairExplorer, explore(), and generate_marimo_app() tests
# =============================================================================


def test_explore_default_mydata_and_html_dashboard(tmp_path):
    exp = explore(max_rows=1500)
    assert isinstance(exp, OpenairExplorer)
    assert exp.default_pollutant == "nox"
    assert exp.default_plot == "windRose"
    assert len(exp.payload["dates"]) == 1500
    assert exp.payload["meta"]["has_wind"] is True

    out_html = tmp_path / "dashboard.html"
    html = exp.to_html(filename=out_html)
    assert out_html.exists()
    assert out_html.read_text(encoding="utf-8") == html

    # Verify CDN script, embedded JSON payload, and interactive controls
    assert "cdn.plot.ly" in html
    assert 'id="pytopenair-data"' in html
    for ctrl_id in ("sel-pollutant", "sel-plot-kind", "sel-type", "sel-avg-time"):
        assert ctrl_id in html
    for kind in ("timePlot", "windRose", "polarPlot", "scatterPlot", "calendarPlot", "timeVariation"):
        assert kind in html
    for cond in ("default", "season", "weekday", "hour"):
        assert cond in html
    for avg in ("hour", "day", "week", "month"):
        assert avg in html

    # Validate embedded JSON parses cleanly without NaN
    m = re.search(r'<script id="pytopenair-data" type="application/json">(.*?)</script>', html, flags=re.DOTALL)
    assert m is not None
    parsed = json.loads(m.group(1).replace("<\\/", "</"))
    assert parsed["defaults"]["pollutant"] == "nox"
    assert parsed["defaults"]["plot_kind"] == "windRose"
    assert len(parsed["dates"]) == 1500

    # _repr_html_ for Jupyter / Marimo
    rep = exp._repr_html_()
    assert "<iframe" in rep
    assert "srcdoc=" in rep
    assert "OpenairExplorer(" in repr(exp)


def test_explore_custom_df_and_validation():
    dates = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    custom = pd.DataFrame({"date": dates, "pm25": np.linspace(5.0, 25.0, 48)})
    exp = explore(custom, default_plot="timePlot")
    assert exp.default_pollutant == "pm25"
    assert exp.payload["meta"]["has_wind"] is False
    assert "pm25" in exp.to_html()

    with pytest.raises(KeyError):
        explore(custom.drop(columns=["date"]))
    with pytest.raises(KeyError):
        explore(custom, default_pollutant="nonexistent")
    with pytest.raises(ValueError):
        explore(custom, default_plot="badPlot")
    with pytest.raises(ValueError):
        explore(custom.iloc[0:0])


def test_generate_marimo_app_ast_and_file(tmp_path):
    out_py = tmp_path / "marimo_explorer.py"
    script = generate_marimo_app(output_path=out_py)

    assert out_py.exists()
    assert out_py.read_text(encoding="utf-8") == script

    # Syntax validation via ast.parse
    tree = ast.parse(script)
    assert isinstance(tree, ast.Module)

    for expected_token in (
        "import marimo as mo",
        "import pytopenair as oa",
        "mo.ui.dropdown",
        "mo.ui.slider",
        "oa.windRose",
        "oa.polarPlot",
        "oa.timePlot",
        "oa.aqStats",
    ):
        assert expected_token in script
