"""Offline tests for the Plotly 2D & 3D interactive visualization backend."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import pytopenair as oa
from pytopenair.core.generics import OpenairResult
from pytopenair.data import load_mydata
from pytopenair.interactive.plotly_backend import polarPlot3D, to_plotly


@pytest.fixture(scope="module")
def mydata_year() -> pd.DataFrame:
    """First ~9000 rows of ``mydata`` spanning a full year and all four seasons."""
    return load_mydata().iloc[:9000].copy()


@pytest.fixture(scope="module")
def mydata_small(mydata_year: pd.DataFrame) -> pd.DataFrame:
    return mydata_year.iloc[:1500].copy()


@pytest.fixture(scope="module")
def eval_df(mydata_small: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    df = mydata_small.copy()
    df["mod"] = df["nox"] * 0.92 + rng.normal(0.0, 12.0, size=len(df))
    return df


@pytest.fixture(scope="module")
def traj_df() -> pd.DataFrame:
    """Synthetic 1-hourly back-trajectory dataset suitable for trajPlot/trajLevel/trajCluster."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-01", periods=12, freq="12h", tz="UTC")
    rows: list[dict[str, object]] = []
    for idx, d in enumerate(dates):
        dlat = 0.05 if idx % 2 == 0 else -0.04
        dlon = 0.07 if idx % 3 == 0 else -0.05
        for h in range(0, -13, -1):
            rows.append(
                {
                    "date": d,
                    "date2": d + pd.Timedelta(hours=h),
                    "hour.inc": h,
                    "lat": 51.5 + (-h) * dlat + rng.normal(0, 0.015),
                    "lon": -0.1 + (-h) * dlon + rng.normal(0, 0.015),
                    "height": 500.0 + (-h) * 35.0,
                    "pressure": 1000.0 - (-h) * 2.5,
                    "nox": 45.0 + (-h) * 1.5 + rng.normal(0, 5.0),
                }
            )
    return pd.DataFrame(rows)


def _trace_types(fig: go.Figure) -> set[type]:
    return {type(t) for t in fig.data}


# ---------------------------------------------------------------------------
# Wind & Polar Plots
# ---------------------------------------------------------------------------


def test_wind_and_pollution_rose(mydata_small: pd.DataFrame) -> None:
    wr = oa.windRose(mydata_small, plot=False)
    fig_wr = wr.to_plotly(title="Wind Rose NOx")
    assert isinstance(fig_wr, go.Figure)
    assert go.Barpolar in _trace_types(fig_wr)
    assert fig_wr.layout.barmode == "stack"
    assert fig_wr.layout.polar.angularaxis.direction == "clockwise"

    pr = oa.pollutionRose(mydata_small, pollutant="nox", plot=False)
    fig_pr = to_plotly(pr)
    assert isinstance(fig_pr, go.Figure)
    assert go.Barpolar in _trace_types(fig_pr)


def test_wind_rose_season_faceted(mydata_year: pd.DataFrame) -> None:
    res = oa.windRose(mydata_year, type="season", plot=False)
    fig = res.to_plotly()
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 4
    assert "polar2" in fig.to_dict()["layout"]


def test_polar_plot_and_3d(mydata_year: pd.DataFrame) -> None:
    res = oa.polarPlot(mydata_year.iloc[:2000], pollutant="nox", plot=False)
    fig2d = res.to_plotly()
    assert isinstance(fig2d, go.Figure)
    assert go.Heatmap in _trace_types(fig2d)
    assert go.Scatter in _trace_types(fig2d)

    fig3d = res.to_plotly(view_3d=True)
    assert go.Surface in _trace_types(fig3d)

    fig_wrapper = polarPlot3D(mydata_year.iloc[:2000], pollutant="nox", title="NOx 3D")
    assert isinstance(fig_wrapper, go.Figure)
    assert go.Surface in _trace_types(fig_wrapper)
    assert "NO<sub>x</sub>" in fig_wrapper.layout.title.text


def test_polar_plot_season_faceted(mydata_year: pd.DataFrame) -> None:
    res = oa.polarPlot(mydata_year, pollutant="nox", type="season", plot=False)
    fig2d = res.to_plotly()
    assert sum(1 for t in fig2d.data if isinstance(t, go.Heatmap)) == 4

    fig3d = polarPlot3D(mydata_year, pollutant="nox", type="season")
    assert sum(1 for t in fig3d.data if isinstance(t, go.Surface)) == 4


def test_polar_diff_freq_annulus_cluster_percentile(mydata_year: pd.DataFrame) -> None:
    before = mydata_year.iloc[:1200]
    after = mydata_year.iloc[1200:2400]
    pdiff = oa.polarDiff(before, after, pollutant="nox", plot=False)
    assert go.Heatmap in _trace_types(pdiff.to_plotly())
    assert go.Surface in _trace_types(pdiff.to_plotly(view_3d=True))

    pfreq = oa.polarFreq(mydata_year.iloc[:1500], pollutant="nox", plot=False)
    assert go.Barpolar in _trace_types(pfreq.to_plotly())

    pann = oa.polarAnnulus(mydata_year, pollutant="nox", plot=False)
    assert go.Heatmap in _trace_types(pann.to_plotly())
    assert go.Surface in _trace_types(pann.to_plotly(view_3d=True))

    pc_obs = oa.polarCluster(mydata_year.iloc[:1500], pollutant="nox", n_clusters=3, plot=False)
    assert go.Scatter in _trace_types(pc_obs.to_plotly())
    assert go.Scatter3d in _trace_types(pc_obs.to_plotly(view_3d=True))

    pc_grid = oa.polarCluster(
        mydata_year.iloc[:1500], pollutant="nox", n_clusters=[2, 3], plot_data=True, plot=False
    )
    assert len(pc_grid.to_plotly().data) >= 5

    prose = oa.percentileRose(mydata_year.iloc[:1500], pollutant="nox", plot=False)
    assert go.Scatterpolar in _trace_types(prose.to_plotly())


# ---------------------------------------------------------------------------
# Time Series, Temporal Variation & Calendar Plots
# ---------------------------------------------------------------------------


def test_time_plot_and_time_prop(mydata_year: pd.DataFrame) -> None:
    tp = oa.timePlot(mydata_year.iloc[:1000], pollutant=["nox", "no2"], plot=False)
    fig_tp = tp.to_plotly()
    assert go.Scatter in _trace_types(fig_tp)
    assert len(fig_tp.data) == 2

    tp_season = oa.timePlot(mydata_year, pollutant="nox", type="season", plot=False)
    fig_tps = tp_season.to_plotly()
    assert len(fig_tps.data) == 4

    tprop = oa.timeProp(mydata_year.iloc[:1500], pollutant="nox", proportion="wd", plot=False)
    fig_prop = tprop.to_plotly()
    assert go.Bar in _trace_types(fig_prop)
    assert fig_prop.layout.barmode == "stack"


def test_time_variation_and_variation_plot(mydata_year: pd.DataFrame) -> None:
    tv = oa.timeVariation(mydata_year.iloc[:2000], pollutant=["nox", "no2"], plot=False)
    fig_tv = tv.to_plotly()
    assert isinstance(fig_tv, go.Figure)
    assert go.Scatter in _trace_types(fig_tv)
    assert any(getattr(t, "fill", None) == "tonexty" for t in fig_tv.data)

    tv_season = oa.timeVariation(mydata_year, pollutant="nox", type="season", plot=False)
    assert isinstance(tv_season.to_plotly(), go.Figure)

    vp = oa.variationPlot(mydata_year.iloc[:2000], pollutant="nox", plot=False)
    fig_vp = vp.to_plotly()
    assert any(getattr(t, "fill", None) == "tonexty" for t in fig_vp.data)


def test_calendar_plot(mydata_year: pd.DataFrame) -> None:
    cal = oa.calendarPlot(mydata_year, pollutant="nox", year=1998, plot=False)
    fig_cal = cal.to_plotly()
    assert go.Heatmap in _trace_types(fig_cal)
    assert go.Scatter in _trace_types(fig_cal)


# ---------------------------------------------------------------------------
# Scatter, Distribution, Correlation & Trends
# ---------------------------------------------------------------------------


def test_scatter_plot_modes(mydata_year: pd.DataFrame) -> None:
    # Large cloud (>2000 rows) -> Scattergl + linear fit line
    sc_large = oa.scatterPlot(mydata_year.iloc[:2500], x="nox", y="no2", linear=True, plot=False)
    fig_large = sc_large.to_plotly()
    assert go.Scattergl in _trace_types(fig_large)
    assert go.Scatter in _trace_types(fig_large)

    sc_season = oa.scatterPlot(mydata_year, x="nox", y="no2", type="season", plot=False)
    assert len(sc_season.to_plotly().data) == 4

    sc_level = oa.scatterPlot(mydata_year.iloc[:1500], x="nox", y="no2", z="o3", method="level", plot=False)
    assert go.Heatmap in _trace_types(sc_level.to_plotly())

    sc_dens = oa.scatterPlot(mydata_year.iloc[:1500], x="nox", y="no2", method="density", plot=False)
    assert go.Heatmap in _trace_types(sc_dens.to_plotly())


def test_dist_cor_trend_plots(mydata_year: pd.DataFrame) -> None:
    dp = oa.distPlot(mydata_year, pollutant="nox", type="season", plot=False)
    fig_dp = dp.to_plotly()
    assert go.Histogram in _trace_types(fig_dp)
    assert go.Scatter in _trace_types(fig_dp)

    cp = oa.corPlot(mydata_year.iloc[:1500], pollutants=["nox", "no2", "o3", "pm10"], plot=False)
    fig_cp = cp.to_plotly()
    assert go.Heatmap in _trace_types(fig_cp)
    assert fig_cp.data[0].texttemplate == "%{text}"

    ts = oa.TheilSen(mydata_year, pollutant="nox", plot=False)
    fig_ts = ts.to_plotly()
    assert go.Scatter in _trace_types(fig_ts)

    st = oa.smoothTrend(mydata_year, pollutant=["nox", "no2"], type="season", plot=False)
    fig_st = st.to_plotly()
    assert go.Scatter in _trace_types(fig_st)

    tl = oa.trendLevel(mydata_year, pollutant="nox", type="season", plot=False)
    fig_tl = tl.to_plotly()
    assert sum(1 for t in fig_tl.data if isinstance(t, go.Heatmap)) == 4


# ---------------------------------------------------------------------------
# Model Evaluation & Trajectories
# ---------------------------------------------------------------------------


def test_eval_plots(eval_df: pd.DataFrame) -> None:
    td = oa.TaylorDiagram(eval_df, obs="nox", mod="mod", group="weekend", plot=False)
    fig_td = td.to_plotly()
    assert go.Scatterpolar in _trace_types(fig_td)

    cq = oa.conditionalQuantile(eval_df, obs="nox", mod="mod", plot=False)
    fig_cq = cq.to_plotly()
    assert any(getattr(t, "fill", None) == "tonexty" for t in fig_cq.data)

    ce = oa.conditionalEval(eval_df, obs="nox", mod="mod", var_obs="ws", var_mod="ws", plot=False)
    assert go.Scatter in _trace_types(ce.to_plotly())

    ce_other = oa.conditionalEval(eval_df, obs="nox", mod="mod", var_obs="wd", var_mod="wd", statistic="wd", plot=False)
    assert go.Bar in _trace_types(ce_other.to_plotly())


def test_trajectory_plots_2d_and_3d(traj_df: pd.DataFrame) -> None:
    tp = oa.trajPlot(traj_df, plot=False)
    assert go.Scattergeo in _trace_types(tp.to_plotly())
    assert go.Scatter3d in _trace_types(tp.to_plotly(view_3d=True))

    tl = oa.trajLevel(traj_df, pollutant="nox", plot=False)
    assert go.Scattergeo in _trace_types(tl.to_plotly())
    assert go.Scatter3d in _trace_types(tl.to_plotly(view_3d=True))

    tc = oa.trajCluster(traj_df, n_cluster=3, plot=False)
    assert go.Scattergeo in _trace_types(tc.to_plotly())
    assert go.Scatter3d in _trace_types(tc.to_plotly(view_3d=True))


# ---------------------------------------------------------------------------
# Layout Options, HTML Export & Error Handling
# ---------------------------------------------------------------------------


def test_layout_options_and_to_html(mydata_small: pd.DataFrame, tmp_path) -> None:
    res = oa.windRose(mydata_small, plot=False)
    fig = res.to_plotly(height=550, width=700, template="plotly_dark", title="Custom NO2")
    assert fig.layout.height == 550
    assert fig.layout.width == 700
    assert "NO<sub>2</sub>" in fig.layout.title.text

    out_html = tmp_path / "windrose.html"
    html = res.to_html(filename=str(out_html), height=500)
    assert "<html" in html.lower()
    assert "plotly" in html.lower()
    assert out_html.exists()
    assert len(out_html.read_text(encoding="utf-8")) > 1000


def test_error_handling() -> None:
    with pytest.raises(TypeError, match="OpenairResult"):
        to_plotly("not a result")  # type: ignore[arg-type]

    bad_res = OpenairResult(plot=None, data=pd.DataFrame(), call="unknownPlot")
    with pytest.raises(ValueError, match="Unsupported OpenairResult"):
        to_plotly(bad_res)
