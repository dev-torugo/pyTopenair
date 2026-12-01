"""Offline tests for interactive geospatial mapping (`pytopenair.interactive.geo_maps`)."""

from __future__ import annotations

import json

import folium
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pydeck as pdk
import pytest

from pytopenair.interactive.geo_maps import metaMap, polarMap, to_map, trajMap
from pytopenair.plots.polar_plot import polarPlot
from pytopenair.plots.traj_plots import trajCluster, trajLevel, trajPlot


def _make_traj_df(n_days: int = 12, n_back: int = 12, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_dates = pd.date_range("2020-01-01", periods=n_days, freq="D", tz="GMT")
    bearings_deg = np.tile([260.0, 180.0, 45.0, 320.0], int(np.ceil(n_days / 4)))[:n_days]
    rows: list[dict[str, object]] = []
    hours = np.arange(-n_back, 1, dtype=int)

    for d_idx, dt in enumerate(start_dates):
        b_rad = np.deg2rad(bearings_deg[d_idx] + rng.normal(0.0, 6.0))
        speed = 0.3 + 0.05 * (d_idx % 3)
        nox_val = float(15.0 + 35.0 * (bearings_deg[d_idx] > 200) + rng.uniform(0.0, 20.0))
        for h in hours:
            dist = abs(h) * speed
            rows.append(
                {
                    "date": dt,
                    "date2": dt + pd.Timedelta(hours=int(h)),
                    "hour.inc": int(h),
                    "lat": float(51.5 + dist * np.cos(b_rad)),
                    "lon": float(-0.1 + dist * np.sin(b_rad)),
                    "height": float(500.0 + 20.0 * abs(h)),
                    "nox": nox_val,
                }
            )
    return pd.DataFrame(rows)


def _make_meta_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": ["aurn", "aurn", "aurn", "saqn"],
            "site": ["London Marylebone Road", "London Bloomsbury", "Harwell", "Edinburgh St Leonards"],
            "code": ["MY1", "CLL2", "HAR", "ED3"],
            "latitude": [51.5225, 51.5223, 51.5711, 55.9456],
            "longitude": [-0.1546, -0.1258, -1.3253, -3.1822],
            "site_type": ["Urban Traffic", "Urban Background", "Rural Background", "Urban Background"],
            "distance_km": [2.4, 1.1, 78.5, 532.0],
        }
    )


def _make_multi_station_df(n_per_site: int = 120, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-06-01", periods=n_per_site, freq="h", tz="GMT")
    frames = []
    for idx, site in enumerate(["London Marylebone Road", "Harwell", "Edinburgh St Leonards"]):
        ws = rng.uniform(0.5, 10.0, size=n_per_site)
        wd = rng.uniform(0.0, 360.0, size=n_per_site)
        nox = (40.0 - 10.0 * idx) + 2.5 * ws + 15.0 * np.sin(np.deg2rad(wd)) + rng.normal(0.0, 3.0, size=n_per_site)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "site": site,
                    "ws": ws,
                    "wd": wd,
                    "nox": np.maximum(1.0, nox),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def traj_df() -> pd.DataFrame:
    return _make_traj_df()


@pytest.fixture(scope="module")
def meta_df() -> pd.DataFrame:
    return _make_meta_df()


# =============================================================================
# to_map & trajMap tests (Folium)
# =============================================================================


def test_to_map_trajplot_static_and_animated(traj_df: pd.DataFrame):
    res_pol = trajPlot(traj_df, pollutant="nox", map=False, plot=False)
    try:
        m_static = to_map(res_pol, animate=False, zoom_start=6)
        assert isinstance(m_static, folium.Map)
        html_static = m_static._repr_html_()
        assert len(html_static) > 5000
        assert "Receptor" in html_static
        assert m_static.options["zoom"] == 6

        m_anim = res_pol.to_map(animate=True)
        assert isinstance(m_anim, folium.Map)
        html_anim = m_anim._repr_html_()
        assert "TimestampedGeoJson" in html_anim or "L.timeDimension" in html_anim
        assert "Receptor" in html_anim
    finally:
        res_pol.close()

    # Without pollutant (colored by arrival date) & with discrete group
    res_date = trajPlot(traj_df, map=False, plot=False)
    try:
        m_date = to_map(res_date, animate=False)
        assert isinstance(m_date, folium.Map)
        assert "Trajectory Date" in m_date._repr_html_()
    finally:
        res_date.close()

    res_grp = trajPlot(traj_df, group="weekday", map=False, plot=False)
    try:
        m_grp = to_map(res_grp, animate=False)
        assert isinstance(m_grp, folium.Map)
        assert len(m_grp._repr_html_()) > 5000
    finally:
        res_grp.close()


@pytest.mark.parametrize("statistic", ["frequency", "pscf", "cwt", "sqtba"])
def test_trajmap_trajlevel_folium(traj_df: pd.DataFrame, statistic: str):
    m = trajMap(traj_df, pollutant="nox", kind="trajLevel", statistic=statistic)
    assert isinstance(m, folium.Map)
    html_out = m._repr_html_()
    assert len(html_out) > 5000
    assert statistic.upper() in html_out


def test_trajmap_trajlevel_facet_layer_control(traj_df: pd.DataFrame):
    res = trajLevel(traj_df, pollutant="nox", statistic="pscf", type="weekday", map=False, plot=False)
    try:
        m = to_map(res)
        assert isinstance(m, folium.Map)
        html_out = m._repr_html_()
        assert "L.control.layers" in html_out
    finally:
        res.close()


def test_trajmap_trajcluster_folium(traj_df: pd.DataFrame):
    m = trajMap(traj_df, kind="trajCluster", n_cluster=3, method="Euclid")
    assert isinstance(m, folium.Map)
    html_out = m._repr_html_()
    assert "Trajectory Clusters" in html_out
    assert "C1" in html_out
    assert "C2" in html_out
    assert "Receptor" in html_out


def test_trajmap_trajplot_default_animated(traj_df: pd.DataFrame):
    m = trajMap(traj_df, pollutant="nox", kind="trajPlot", animate=True)
    assert isinstance(m, folium.Map)
    html_out = m._repr_html_()
    assert "TimestampedGeoJson" in html_out or "L.timeDimension" in html_out


# =============================================================================
# PyDeck backend tests
# =============================================================================


def test_to_map_pydeck_trajplot_3d(traj_df: pd.DataFrame):
    res = trajPlot(traj_df, pollutant="height", map=False, plot=False)
    try:
        deck = to_map(res, backend="pydeck", height_col="height")
        assert isinstance(deck, pdk.Deck)
        payload = json.loads(deck.to_json())
        layer_types = [ly["@@type"] for ly in payload["layers"]]
        assert "PathLayer" in layer_types
        path_layer = next(ly for ly in payload["layers"] if ly["@@type"] == "PathLayer")
        # 3D path coordinates [lon, lat, elev]
        assert len(path_layer["data"][0]["path"][0]) == 3
        assert payload["initialViewState"]["pitch"] == 45
        html_str = deck.to_html(as_string=True)
        assert "PathLayer" in html_str
    finally:
        res.close()


@pytest.mark.parametrize("statistic", ["pscf", "sqtba", "frequency"])
def test_trajmap_pydeck_trajlevel_elevation(traj_df: pd.DataFrame, statistic: str):
    deck = trajMap(
        traj_df,
        pollutant="nox",
        kind="trajLevel",
        statistic=statistic,
        backend="pydeck",
        height_col="count" if statistic == "frequency" else None,
    )
    assert isinstance(deck, pdk.Deck)
    payload = json.loads(deck.to_json())
    assert payload["layers"][0]["@@type"] == "ColumnLayer"
    assert payload["layers"][0]["extruded"] is True
    elevs = [d["elevation"] for d in payload["layers"][0]["data"]]
    assert max(elevs) > 0
    assert len(deck.to_html(as_string=True)) > 500


def test_trajmap_pydeck_trajcluster(traj_df: pd.DataFrame):
    res = trajCluster(traj_df, n_cluster=3, plot=False)
    try:
        deck = to_map(res, backend="pydeck")
        assert isinstance(deck, pdk.Deck)
        payload = json.loads(deck.to_json())
        layer_types = [ly["@@type"] for ly in payload["layers"]]
        assert "PathLayer" in layer_types
        assert "TextLayer" in layer_types
        assert len(deck.to_html(as_string=True)) > 500
    finally:
        res.close()


def test_to_map_and_trajmap_validation(traj_df: pd.DataFrame, sample_mydata: pd.DataFrame):
    res = trajPlot(traj_df, map=False, plot=False)
    try:
        with pytest.raises(ValueError, match="backend"):
            to_map(res, backend="unknown")
    finally:
        res.close()

    with pytest.raises(TypeError, match="OpenairResult"):
        to_map(traj_df)  # type: ignore[arg-type]

    non_traj = polarPlot(sample_mydata.iloc[:300], pollutant="nox", plot=False)
    try:
        with pytest.raises(ValueError, match="Unsupported OpenairResult"):
            to_map(non_traj)
    finally:
        non_traj.close()

    with pytest.raises(ValueError, match="kind"):
        trajMap(traj_df, kind="invalidKind")


# =============================================================================
# metaMap tests
# =============================================================================


def test_metamap_clustering_and_colour_modes(meta_df: pd.DataFrame):
    m_clust = metaMap(meta_df, colour_by="site_type", cluster_markers=True, zoom_start=5)
    assert isinstance(m_clust, folium.Map)
    html_clust = m_clust._repr_html_()
    assert "MarkerCluster" in html_clust or "markerClusterGroup" in html_clust
    assert "London Marylebone Road" in html_clust
    assert "MY1" in html_clust
    assert "Urban Traffic" in html_clust
    assert m_clust.options["zoom"] == 5

    # Continuous numeric colour_by without marker clustering
    m_num = metaMap(meta_df, colour_by="distance_km", cluster_markers=False)
    assert isinstance(m_num, folium.Map)
    html_num = m_num._repr_html_()
    assert "distance_km" in html_num
    assert "Edinburgh St Leonards" in html_num

    # Uniform colour when colour_by=None
    m_plain = metaMap(meta_df, colour_by=None, cluster_markers=False)
    assert isinstance(m_plain, folium.Map)
    assert "Harwell" in m_plain._repr_html_()


def test_metamap_validation(meta_df: pd.DataFrame):
    with pytest.raises(KeyError, match="latitude"):
        metaMap(meta_df.drop(columns=["latitude"]))

    bad = meta_df.copy()
    bad["latitude"] = np.nan
    with pytest.raises(ValueError, match="No valid site coordinates"):
        metaMap(bad)


# =============================================================================
# polarMap tests
# =============================================================================


@pytest.mark.parametrize("kind", ["polarPlot", "windRose", "pollutionRose"])
def test_polarmap_multi_station(meta_df: pd.DataFrame, kind: str):
    obs = _make_multi_station_df()
    m = polarMap(obs, meta_df, pollutant="nox", kind=kind, icon_size=96)
    assert isinstance(m, folium.Map)
    html_out = m._repr_html_()
    assert "data:image/png;base64," in html_out
    assert "width:96px;height:96px" in html_out
    assert "London Marylebone Road" in html_out
    assert "Harwell" in html_out
    assert "Edinburgh St Leonards" in html_out
    assert "nox mean" in html_out


def test_polarmap_mydata_single_station_subset(sample_mydata: pd.DataFrame):
    single_meta = pd.DataFrame(
        {
            "site": ["Marylebone Road"],
            "code": ["MY1"],
            "latitude": [51.5225],
            "longitude": [-0.1546],
            "site_type": ["Urban Traffic"],
        }
    )
    m = polarMap(sample_mydata.iloc[:400], single_meta, pollutant="nox", kind="polarPlot", icon_size=110)
    assert isinstance(m, folium.Map)
    html_out = m._repr_html_()
    assert "data:image/png;base64," in html_out
    assert "Marylebone Road" in html_out
    assert "width:110px;height:110px" in html_out


def test_polarmap_validation(meta_df: pd.DataFrame, sample_mydata: pd.DataFrame):
    with pytest.raises(ValueError, match="kind"):
        polarMap(sample_mydata.iloc[:100], meta_df.iloc[:1], kind="badPlot")

    with pytest.raises(KeyError, match="site"):
        polarMap(sample_mydata.iloc[:100], meta_df, site_col="site")
