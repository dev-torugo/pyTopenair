"""Tests and R parity checks for trajPlot, trajLevel, and trajCluster."""

from __future__ import annotations

import io
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from pytopenair.core.generics import OpenairResult, is_openair
from pytopenair.plots.traj_plots import trajCluster, trajLevel, trajPlot
from tests.conftest import r_json


def _make_traj_df(n_days: int = 30, n_back: int = 24, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic HYSPLIT back-trajectory DataFrame."""
    rng = np.random.default_rng(seed)
    start_dates = pd.date_range("2020-01-01", periods=n_days, freq="D", tz="GMT")
    # Mix of directions across days so clustering and gridding have clear structure
    bearings_deg = np.tile([260.0, 270.0, 180.0, 45.0, 320.0], int(np.ceil(n_days / 5)))[:n_days]
    rows: list[dict[str, object]] = []
    hours = np.arange(-n_back, 1, dtype=int)  # -n_back .. 0

    for d_idx, dt in enumerate(start_dates):
        b_rad = np.deg2rad(bearings_deg[d_idx] + rng.normal(0.0, 8.0))
        speed_deg_per_hr = 0.25 + 0.05 * (d_idx % 3)
        # Receptor at London (51.5, -0.1)
        nox_val = float(10.0 + 40.0 * (bearings_deg[d_idx] > 200) + rng.uniform(0.0, 25.0))
        for h in hours:
            dist = abs(h) * speed_deg_per_hr
            lat = 51.5 + dist * np.cos(b_rad) + rng.normal(0.0, 0.05) * (abs(h) > 0)
            lon = -0.1 + dist * np.sin(b_rad) + rng.normal(0.0, 0.05) * (abs(h) > 0)
            date2 = dt + pd.Timedelta(hours=int(h))
            rows.append(
                {
                    "date": dt,
                    "date2": date2,
                    "hour.inc": int(h),
                    "lat": float(lat),
                    "lon": float(lon),
                    "height": float(500.0 + 15.0 * abs(h)),
                    "pressure": float(1013.0 - 2.0 * abs(h)),
                    "nox": nox_val,
                }
            )
    return pd.DataFrame(rows)


def _assert_fig_renders(fig: Figure) -> None:
    assert isinstance(fig, Figure)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.tell() > 500


@pytest.fixture(scope="module")
def sample_traj() -> pd.DataFrame:
    return _make_traj_df(n_days=25, n_back=12, seed=123)


@pytest.fixture(scope="module")
def multi_season_traj() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.to_datetime(
        [
            "2020-01-05", "2020-01-12", "2020-01-19", "2020-01-26",
            "2020-04-05", "2020-04-12", "2020-04-19", "2020-04-26",
            "2020-07-05", "2020-07-12", "2020-07-19", "2020-07-26",
            "2020-10-05", "2020-10-12", "2020-10-19", "2020-10-26",
        ],
        utc=True,
    ).tz_convert("GMT")
    rows = []
    for i, dt in enumerate(dates):
        ang = np.deg2rad([260, 190, 40, 310][i % 4] + rng.normal(0, 6))
        nox = 20.0 + 30.0 * (i % 2) + float(rng.uniform(0, 10))
        for h in range(-12, 1):
            rows.append(
                {
                    "date": dt,
                    "date2": dt + pd.Timedelta(hours=h),
                    "hour.inc": h,
                    "lat": 51.5 + abs(h) * 0.3 * np.cos(ang),
                    "lon": -0.1 + abs(h) * 0.35 * np.sin(ang),
                    "height": 400.0 + 10.0 * abs(h),
                    "nox": nox,
                    "site": "london" if i % 2 == 0 else "harwell",
                }
            )
    return pd.DataFrame(rows)


# =============================================================================
# trajPlot tests
# =============================================================================


def test_trajplot_structure_and_columns(sample_traj: pd.DataFrame):
    res = trajPlot(sample_traj, map=False, plot=False)
    assert is_openair(res)
    assert isinstance(res, OpenairResult)
    _assert_fig_renders(res.plot)
    assert isinstance(res.data, pd.DataFrame)
    for col in ("date", "date2", "lat", "lon", "hour.inc"):
        assert col in res.data.columns
    res.close()


def test_trajplot_filters_partial_and_na_trajectories(sample_traj: pd.DataFrame):
    df = sample_traj.copy()
    # Shorten one trajectory and inject a NaN row
    first_date = df["date"].iloc[0]
    df = df[~((df["date"] == first_date) & (df["hour.inc"] < -4))].copy()
    df.loc[df.index[-1], "lat"] = np.nan

    res = trajPlot(df, map=False, plot=False)
    assert not res.data["lat"].isna().any()
    assert not res.data["lon"].isna().any()
    lens = res.data["len"].abs().unique()
    assert len(lens) == 1
    assert lens[0] == 13  # -12..0
    res.close()


def test_trajplot_pollutant_group_type_and_map(multi_season_traj: pd.DataFrame):
    res_pol = trajPlot(multi_season_traj, pollutant="nox", map=True, plot=False)
    assert "nox" in res_pol.data.columns
    assert np.isfinite(res_pol.data["nox"]).all()
    _assert_fig_renders(res_pol.plot)
    # Coastline patches were drawn when map=True
    ax = res_pol.plot.get_axes()[0]
    assert len(ax.patches) > 0
    res_pol.close()

    res_grp = trajPlot(multi_season_traj, group="month", map=False, plot=False)
    assert "month" in res_grp.data.columns
    _assert_fig_renders(res_grp.plot)
    res_grp.close()

    res_type = trajPlot(multi_season_traj, type="season", map=True, theme="dark", plot=False)
    assert "season" in res_type.data.columns
    assert len(res_type.plot.get_axes()) >= 4
    _assert_fig_renders(res_type.plot)
    res_type.close()


def test_trajplot_crs_and_point_mode(sample_traj: pd.DataFrame):
    for crs_code in (4326, 3857, 27700):
        res = trajPlot(sample_traj, crs=crs_code, plot_type="p", npoints=6, map=True, plot=False)
        _assert_fig_renders(res.plot)
        res.close()


def test_trajplot_duplicate_raises(sample_traj: pd.DataFrame):
    dup = pd.concat([sample_traj, sample_traj], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicates"):
        trajPlot(dup, map=False, plot=False)


# =============================================================================
# trajLevel tests
# =============================================================================


def test_trajlevel_frequency_and_breaks(sample_traj: pd.DataFrame):
    tl = trajLevel(sample_traj, map=False, plot=False)
    assert is_openair(tl)
    _assert_fig_renders(tl.plot)
    for col in ("xgrid", "ygrid", "count", "statistic"):
        assert col in tl.data.columns
    assert (tl.data["count"] >= 0).all()
    assert (tl.data["count"] == np.floor(tl.data["count"])).all()
    assert np.allclose(tl.data["xgrid"], np.round(tl.data["xgrid"]))
    assert np.allclose(tl.data["ygrid"], np.round(tl.data["ygrid"]))
    assert isinstance(tl.data["height"].dtype, pd.CategoricalDtype)
    tl.close()

    # breaks=None overrides default binning
    tl_cont = trajLevel(sample_traj, breaks=None, map=True, plot=False)
    assert pd.api.types.is_numeric_dtype(tl_cont.data["height"])
    _assert_fig_renders(tl_cont.plot)
    tl_cont.close()

    # smooth=2 (truthy non-bool, matching test-trajLevel.R)
    tl_s = trajLevel(sample_traj, smooth=2, map=False, plot=False)
    assert len(tl_s.data) > len(tl.data)
    _assert_fig_renders(tl_s.plot)
    tl_s.close()


@pytest.mark.parametrize("statistic", ["frequency", "hexbin", "difference", "pscf", "cwt", "sqtba"])
def test_trajlevel_all_statistics_and_smooth(sample_traj: pd.DataFrame, statistic: str):
    res = trajLevel(sample_traj, pollutant="nox", statistic=statistic, map=True, plot=False)
    assert is_openair(res)
    _assert_fig_renders(res.plot)
    res.close()

    res_s = trajLevel(sample_traj, pollutant="nox", statistic=statistic, smooth=True, map=False, plot=False)
    _assert_fig_renders(res_s.plot)
    res_s.close()


def test_trajlevel_resolution_and_validation(sample_traj: pd.DataFrame):
    tl_fine = trajLevel(sample_traj, lon_inc=0.5, map=False, plot=False)
    tl_coarse = trajLevel(sample_traj, lon_inc=2.0, map=False, plot=False)
    assert len(tl_fine.data) > len(tl_coarse.data)
    tl_fine.close()
    tl_coarse.close()

    with pytest.raises(ValueError, match="statistic"):
        trajLevel(sample_traj, statistic="mean", map=False, plot=False)

    with pytest.raises(ValueError, match="type"):
        trajLevel(sample_traj, statistic="sqtba", type="month", map=False, plot=False)


def test_trajlevel_sqtba_combine(multi_season_traj: pd.DataFrame):
    res = trajLevel(
        multi_season_traj,
        pollutant="nox",
        statistic="sqtba",
        _combine="site",
        map=True,
        plot=False,
    )
    assert "combine" in res.data.columns
    assert np.all(res.data["nox"] >= 0)
    _assert_fig_renders(res.plot)
    res.close()


def test_trajlevel_numeric_parity_against_r(sample_traj: pd.DataFrame, tmp_path):
    """Verify PSCF, CWT, difference, and SQTBA values match R openair 1:1."""
    py_pscf = trajLevel(sample_traj, pollutant="nox", statistic="pscf", map=False, plot=False).data
    py_cwt = trajLevel(sample_traj, pollutant="nox", statistic="cwt", map=False, plot=False).data
    py_diff = trajLevel(
        sample_traj, pollutant="nox", statistic="difference", breaks=None, map=False, plot=False
    ).data
    py_sqtba = trajLevel(sample_traj, pollutant="nox", statistic="sqtba", map=False, plot=False).data

    csv_path = tmp_path / "traj.csv"
    df_out = sample_traj.copy()
    df_out["date"] = df_out["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_out.to_csv(csv_path, index=False)

    r_out = r_json(
        f"""
        df <- read.csv("{csv_path}")
        df$date <- as.POSIXct(df$date, tz = "GMT")
        df$ygrid <- round(df$lat)
        df$xgrid <- round(df$lon)

        # CWT
        cwt_df <- aggregate(nox ~ xgrid + ygrid, data = df, FUN = mean)
        cnt_df <- aggregate(date ~ xgrid + ygrid, data = df, FUN = length)
        cwt_df$N <- cnt_df$date
        cwt_df$val <- cwt_df$nox
        id1 <- cwt_df$N > 20 & cwt_df$N <= 80; cwt_df$val[id1] <- cwt_df$val[id1] * 0.7
        id2 <- cwt_df$N > 10 & cwt_df$N <= 20; cwt_df$val[id2] <- cwt_df$val[id2] * 0.42
        id3 <- cwt_df$N <= 10; cwt_df$val[id3] <- cwt_df$val[id3] * 0.05
        cwt_df <- cwt_df[order(cwt_df$xgrid, cwt_df$ygrid), ]

        # PSCF
        q90 <- stats::quantile(df$nox, probs = 0.9, na.rm = TRUE)
        df$above <- as.numeric(df$nox > q90)
        pscf_sum <- aggregate(above ~ xgrid + ygrid, data = df, FUN = sum)
        pscf_cnt <- aggregate(date ~ xgrid + ygrid, data = df, FUN = length)
        pscf_df <- merge(pscf_sum, pscf_cnt, by = c("xgrid", "ygrid"))
        names(pscf_df)[3:4] <- c("hi", "N")
        pscf_df$val <- pscf_df$hi / pscf_df$N
        n_mean <- mean(pscf_df$N)
        i1 <- pscf_df$N > n_mean & pscf_df$N <= 2 * n_mean; pscf_df$val[i1] <- pscf_df$val[i1] * 0.75
        i2 <- pscf_df$N > (n_mean / 2) & pscf_df$N <= n_mean; pscf_df$val[i2] <- pscf_df$val[i2] * 0.5
        i3 <- pscf_df$N <= (n_mean / 2); pscf_df$val[i3] <- pscf_df$val[i3] * 0.15
        pscf_df <- pscf_df[order(pscf_df$xgrid, pscf_df$ygrid), ]

        # Difference
        base_pct <- 100 * pscf_df$N / max(pscf_df$N)
        high_pct <- 100 * pscf_df$hi / max(pscf_df$hi)
        diff_val <- high_pct - base_pct

        # SQTBA via openair:::calc_sqtba_cpp
        df$sigma <- 1.5 * abs(df$hour.inc)
        r_grid <- expand.grid(
          lat = seq(round(quantile(df$lat, 0.002)), round(quantile(df$lat, 0.998)), by = 1),
          lon = seq(round(quantile(df$lon, 0.002)), round(quantile(df$lon, 0.998)), by = 1)
        )
        r_grid <- r_grid[order(r_grid$lat, r_grid$lon), ]
        t_df <- df[abs(df$hour.inc) > 1, ]
        w_tab <- table(t_df$date)
        t_df$weight <- 1 / as.numeric(w_tab[as.character(t_df$date)])
        sq <- openair:::calc_sqtba_cpp(
          traj_lat = t_df$lat, traj_lon = t_df$lon, traj_sigma = t_df$sigma,
          traj_pollutant = t_df$nox, traj_weight = t_df$weight,
          grid_lat = r_grid$lat, grid_lon = r_grid$lon
        )
        r_grid$SQTBA <- ifelse(sq$Q > 0, sq$Q_c / sq$Q, 0)
        r_grid$lat_rnd <- round(r_grid$lat)
        r_grid$lon_rnd <- round(r_grid$lon)
        gc <- aggregate(date ~ round(lat) + round(lon), data = df, FUN = length)
        names(gc) <- c("lat_rnd", "lon_rnd", "n")
        sq_m <- merge(r_grid, gc, by = c("lat_rnd", "lon_rnd"))
        sq_m <- sq_m[order(sq_m$lon, sq_m$lat), ]

        cat(.pyoa_to_json(list(
          cwt = cwt_df$val,
          pscf = pscf_df$val,
          diff = diff_val,
          sqtba_x = sq_m$lon,
          sqtba_y = sq_m$lat,
          sqtba_val = sq_m$SQTBA
        )))
        """
    )

    py_cwt_s = py_cwt.sort_values(["xgrid", "ygrid"])
    np.testing.assert_allclose(py_cwt_s["nox"].to_numpy(), r_out["cwt"], rtol=1e-10, atol=1e-10)

    py_pscf_s = py_pscf.sort_values(["xgrid", "ygrid"])
    np.testing.assert_allclose(py_pscf_s["nox"].to_numpy(), r_out["pscf"], rtol=1e-10, atol=1e-10)

    py_diff_s = py_diff.sort_values(["xgrid", "ygrid"])
    np.testing.assert_allclose(py_diff_s["nox"].to_numpy(), r_out["diff"], rtol=1e-10, atol=1e-10)

    py_sq_s = py_sqtba.sort_values(["xgrid", "ygrid"])
    np.testing.assert_allclose(py_sq_s["xgrid"].to_numpy(), r_out["sqtba_x"], rtol=1e-10)
    np.testing.assert_allclose(py_sq_s["ygrid"].to_numpy(), r_out["sqtba_y"], rtol=1e-10)
    np.testing.assert_allclose(py_sq_s["nox"].to_numpy(), r_out["sqtba_val"], rtol=1e-10, atol=1e-10)


# =============================================================================
# trajCluster tests
# =============================================================================


def test_trajcluster_structure_and_freqs(sample_traj: pd.DataFrame):
    tc = trajCluster(sample_traj, n_cluster=3, plot=False)
    assert is_openair(tc)
    assert isinstance(tc.data, dict)
    assert tc.subsets == ["traj", "results"]

    traj_df = tc.as_dataframe("traj")
    res_df = tc.as_dataframe("results")

    assert "cluster" in traj_df.columns
    assert all(re.match(r"^C\d+$", str(v)) for v in traj_df["cluster"])
    assert traj_df["cluster"].nunique() == 3

    for col in ("cluster", "freq", "lat", "lon", "hour.inc"):
        assert col in res_df.columns
    freqs = res_df[["cluster", "freq"]].drop_duplicates()["freq"]
    assert pytest.approx(freqs.sum(), abs=0.3) == 100.0
    assert len(res_df) == 3 * sample_traj["hour.inc"].nunique()
    _assert_fig_renders(tc.plot)
    tc.close()


def test_trajcluster_methods_ncluster_and_type(multi_season_traj: pd.DataFrame):
    tc5 = trajCluster(multi_season_traj, n_cluster=5, method="Angle", plot=False)
    assert tc5.data["traj"]["cluster"].nunique() == 5
    _assert_fig_renders(tc5.plot)
    tc5.close()

    tc_type = trajCluster(
        multi_season_traj,
        n_cluster=2,
        type="season",
        split_after=False,
        by_type=True,
        plot=False,
    )
    res_df = tc_type.data["results"]
    assert "season" in res_df.columns
    for _, grp in res_df.groupby("season", observed=True):
        f_sum = grp[["cluster", "freq"]].drop_duplicates()["freq"].sum()
        assert pytest.approx(f_sum, abs=0.2) == 100.0
    _assert_fig_renders(tc_type.plot)
    tc_type.close()

    tc_after = trajCluster(
        multi_season_traj,
        n_cluster=3,
        type="season",
        split_after=True,
        plot=False,
    )
    assert "season" in tc_after.data["traj"].columns
    _assert_fig_renders(tc_after.plot)
    tc_after.close()


@pytest.mark.parametrize("method", ["Euclid", "Angle"])
def test_trajcluster_pam_parity_against_r(sample_traj: pd.DataFrame, method: str, tmp_path):
    """Verify distEuclid / distAngle + cluster::pam match R openair 1:1."""
    tc = trajCluster(sample_traj, method=method, n_cluster=4, plot=False)
    py_traj = tc.data["traj"].sort_values(["date", "hour.inc"])
    py_clusters = py_traj.groupby("date", sort=True)["cluster"].first().tolist()
    tc.close()

    csv_path = tmp_path / "traj_clust.csv"
    df_out = sample_traj.copy()
    df_out["date"] = df_out["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_out.to_csv(csv_path, index=False)
    dist_fn = "distEuclid" if method == "Euclid" else "distAngle"

    r_out = r_json(
        f"""
        library(cluster)
        df <- read.csv("{csv_path}")
        df$date <- as.POSIXct(df$date, tz = "GMT")
        df <- df[order(df$date, df$hour.inc), ]
        n <- max(abs(df$hour.inc)) + 1
        x <- matrix(df$lon, nrow = n)
        y <- matrix(df$lat, nrow = n)
        dmat <- openair:::{dist_fn}(x, y)
        dmat[is.na(dmat)] <- 0
        cl <- as.integer(pam(as.dist(dmat), 4)$clustering)
        cat(.pyoa_to_json(cl))
        """
    )
    assert py_clusters == [f"C{c}" for c in r_out]
