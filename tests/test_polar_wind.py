"""Tests and live R parity checks for windRose, pollutionRose, polarPlot, polarFreq, polarAnnulus, polarCluster, polarDiff, and percentileRose."""

from __future__ import annotations

import io
import math

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from pytopenair.core.generics import OpenairResult, is_openair
from pytopenair.data import load_mydata
from pytopenair.plots.polar_extras import (
    percentileRose,
    polarAnnulus,
    polarCluster,
    polarDiff,
    polarFreq,
)
from pytopenair.plots.polar_plot import polarPlot
from pytopenair.plots.wind_rose import pollutionRose, windRose
from pytopenair.utils import selectByDate
from tests.conftest import r_csv_to_df, r_json


def _assert_renders(fig: matplotlib.figure.Figure) -> None:
    assert isinstance(fig, matplotlib.figure.Figure)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.tell() > 500


@pytest.fixture(scope="module")
def mydata_full() -> pd.DataFrame:
    return load_mydata()


@pytest.fixture(scope="module")
def dat_jan(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003, month=1)


@pytest.fixture(scope="module")
def dat_jan_feb(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003, month=(1, 2))


@pytest.fixture(scope="module")
def dat_q1(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003, month=(1, 2, 3))


@pytest.fixture(scope="module")
def dat_2002_jf(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2002, month=(1, 2))


@pytest.fixture(scope="module")
def dat_2003(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003)


# =============================================================================
# windRose & pollutionRose
# =============================================================================


class TestWindRose:
    def test_structure_and_render(self, dat_jan: pd.DataFrame) -> None:
        wr = windRose(dat_jan, plot=False)
        assert is_openair(wr)
        _assert_renders(wr.plot)
        assert isinstance(wr.data, pd.DataFrame)
        assert {"wd", "calm"}.issubset(wr.data.columns)
        int_cols = [c for c in wr.data.columns if c.startswith("Interval")]
        assert len(int_cols) >= 1
        assert "intervals" in wr.data.attrs

        non_calm_wd = wr.data.loc[wr.data["wd"] != -999, "wd"]
        assert ((non_calm_wd % 30) == 0).all()

    def test_proportion_invariants(self, dat_jan: pd.DataFrame) -> None:
        wr = windRose(dat_jan, plot=False)
        int_cols = [c for c in wr.data.columns if c.startswith("Interval")]
        max_col = int_cols[-1]
        dir_rows = wr.data[wr.data["wd"] != -999]
        total = float(dir_rows[max_col].sum()) + float(dir_rows["calm"].iloc[0])
        assert total == pytest.approx(100.0, abs=1.0)
        vals = dir_rows[int_cols].to_numpy(dtype=float)
        assert np.all(vals >= 0)
        assert ((wr.data["calm"] >= 0) & (wr.data["calm"] <= 100)).all()

    def test_statistics_type_angle_normalise(self, dat_jan: pd.DataFrame) -> None:
        wr_abs = windRose(dat_jan, statistic="abs.count", plot=False)
        int_cols = [c for c in wr_abs.data.columns if c.startswith("Interval")]
        vals = wr_abs.data[int_cols].to_numpy(dtype=float)
        assert np.all(vals == np.floor(vals))

        wr_pm = windRose(dat_jan, statistic="prop.mean", plot=False)
        _assert_renders(wr_pm.plot)

        wr_type = windRose(dat_jan, type="weekend", plot=False)
        assert "weekend" in wr_type.data.columns
        _assert_renders(wr_type.plot)

        wr_10 = windRose(dat_jan, angle=10, plot=False)
        wr_30 = windRose(dat_jan, angle=30, plot=False)
        assert (wr_10.data["wd"] != -999).sum() > (wr_30.data["wd"] != -999).sum()

        wr_norm = windRose(dat_jan, normalise=True, plot=False)
        assert "freq" in wr_norm.data.columns
        _assert_renders(wr_norm.plot)

    def test_compass_points_and_validation(self, dat_jan: pd.DataFrame) -> None:
        wr8 = windRose(dat_jan, compass_points=8, plot=False)
        lbls8 = [t.get_text() for t in wr8.plot.axes[0].get_xticklabels()]
        assert set(["N", "NE", "E", "SE", "S", "SW", "W", "NW"]).issubset(lbls8)

        wr16 = windRose(dat_jan, compass_points=16, plot=False)
        lbls16 = [t.get_text() for t in wr16.plot.axes[0].get_xticklabels()]
        assert len(lbls16) == 16

        with pytest.raises(ValueError, match="compass_points"):
            windRose(dat_jan, compass_points=6, plot=False)

    def test_diff_mode_ws2_wd2(self, dat_jan: pd.DataFrame) -> None:
        df = dat_jan.copy()
        df["ws2"] = df["ws"] + 1.0
        df["wd2"] = (df["wd"] + 15.0) % 360.0
        wr_diff = windRose(df, ws2="ws2", wd2="wd2", plot=False)
        assert "mean_ws_bias" in wr_diff.data.columns
        _assert_renders(wr_diff.plot)

    def test_pollution_rose(self, dat_jan: pd.DataFrame) -> None:
        pr = pollutionRose(dat_jan, pollutant="nox", plot=False)
        assert is_openair(pr)
        _assert_renders(pr.plot)
        assert "wd" in pr.data.columns
        assert any(c.startswith("Interval") for c in pr.data.columns)
        assert isinstance(pr.data.attrs.get("intervals"), list)

    def test_r_parity_wind_and_pollution_rose(self, dat_jan: pd.DataFrame) -> None:
        r_wr = r_csv_to_df(
            """
            dat <- selectByDate(mydata, year = 2003, month = 1)
            wr <- windRose(dat, plot = FALSE)
            write.csv(wr$data, stdout(), row.names = FALSE)
            """
        )
        py_wr = windRose(dat_jan, plot=False)
        merged = pd.merge(r_wr, py_wr.data, on="wd", suffixes=("_r", "_py"))
        assert len(merged) == len(r_wr)
        assert np.allclose(merged["freqs_r"], merged["freqs_py"])
        assert np.allclose(merged["calm_r"], merged["calm_py"], atol=0.1)
        int_cols = [c for c in py_wr.data.columns if c.startswith("Interval")]
        for ic in int_cols:
            assert np.allclose(merged[f"{ic}_r"], merged[f"{ic}_py"], atol=1e-6)

        r_pr = r_csv_to_df(
            """
            dat <- selectByDate(mydata, year = 2003, month = 1)
            pr <- pollutionRose(dat, pollutant = "nox", plot = FALSE)
            write.csv(pr$data, stdout(), row.names = FALSE)
            """
        )
        py_pr = pollutionRose(dat_jan, pollutant="nox", plot=False)
        m_pr = pd.merge(r_pr, py_pr.data, on="wd", suffixes=("_r", "_py"))
        assert len(m_pr) == len(r_pr)
        for ic in [c for c in py_pr.data.columns if c.startswith("Interval")]:
            assert np.allclose(m_pr[f"{ic}_r"], m_pr[f"{ic}_py"], atol=1e-6)


# =============================================================================
# polarPlot
# =============================================================================


class TestPolarPlot:
    def test_structure_and_invariants(self, dat_jan_feb: pd.DataFrame) -> None:
        pp = polarPlot(dat_jan_feb, pollutant="nox", plot=False)
        assert is_openair(pp)
        _assert_renders(pp.plot)
        assert {"u", "v", "z", "x", "wd"}.issubset(pp.data.columns)
        assert len(pp.data.attrs.get("radial_scale", [])) == 2

        wd_ok = pp.data["wd"].dropna()
        assert ((wd_ok >= 0) & (wd_ok <= 360)).all()
        assert (pp.data["x"].dropna() >= 0).all()
        z_ok = pp.data["z"].dropna()
        assert np.all(np.isfinite(z_ok))
        assert np.all(z_ok >= 0)

    def test_statistics_and_conditioning(self, dat_jan_feb: pd.DataFrame) -> None:
        pp_med = polarPlot(dat_jan_feb, pollutant="nox", statistic="median", plot=False)
        assert np.all(np.isfinite(pp_med.data["z"].dropna()))

        pp_freq = polarPlot(dat_jan_feb, pollutant="nox", statistic="frequency", plot=False)
        assert (pp_freq.data["z"].dropna() >= 0).all()

        pp_cpf = polarPlot(dat_jan_feb, pollutant="nox", statistic="cpf", percentile=90, plot=False)
        z_cpf = pp_cpf.data["z"].dropna()
        assert ((z_cpf >= 0) & (z_cpf <= 1)).all()

        pp_wm = polarPlot(dat_jan_feb, pollutant="nox", statistic="weighted.mean", plot=False)
        assert len(pp_wm.data) > 0

        pp_nwr = polarPlot(dat_jan_feb, pollutant="nox", statistic="nwr", plot=False)
        assert len(pp_nwr.data) > 0

        pp_std = polarPlot(dat_jan_feb, pollutant="nox", statistic="std", plot=False)
        assert len(pp_std.data) > 0

        pp_r = polarPlot(dat_jan_feb, pollutant=("nox", "no2"), statistic="r", plot=False)
        z_r = pp_r.data["z"].dropna()
        assert ((z_r >= -1) & (z_r <= 1)).all()
        _assert_renders(pp_r.plot)

        pp_rob = polarPlot(dat_jan_feb, pollutant=("nox", "no2"), statistic="robust.slope", plot=False)
        assert len(pp_rob.data) > 0

        pp_norm = polarPlot(dat_jan_feb, pollutant="nox", normalise=True, plot=False)
        assert float(pp_norm.data["z"].mean()) == pytest.approx(1.0, abs=0.1)

        pp_multi = polarPlot(dat_jan_feb, pollutant=("nox", "no2"), plot=False)
        assert "variable" in pp_multi.data.columns
        _assert_renders(pp_multi.plot)

        pp_type = polarPlot(dat_jan_feb, pollutant="nox", type="weekend", plot=False)
        assert "weekend" in pp_type.data.columns
        _assert_renders(pp_type.plot)

        pp_unc = polarPlot(dat_jan_feb, pollutant="nox", uncertainty=True, plot=False)
        assert "uncertainty" in pp_unc.data.columns
        _assert_renders(pp_unc.plot)

    def test_validation(self, dat_jan_feb: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="two pollutants"):
            polarPlot(dat_jan_feb, pollutant="nox", statistic="r", plot=False)
        with pytest.raises(ValueError, match="not recognised"):
            polarPlot(dat_jan_feb, pollutant="nox", statistic="geometric_mean", plot=False)
        with pytest.raises(ValueError, match="at most 2"):
            polarPlot(dat_jan_feb, pollutant="nox", type=("season", "weekend", "year"), plot=False)
        with pytest.raises(ValueError, match="weights"):
            polarPlot(dat_jan_feb, pollutant="nox", weights=(0.5, 1.0), plot=False)

    def test_r_parity_polar_plot(self, dat_jan_feb: pd.DataFrame) -> None:
        r_pp = r_csv_to_df(
            """
            dat <- selectByDate(mydata, year = 2003, month = 1:2)
            pp <- polarPlot(dat, pollutant = "nox", plot = FALSE)
            write.csv(pp$data[, c("u", "v", "z")], stdout(), row.names = FALSE)
            """
        )
        py_pp = polarPlot(dat_jan_feb, pollutant="nox", plot=False)
        assert len(py_pp.data) == len(r_pp)
        r_sorted = r_pp.sort_values(["v", "u"]).reset_index(drop=True)
        py_sorted = py_pp.data.sort_values(["v", "u"]).reset_index(drop=True)
        assert np.allclose(r_sorted["u"], py_sorted["u"], atol=1e-9)
        assert np.allclose(r_sorted["v"], py_sorted["v"], atol=1e-9)
        corr = float(r_sorted["z"].corr(py_sorted["z"]))
        assert corr > 0.999
        assert float(r_sorted["z"].mean()) == pytest.approx(float(py_sorted["z"].mean()), rel=0.01)


# =============================================================================
# polarFreq, polarAnnulus, polarCluster, polarDiff, percentileRose
# =============================================================================


class TestPolarExtras:
    def test_polar_freq_and_r_parity(self, dat_jan: pd.DataFrame) -> None:
        pf_freq = polarFreq(dat_jan, plot=False)
        assert is_openair(pf_freq)
        _assert_renders(pf_freq.plot)
        assert {"ws", "wd", "weights"}.issubset(pf_freq.data.columns)
        assert (pf_freq.data["weights"] >= 0).all()
        assert (pf_freq.data["weights"] == np.floor(pf_freq.data["weights"])).all()
        assert ((pf_freq.data["wd"] >= 0) & (pf_freq.data["wd"] < 360)).all()
        assert (pf_freq.data["ws"] > 0).all()

        with pytest.warns(UserWarning, match="frequency"):
            pf_warn = polarFreq(dat_jan, pollutant="nox", statistic="frequency", plot=False)
        assert len(pf_warn.data) > 0

        pf_wm = polarFreq(dat_jan, pollutant="nox", statistic="weighted.mean", plot=False)
        assert float(pf_wm.data["weights"].sum()) == pytest.approx(100.0, abs=1.0)

        pf_strict = polarFreq(dat_jan, min_bin=10, plot=False)
        assert len(pf_strict.data) <= len(pf_freq.data)

        pf_cat = polarFreq(dat_jan, breaks=(0, 10, 50, 200), plot=False)
        assert isinstance(pf_cat.data["weights"].dtype, pd.CategoricalDtype)
        _assert_renders(pf_cat.plot)

        pf_type = polarFreq(dat_jan, type="weekend", plot=False)
        assert "weekend" in pf_type.data.columns
        _assert_renders(pf_type.plot)

        with pytest.raises(ValueError, match="pollutant"):
            polarFreq(dat_jan, pollutant=None, statistic="mean", plot=False)

        r_pf = r_csv_to_df(
            """
            dat <- selectByDate(mydata, year = 2003, month = 1)
            pf <- polarFreq(dat, plot = FALSE)
            write.csv(pf$data[, c("ws", "wd", "weights")], stdout(), row.names = FALSE)
            """
        )
        m = pd.merge(r_pf, pf_freq.data, on=["ws", "wd"], suffixes=("_r", "_py"))
        assert len(m) == len(r_pf)
        assert np.allclose(m["weights_r"], m["weights_py"])

    def test_polar_annulus_and_r_parity(self, dat_q1: pd.DataFrame, dat_2003: pd.DataFrame) -> None:
        pa = polarAnnulus(dat_q1, pollutant="nox", plot=False)
        assert is_openair(pa)
        _assert_renders(pa.plot)
        assert {"wd", "pred", "hour"}.issubset(pa.data.columns)
        assert ((pa.data["wd"] >= 0) & (pa.data["wd"] <= 360)).all()
        assert ((pa.data["hour"] >= 0) & (pa.data["hour"] <= 23)).all()
        assert np.all(np.isfinite(pa.data["pred"].dropna()))

        pa_s = polarAnnulus(dat_2003, pollutant="nox", period="season", plot=False)
        assert "season" in pa_s.data.columns
        _assert_renders(pa_s.plot)

        pa_w = polarAnnulus(dat_q1, pollutant="nox", period="weekday", plot=False)
        assert "weekday" in pa_w.data.columns
        _assert_renders(pa_w.plot)

        pa_t = polarAnnulus(dat_q1, pollutant="nox", period="trend", plot=False)
        assert "trend" in pa_t.data.columns
        assert pd.api.types.is_datetime64_any_dtype(pa_t.data["trend"])
        _assert_renders(pa_t.plot)

        pa_norm = polarAnnulus(dat_q1, pollutant="nox", normalise=True, plot=False)
        assert float(pa_norm.data["pred"].mean()) == pytest.approx(1.0, abs=0.05)

        pa_multi = polarAnnulus(dat_q1, pollutant=("nox", "no2"), plot=False)
        assert "variable" in pa_multi.data.columns

        with pytest.raises(ValueError, match="trend"):
            polarAnnulus(dat_q1, pollutant="nox", type="season", period="trend", plot=False)
        with pytest.raises(ValueError, match="at most 2"):
            polarAnnulus(dat_q1, pollutant="nox", type=("season", "weekend", "year"), plot=False)
        with pytest.raises(ValueError, match="statistic"):
            polarAnnulus(dat_q1, pollutant="nox", statistic="geometric_mean", plot=False)
        with pytest.raises(ValueError, match="period"):
            polarAnnulus(dat_q1, pollutant="nox", period="decade", plot=False)

        r_pa = r_csv_to_df(
            """
            dat <- selectByDate(mydata, year = 2003, month = 1:3)
            pa <- polarAnnulus(dat, pollutant = "nox", plot = FALSE)
            write.csv(pa$data[, c("hour", "wd", "pred")], stdout(), row.names = FALSE)
            """
        )
        assert len(pa.data) == len(r_pa)
        both = r_pa["pred"].notna().to_numpy() & pa.data["pred"].notna().to_numpy()
        corr = float(np.corrcoef(r_pa["pred"].to_numpy()[both], pa.data["pred"].to_numpy()[both])[0, 1])
        assert corr > 0.995
        assert float(r_pa["pred"].mean()) == pytest.approx(float(pa.data["pred"].mean()), rel=0.02)

    def test_polar_cluster(self, dat_jan: pd.DataFrame) -> None:
        pc = polarCluster(dat_jan, pollutant="nox", n_clusters=2, plot=False)
        assert is_openair(pc)
        _assert_renders(pc.plot)
        assert "cluster" in pc.data.columns
        assert isinstance(pc.clust_stats, pd.DataFrame)
        assert len(pc.clust_stats) == 2

        non_na = pc.data["cluster"].dropna()
        assert set(non_na.unique()).issubset({"C1", "C2"})
        assert len(non_na) > dat_jan["nox"].notna().sum() * 0.5
        assert int(pc.clust_stats["n"].sum()) == len(non_na)
        assert float(pc.clust_stats["n_percent"].sum()) == pytest.approx(100.0, abs=0.2)
        assert (pc.clust_stats["mean_nox"] > 0).all()

        pc_multi = polarCluster(dat_jan, pollutant="nox", n_clusters=(2, 3), plot=False)
        _assert_renders(pc_multi.plot)

        pc_pd = polarCluster(dat_jan, pollutant="nox", n_clusters=2, plot=False, plot_data=True)
        assert "u" in pc_pd.data.columns
        assert "date" not in pc_pd.data.columns

        with pytest.raises(ValueError, match="key_position"):
            polarCluster(dat_jan, pollutant="nox", key_position="rigth", plot=False)

    def test_polar_diff(self, dat_2002_jf: pd.DataFrame, dat_jan_feb: pd.DataFrame) -> None:
        pd_res = polarDiff(dat_2002_jf, dat_jan_feb, pollutant="nox", plot=False)
        assert is_openair(pd_res)
        _assert_renders(pd_res.plot)
        assert {"u", "v", "after", "before", "nox", "ws", "wd"}.issubset(pd_res.data.columns)
        ok = pd_res.data[["after", "before", "nox"]].notna().all(axis=1)
        assert np.allclose(pd_res.data.loc[ok, "nox"], pd_res.data.loc[ok, "after"] - pd_res.data.loc[ok, "before"])

        pd_no2 = polarDiff(dat_2002_jf, dat_jan_feb, pollutant="no2", plot=False)
        assert "no2" in pd_no2.data.columns
        assert "nox" not in pd_no2.data.columns

        with pytest.raises(ValueError, match="at most 1"):
            polarDiff(dat_2002_jf, dat_jan_feb, type=("season", "weekend"), plot=False)

    def test_percentile_rose_and_r_parity(self, dat_jan: pd.DataFrame) -> None:
        pr = percentileRose(dat_jan, pollutant="nox", plot=False)
        assert is_openair(pr)
        _assert_renders(pr.plot)
        assert {"wd", "nox", "percentile"}.issubset(pr.data.columns)
        assert ((pr.data["wd"].dropna() % 5) == 0).all()

        pr_mean_only = percentileRose(dat_jan, pollutant="nox", percentile=None, plot=False)
        _assert_renders(pr_mean_only.plot)

        pr_line = percentileRose(dat_jan, pollutant="nox", fill=False, plot=False)
        _assert_renders(pr_line.plot)

        pr_smooth = percentileRose(dat_jan, pollutant="nox", smooth=True, plot=False)
        _assert_renders(pr_smooth.plot)
        assert pr_smooth.data["wd"].nunique() > pr.data["wd"].nunique()

        pr_cpf = percentileRose(dat_jan, pollutant="nox", method="cpf", percentile=90, fill=True, plot=False)
        _assert_renders(pr_cpf.plot)

        with pytest.raises(ValueError, match="one percentile"):
            percentileRose(dat_jan, pollutant="nox", method="cpf", percentile=(75, 90), plot=False)

        pr_multi = percentileRose(dat_jan, pollutant=("nox", "no2"), plot=False)
        assert "variable" in pr_multi.data.columns
        assert set(["nox", "no2"]).issubset(pr_multi.data["variable"].unique())

        pr_type = percentileRose(dat_jan, pollutant="nox", type="weekend", plot=False)
        assert "weekend" in pr_type.data.columns

        r_per = r_json(
            """
            dat <- selectByDate(mydata, year = 2003, month = 1)
            pr <- percentileRose(dat, pollutant = "nox", fill = FALSE, plot = FALSE)
            cat(.pyoa_to_json(pr$data[, c("wd", "nox", "percentile")]))
            """
        )
        r_df = pd.DataFrame(r_per)
        py_df = percentileRose(dat_jan, pollutant="nox", fill=False, plot=False).data
        assert len(py_df) == len(r_df)
        assert np.allclose(r_df["nox"], py_df["nox"], equal_nan=True, atol=1e-6)
