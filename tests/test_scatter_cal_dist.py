"""Tests and live R parity checks for calendarPlot, scatterPlot, distPlot, corPlot, TaylorDiagram, and conditionalQuantile."""

from __future__ import annotations

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from pytopenair.core.generics import OpenairResult, is_openair
from pytopenair.data import load_mydata
from pytopenair.plots.calendar_plot import calendarPlot
from pytopenair.plots.dist_cor import corPlot, distPlot
from pytopenair.plots.eval_plots import TaylorDiagram, conditionalQuantile
from pytopenair.plots.scatter_plot import scatterPlot
from pytopenair.utils.select_by_date import selectByDate
from pytopenair.utils.time_average import timeAverage
from tests.conftest import r_csv_to_df, r_json


@pytest.fixture(scope="module")
def mydata_2003() -> pd.DataFrame:
    return selectByDate(load_mydata(), year=2003)


@pytest.fixture(scope="module")
def mydata_2003_jan() -> pd.DataFrame:
    return selectByDate(load_mydata(), year=2003, month=1)


@pytest.fixture(scope="module")
def mydata_2003_q1() -> pd.DataFrame:
    return selectByDate(load_mydata(), year=2003, month=[1, 2, 3])


@pytest.fixture(scope="module")
def syn_eval() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 500
    obs = rng.uniform(5.0, 100.0, size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="h", tz="GMT"),
            "obs": obs,
            "mod": obs + rng.normal(0.0, 5.0, size=n),
            "mod2": obs * 1.1 + rng.normal(0.0, 12.0, size=n),
            "model": np.repeat(["A", "B"], n // 2),
        }
    )


# =============================================================================
# calendarPlot
# =============================================================================


def test_calendar_plot_structure_and_grid(mydata_2003: pd.DataFrame) -> None:
    cp = calendarPlot(mydata_2003, pollutant="o3", year=2003, plot=False)
    assert is_openair(cp)
    assert isinstance(cp, OpenairResult)
    assert isinstance(cp.plot, matplotlib.figure.Figure)
    assert isinstance(cp.data, pd.DataFrame)

    for col in ("x", "y", "conc.mat", "date.mat", "date"):
        assert col in cp.data.columns

    assert set(cp.data["x"].unique()).issubset({1, 2, 3, 4, 5, 6, 7})
    assert set(cp.data["y"].unique()).issubset({1, 2, 3, 4, 5, 6})

    non_na_dates = cp.data["date"].dropna()
    assert (pd.to_datetime(non_na_dates).dt.year == 2003).all()
    assert cp.data["cuts"].nunique(dropna=True) == 12

    daily = timeAverage(mydata_2003, avg_time="day", progress=False)
    obs_min, obs_max = daily["o3"].min(), daily["o3"].max()
    non_na_conc = cp.data["conc.mat"].dropna()
    assert (non_na_conc >= obs_min - 1e-9).all()
    assert (non_na_conc <= obs_max + 1e-9).all()
    cp.close()


def test_calendar_plot_months_stats_annotate_breaks_remove_empty(
    mydata_2003: pd.DataFrame, mydata_2003_jan: pd.DataFrame
) -> None:
    cp_months = calendarPlot(mydata_2003, pollutant="o3", year=2003, month=[1, 6], plot=False)
    non_na = pd.to_datetime(cp_months.data["date"].dropna())
    assert set(non_na.dt.month.unique()).issubset({1, 6})
    cp_months.close()

    cp_max = calendarPlot(mydata_2003_jan, pollutant="o3", year=2003, month=1, statistic="max", plot=False)
    cp_mean = calendarPlot(mydata_2003_jan, pollutant="o3", year=2003, month=1, statistic="mean", plot=False)
    mask = cp_max.data["conc.mat"].notna() & cp_mean.data["conc.mat"].notna()
    assert (cp_max.data.loc[mask, "conc.mat"] >= cp_mean.data.loc[mask, "conc.mat"] - 1e-12).all()
    cp_max.close()
    cp_mean.close()

    for ann in ("date", "value", "none"):
        res = calendarPlot(mydata_2003_jan, pollutant="o3", year=2003, month=1, annotate=ann, plot=False)
        assert len(res.plot.axes) >= 1
        res.close()

    cp_wf = calendarPlot(mydata_2003_jan, pollutant="o3", year=2003, month=1, windflow=True, plot=False)
    assert isinstance(cp_wf.plot, matplotlib.figure.Figure)
    cp_wf.close()

    cp_cat = calendarPlot(
        mydata_2003_jan,
        pollutant="o3",
        year=2003,
        month=1,
        breaks=[0, 40, 80, 200],
        labels=["low", "mid", "high"],
        plot=False,
    )
    assert isinstance(cp_cat.data["conc.mat"].dtype, pd.CategoricalDtype)
    assert set(cp_cat.data["conc.mat"].cat.categories) == {"low", "mid", "high"}
    cp_cat.close()

    sparse = selectByDate(mydata_2003, year=2003, month=[1, 6])
    cp_rm = calendarPlot(sparse, pollutant="o3", year=2003, remove_empty=True, plot=False)
    cp_keep = calendarPlot(sparse, pollutant="o3", year=2003, remove_empty=False, plot=False)
    assert len(cp_rm.data) <= len(cp_keep.data)
    cp_rm.close()
    cp_keep.close()


def test_calendar_plot_validation_and_r_parity(mydata_2003: pd.DataFrame, mydata_2003_jan: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="at most 2"):
        calendarPlot(mydata_2003, pollutant="o3", year=2003, type=["month", "season", "year"], plot=False)

    with pytest.raises(ValueError, match="month"):
        calendarPlot(mydata_2003, pollutant="o3", year=2003, type=["season", "year"], plot=False)

    with pytest.raises(ValueError, match="w_shift"):
        calendarPlot(mydata_2003_jan, pollutant="o3", year=2003, month=1, w_shift=7, plot=False)

    with pytest.raises(ValueError, match="No data"):
        calendarPlot(mydata_2003, pollutant="o3", year=1900, plot=False)

    # Numerical parity with R openair::calendarPlot for Jan 2003
    py_res = calendarPlot(mydata_2003_jan, pollutant="o3", year=2003, month=1, plot=False)
    r_df = r_csv_to_df(
        """
        dat1 <- selectByDate(mydata, year = 2003, month = 1)
        cp <- calendarPlot(dat1, pollutant = "o3", year = 2003, month = 1, plot = FALSE)
        write.csv(cp$data[, c("x", "y", "conc.mat", "date.mat", "dateColour")], row.names = FALSE)
        """
    )
    assert len(py_res.data) == len(r_df)
    np.testing.assert_array_equal(py_res.data["x"].to_numpy(), r_df["x"].to_numpy())
    np.testing.assert_array_equal(py_res.data["y"].to_numpy(), r_df["y"].to_numpy())
    np.testing.assert_array_equal(py_res.data["date.mat"].to_numpy(), r_df["date.mat"].to_numpy())
    assert py_res.data["dateColour"].tolist() == r_df["dateColour"].tolist()
    np.testing.assert_allclose(py_res.data["conc.mat"].to_numpy(), r_df["conc.mat"].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    py_res.close()


# =============================================================================
# scatterPlot
# =============================================================================


def test_scatter_plot_methods_and_conditioning(mydata_2003_jan: pd.DataFrame) -> None:
    dat_day = timeAverage(mydata_2003_jan, avg_time="day", progress=False)

    sp_def = scatterPlot(mydata_2003_jan, x="nox", y="no2", plot=False)
    assert is_openair(sp_def)
    assert isinstance(sp_def.plot, matplotlib.figure.Figure)
    assert {"nox", "no2"}.issubset(sp_def.data.columns)
    assert len(sp_def.data) == len(mydata_2003_jan)
    assert sp_def.fit is None
    sp_def.close()

    sp_z = scatterPlot(mydata_2003_jan, x="nox", y="no2", z="o3", plot=False)
    assert "o3" in sp_z.data.columns
    sp_z.close()

    sp_grp = scatterPlot(mydata_2003_jan, x="nox", y="no2", group="weekend", plot=False)
    assert "weekend" in sp_grp.data.columns
    sp_grp.close()

    with pytest.raises(ValueError, match="group"):
        scatterPlot(mydata_2003_jan, x="nox", y="no2", group="weekend", type="weekend", plot=False)

    sp_type = scatterPlot(mydata_2003_jan, x="nox", y="no2", type="season", plot=False)
    assert "season" in sp_type.data.columns
    sp_type.close()

    sp_avg = scatterPlot(mydata_2003_jan, x="nox", y="no2", avg_time="day", plot=False)
    assert 1 < len(sp_avg.data) <= 31
    sp_avg.close()

    for m, kw in [
        ("hexbin", {"data": mydata_2003_jan}),
        ("density", {"data": mydata_2003_jan}),
        ("level", {"data": dat_day, "z": "o3"}),
        ("level", {"data": dat_day, "z": "o3", "smooth": True}),
    ]:
        res = scatterPlot(kw["data"], x="nox", y="no2", z=kw.get("z"), method=m, smooth=kw.get("smooth", False), plot=False)
        assert is_openair(res)
        assert isinstance(res.plot, matplotlib.figure.Figure)
        res.close()

    with pytest.raises(ValueError, match="z"):
        scatterPlot(dat_day, x="nox", y="no2", method="level", plot=False)

    with pytest.raises(ValueError, match="method"):
        scatterPlot(mydata_2003_jan, x="nox", y="no2", method="violin", plot=False)

    sp_lx = scatterPlot(mydata_2003_jan, x="nox", y="no2", log_x=True, plot=False)
    assert (sp_lx.data["nox"].dropna() > 0).all()
    sp_lx.close()

    sp_ly = scatterPlot(mydata_2003_jan, x="nox", y="no2", log_y=True, plot=False)
    assert (sp_ly.data["no2"].dropna() > 0).all()
    sp_ly.close()

    # Date x-axis formatting
    sp_date = scatterPlot(
        dat_day, x="date", y="nox", date_format="%d %b", date_breaks="1 week", mod_line=False, plot=False
    )
    sp_date.plot.canvas.draw()
    lbls = [t.get_text() for t in sp_date.plot.axes[0].get_xticklabels() if t.get_text()]
    assert len(lbls) > 0
    assert all("Jan" in lbl for lbl in lbls)
    sp_date.close()


def test_scatter_plot_linear_fit_and_r_parity(mydata_2003_jan: pd.DataFrame) -> None:
    py_fit_res = scatterPlot(mydata_2003_jan, x="nox", y="no2", linear=True, plot=False)
    assert py_fit_res.fit is not None
    assert list(py_fit_res.fit.columns) == ["intercept", "intercept.se", "slope", "slope.se", "r.squared", "n"]

    r_fit = r_json(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        sp <- scatterPlot(dat, x = "nox", y = "no2", linear = TRUE, plot = FALSE)
        cat(.pyoa_to_json(sp$fit))
        """
    )
    for col in ("intercept", "intercept.se", "slope", "slope.se", "r.squared"):
        np.testing.assert_allclose(py_fit_res.fit[col].iloc[0], r_fit[col], rtol=1e-7, atol=1e-7)
    assert int(py_fit_res.fit["n"].iloc[0]) == int(r_fit["n"])
    py_fit_res.close()

    py_grp_fit = scatterPlot(
        mydata_2003_jan, x="nox", y="no2", type="weekend", group="ws", linear=True, plot=False
    )
    assert py_grp_fit.fit is not None
    assert {"weekend", "ws"}.issubset(py_grp_fit.fit.columns)
    assert len(py_grp_fit.fit) == len(py_grp_fit.fit[["weekend", "ws"]].drop_duplicates())
    assert len(py_grp_fit.fit) > 1
    py_grp_fit.close()

    py_hb_fit = scatterPlot(mydata_2003_jan, x="nox", y="no2", method="hexbin", linear=True, plot=False)
    assert py_hb_fit.fit is not None
    assert len(py_hb_fit.fit) == 1
    py_hb_fit.close()


# =============================================================================
# distPlot & corPlot
# =============================================================================


def test_dist_plot_methods_and_wd_layout(mydata_2003_q1: pd.DataFrame) -> None:
    out_wd = distPlot(mydata_2003_q1, pollutant="nox", type="wd", plot=False)
    assert is_openair(out_wd)
    assert isinstance(out_wd.plot, matplotlib.figure.Figure)
    assert len(out_wd.plot.axes) == 8
    out_wd.close()

    for m in ("histogram", "freqpoly", "density", "ecdf"):
        res = distPlot(mydata_2003_q1, pollutant="nox", method=m, group="season", plot=False)
        assert is_openair(res)
        assert isinstance(res.plot, matplotlib.figure.Figure)
        res.close()

    out_multi = distPlot(mydata_2003_q1, pollutant=["nox", "no2"], method="density", log=True, plot=False)
    assert len(out_multi.plot.axes) == 2
    out_multi.close()


def test_cor_plot_structure_and_r_parity(mydata_2003_jan: pd.DataFrame) -> None:
    res = corPlot(mydata_2003_jan, plot=False)
    res_dendro = corPlot(mydata_2003_jan, plot=False, dendrogram=True)
    res_noclust = corPlot(mydata_2003_jan, plot=False, cluster=False)

    assert is_openair(res)
    assert isinstance(res.plot, matplotlib.figure.Figure)
    assert isinstance(res_dendro.plot, matplotlib.figure.Figure)
    assert {"row", "col", "cor", "pval"}.issubset(res.data.columns)

    assert (res.data["cor"].dropna() >= -1.0 - 1e-12).all()
    assert (res.data["cor"].dropna() <= 1.0 + 1e-12).all()
    assert (res.data["pval"].dropna() >= 0.0).all()
    assert (res.data["pval"].dropna() <= 1.0).all()

    diag = res.data[res.data["row"] == res.data["col"]]
    np.testing.assert_allclose(diag["cor"], 1.0, atol=1e-10)

    merged = res.data.merge(res.data, left_on=["row", "col"], right_on=["col", "row"], suffixes=("_xy", "_yx"))
    np.testing.assert_allclose(merged["cor_xy"], merged["cor_yx"], atol=1e-10)

    assert res.clust is not None
    assert res_noclust.clust is None

    no_diag = corPlot(mydata_2003_jan, plot=False, diagonal=False)
    assert (no_diag.data["row"] != no_diag.data["col"]).all()
    assert len(no_diag.data) < len(res.data)

    limited = corPlot(mydata_2003_jan, pollutants=["no2", "o3", "pm10"], plot=False)
    assert len(limited.data) < len(res.data)
    assert set(limited.data["row"].unique()) == {"no2", "o3", "pm10"}

    spearman = corPlot(mydata_2003_jan, method="spearman", plot=False)
    assert not np.allclose(res.data["cor"], spearman.data["cor"])

    with pytest.raises(ValueError, match="two"):
        corPlot(mydata_2003_jan[["date", "no2"]], plot=False)

    with pytest.raises(ValueError, match="type"):
        corPlot(mydata_2003_jan, type=["season", "daylight"], plot=False)

    # Parity check against R corPlot
    r_df = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        cr <- corPlot(dat, pollutants = c("nox", "no2", "o3", "pm10"), cluster = FALSE, plot = FALSE)
        write.csv(cr$data[, c("row", "col", "cor", "pval")], row.names = FALSE)
        """
    )
    py_sub = corPlot(mydata_2003_jan, pollutants=["nox", "no2", "o3", "pm10"], cluster=False, plot=False)
    chk = py_sub.data.merge(r_df, on=["row", "col"], suffixes=("_py", "_r"))
    assert len(chk) == len(r_df)
    np.testing.assert_allclose(chk["cor_py"], chk["cor_r"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(chk["pval_py"], chk["pval_r"], rtol=1e-5, atol=1e-7)

    for obj in (res, res_dendro, res_noclust, no_diag, limited, spearman, py_sub):
        obj.close()


# =============================================================================
# TaylorDiagram & conditionalQuantile
# =============================================================================


def test_taylor_diagram_stats_and_r_parity(syn_eval: pd.DataFrame) -> None:
    td = TaylorDiagram(syn_eval, obs="obs", mod="mod", plot=False)
    assert is_openair(td)
    assert isinstance(td.plot, matplotlib.figure.Figure)
    assert {"R", "sd.obs", "sd.mod"}.issubset(td.data.columns)
    assert (td.data["R"] >= -1.0).all() and (td.data["R"] <= 1.0).all()
    assert np.isclose(td.data["R"].iloc[0], syn_eval["obs"].corr(syn_eval["mod"]))
    assert np.isclose(td.data["sd.obs"].iloc[0], syn_eval["obs"].std(ddof=1))
    assert np.isclose(td.data["sd.mod"].iloc[0], syn_eval["mod"].std(ddof=1))
    td.close()

    td_norm = TaylorDiagram(syn_eval, obs="obs", mod="mod", normalise=True, plot=False)
    assert np.isclose(td_norm.data["sd.obs"].iloc[0], 1.0)
    assert np.isclose(td_norm.data["sd.mod"].iloc[0], syn_eval["mod"].std(ddof=1) / syn_eval["obs"].std(ddof=1))
    td_norm.close()

    td_grp = TaylorDiagram(syn_eval, obs="obs", mod="mod", group="model", plot=False)
    assert len(td_grp.data) == 2
    assert "model" in td_grp.data.columns
    td_grp.close()

    with pytest.raises(ValueError, match="group"):
        TaylorDiagram(syn_eval, obs="obs", mod="mod", group="model", type="model", plot=False)

    td_two = TaylorDiagram(syn_eval, obs="obs", mod=["mod", "mod2"], plot=False)
    assert "taylor_mod_id" in td_two.data.columns
    assert set(td_two.data["taylor_mod_id"].cat.categories) == {"mod", "mod2"}
    assert len(td_two.data) == 2
    td_two.close()

    td_wk = TaylorDiagram(syn_eval, obs="obs", mod="mod", type="weekend", plot=False)
    assert len(td_wk.data) == 2
    assert "weekend" in td_wk.data.columns
    td_wk.close()

    # Parity check against R TaylorDiagram on mydata
    dat_jan = selectByDate(load_mydata(), year=2003, month=1)
    py_td = TaylorDiagram(dat_jan, obs="nox", mod="no2", group="weekend", plot=False)
    r_td_df = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        td <- TaylorDiagram(dat, obs = "nox", mod = "no2", group = "weekend", plot = FALSE)
        write.csv(td$data[, c("weekend", "R", "sd.obs", "sd.mod")], row.names = FALSE)
        """
    )
    m_td = py_td.data.merge(r_td_df, on="weekend", suffixes=("_py", "_r"))
    np.testing.assert_allclose(m_td["R_py"], m_td["R_r"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(m_td["sd.obs_py"], m_td["sd.obs_r"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(m_td["sd.mod_py"], m_td["sd.mod_r"], rtol=1e-7, atol=1e-7)
    py_td.close()


def test_conditional_quantile_structure_and_r_parity(syn_eval: pd.DataFrame) -> None:
    cq = conditionalQuantile(syn_eval, obs="obs", mod="mod", bins=15, plot=False)
    assert is_openair(cq)
    assert isinstance(cq.plot, matplotlib.figure.Figure)
    assert isinstance(cq.data, pd.DataFrame)
    assert "cq" in cq.data.columns

    inner = cq.data["cq"].iloc[0]
    assert set(inner.keys()) == {"quant", "hist", "obs_range"}
    q = inner["quant"]
    h = inner["hist"]
    assert isinstance(q, pd.DataFrame)
    assert isinstance(h, pd.DataFrame)

    lo_all = min(syn_eval["obs"].min(), syn_eval["mod"].min())
    hi_all = max(syn_eval["obs"].max(), syn_eval["mod"].max())
    assert (q["x"] >= lo_all).all() and (q["x"] <= hi_all).all()

    ok = q["q1"].notna() & q["med"].notna() & q["q2"].notna()
    assert (q.loc[ok, "q1"] <= q.loc[ok, "med"]).all()
    assert (q.loc[ok, "med"] <= q.loc[ok, "q2"]).all()

    ok_lo = q["q3"].notna() & q["q1"].notna()
    ok_hi = q["q2"].notna() & q["q4"].notna()
    assert (q.loc[ok_lo, "q3"] <= q.loc[ok_lo, "q1"]).all()
    assert (q.loc[ok_hi, "q2"] <= q.loc[ok_hi, "q4"]).all()

    non_na = q["med"].notna()
    assert (np.abs(q.loc[non_na, "med"] - q.loc[non_na, "x"]) < 15.0).all()

    assert {"x", "count", "hist_type"}.issubset(h.columns)
    assert set(h["hist_type"].unique()) == {"predicted", "observed"}
    assert (h["count"] >= 0).all()
    assert (h["count"] == np.floor(h["count"])).all()

    cq_coarse = conditionalQuantile(syn_eval, obs="obs", mod="mod", bins=10, plot=False)
    cq_fine = conditionalQuantile(syn_eval, obs="obs", mod="mod", bins=20, plot=False)
    assert len(cq_coarse.data["cq"].iloc[0]["quant"]) < len(cq_fine.data["cq"].iloc[0]["quant"])

    cq_strict = conditionalQuantile(syn_eval, obs="obs", mod="mod", bins=15, min_bin=[200, 400], plot=False)
    assert cq_strict.data["cq"].iloc[0]["quant"]["q1"].isna().sum() >= q["q1"].isna().sum()

    cq_wk = conditionalQuantile(syn_eval, obs="obs", mod="mod", bins=10, type="weekend", plot=False)
    assert "weekend" in cq_wk.data.columns
    assert len(cq_wk.data) == 2

    with pytest.raises(ValueError, match="at most 2"):
        conditionalQuantile(syn_eval, obs="obs", mod="mod", type=["season", "weekend", "year"], plot=False)

    # Parity check against R conditionalQuantile on mydata
    dat_jan = selectByDate(load_mydata(), year=2003, month=1)
    py_cq = conditionalQuantile(dat_jan, obs="nox", mod="no2", bins=15, min_bin=[10, 20], plot=False)
    r_q = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        cq <- conditionalQuantile(dat, obs = "nox", mod = "no2", bins = 15, min.bin = c(10, 20), plot = FALSE)
        write.csv(cq$data$cq[[1]]$quant, row.names = FALSE)
        """
    )
    r_h = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        cq <- conditionalQuantile(dat, obs = "nox", mod = "no2", bins = 15, min.bin = c(10, 20), plot = FALSE)
        write.csv(cq$data$cq[[1]]$hist, row.names = FALSE)
        """
    )
    py_q = py_cq.data["cq"].iloc[0]["quant"]
    np.testing.assert_allclose(py_q["x"], r_q["x"], rtol=1e-7, atol=1e-7)
    for col in ("med", "q1", "q2", "q3", "q4"):
        np.testing.assert_allclose(py_q[col].to_numpy(), r_q[col].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)

    py_h = py_cq.data["cq"].iloc[0]["hist"]
    np.testing.assert_array_equal(py_h["count"].to_numpy(), r_h["count"].to_numpy())

    for obj in (cq, cq_coarse, cq_fine, cq_strict, cq_wk, py_cq):
        obj.close()


def test_additional_options_and_rendering(
    tmp_path, mydata_2003: pd.DataFrame, mydata_2003_jan: pd.DataFrame, syn_eval: pd.DataFrame
) -> None:
    # calendarPlot with type + w_shift=2 parity vs R
    py_cal_w2 = calendarPlot(mydata_2003_jan, pollutant="o3", year=2003, month=1, w_shift=2, plot=True)
    r_cal_w2 = r_csv_to_df(
        """
        dat1 <- selectByDate(mydata, year = 2003, month = 1)
        cp <- calendarPlot(dat1, pollutant = "o3", year = 2003, month = 1, w.shift = 2, plot = FALSE)
        write.csv(cp$data[, c("x", "y", "conc.mat", "date.mat")], row.names = FALSE)
        """
    )
    np.testing.assert_allclose(
        py_cal_w2.data["conc.mat"].to_numpy(), r_cal_w2["conc.mat"].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True
    )
    np.testing.assert_array_equal(py_cal_w2.data["date.mat"].to_numpy(), r_cal_w2["date.mat"].to_numpy())
    cal_png = tmp_path / "cal.png"
    py_cal_w2.save(str(cal_png))
    assert cal_png.stat().st_size > 1000
    py_cal_w2.close()

    cal_two = calendarPlot(mydata_2003_jan, pollutant="o3", year=2003, month=1, type=["month", "weekend"], plot=False)
    assert len(cal_two.plot.axes) >= 2
    cal_two.close()

    # scatterPlot smooth, mod_line, windflow, ref lines, and group fit parity
    sp_extra = scatterPlot(
        mydata_2003_jan.iloc[:150],
        x="nox",
        y="no2",
        smooth=True,
        mod_line=True,
        windflow=True,
        ref_x=50,
        ref_y=30,
        plot=True,
    )
    sp_png = tmp_path / "scatter.png"
    sp_extra.save(str(sp_png))
    assert sp_png.stat().st_size > 1000
    sp_extra.close()

    py_grp = scatterPlot(mydata_2003_jan, x="nox", y="no2", type="weekend", group="ws", linear=True, plot=False)
    r_grp = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        sp <- scatterPlot(dat, x = "nox", y = "no2", type = "weekend", group = "ws", linear = TRUE, plot = FALSE)
        write.csv(sp$fit, row.names = FALSE)
        """
    )
    assert py_grp.fit is not None
    assert len(py_grp.fit) == len(r_grp)
    np.testing.assert_allclose(
        np.sort(py_grp.fit["slope"].to_numpy()), np.sort(r_grp["slope"].to_numpy()), rtol=1e-6, atol=1e-6
    )
    py_grp.close()

    # distPlot fill/dodge & save
    dp = distPlot(mydata_2003_jan, pollutant="nox", group="weekend", position="fill", binwidth=25, plot=True)
    dp_png = tmp_path / "dist.png"
    dp.save(str(dp_png))
    assert dp_png.stat().st_size > 1000
    dp.close()

    # corPlot triangles, annotate modes, type, & save
    cp_lo = corPlot(mydata_2003_jan, pollutants=["nox", "no2", "o3", "pm10"], triangle="lower", annotate="stars", plot=True)
    assert len(cp_lo.data) == 10
    cp_png = tmp_path / "cor.png"
    cp_lo.save(str(cp_png))
    assert cp_png.stat().st_size > 1000
    cp_lo.close()

    cp_type = corPlot(mydata_2003_jan, pollutants=["nox", "no2", "o3"], type="weekend", triangle="upper", annotate="signif", plot=False)
    assert "weekend" in cp_type.data.columns
    cp_type.close()

    # TaylorDiagram two-quadrant (negative R), two-group, & save
    neg_df = syn_eval.copy()
    neg_df["mod"] = -neg_df["obs"] + 100.0
    td_neg = TaylorDiagram(neg_df, obs="obs", mod="mod", pos_cor=False, plot=True)
    assert td_neg.data["R"].iloc[0] < 0
    td_png = tmp_path / "taylor.png"
    td_neg.save(str(td_png))
    assert td_png.stat().st_size > 1000
    td_neg.close()

    td_2g = TaylorDiagram(syn_eval, obs="obs", mod="mod", group=["model", "weekend"], normalise=True, plot=False)
    assert {"model", "weekend"}.issubset(td_2g.data.columns)
    td_2g.close()

    # conditionalQuantile save
    cq_s = conditionalQuantile(syn_eval, obs="obs", mod="mod", bins=12, plot=True)
    cq_png = tmp_path / "cq.png"
    cq_s.save(str(cq_png))
    assert cq_png.stat().st_size > 1000
    cq_s.close()
