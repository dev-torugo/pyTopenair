"""Tests and live R parity checks for timePlot, timeProp, variationPlot, and timeVariation."""

from __future__ import annotations

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from pytopenair.core.generics import OpenairResult, is_openair, results
from pytopenair.data import load_mydata
from pytopenair.plots.time_plot import timePlot, timeProp
from pytopenair.plots.time_variation import timeVariation, variationPlot
from pytopenair.utils.select_by_date import selectByDate
from pytopenair.utils.split_by_date import splitByDate
from tests.conftest import r_csv_to_df


@pytest.fixture(scope="module")
def dat_jan() -> pd.DataFrame:
    return selectByDate(load_mydata(), year=2003, month=1)


@pytest.fixture(scope="module")
def dat_q1() -> pd.DataFrame:
    return selectByDate(load_mydata(), year=2003, month=[1, 2, 3])


@pytest.fixture(scope="module")
def dat_3yr() -> pd.DataFrame:
    return selectByDate(load_mydata(), year=[2001, 2002, 2003])


# =============================================================================
# timePlot
# =============================================================================


def test_time_plot_structure_and_options(dat_jan: pd.DataFrame, dat_3yr: pd.DataFrame, tmp_path) -> None:
    tp = timePlot(dat_jan, pollutant="nox", plot=False)
    assert is_openair(tp)
    assert isinstance(tp, OpenairResult)
    assert isinstance(tp.plot, matplotlib.figure.Figure)
    assert isinstance(tp.data, pd.DataFrame)
    assert {"date", "variable", "value"}.issubset(tp.data.columns)
    assert len(tp.data) == len(dat_jan)
    out_png = tmp_path / "tp.png"
    tp.save(str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 0
    tp.close()

    # Multiple pollutants
    tp_multi = timePlot(dat_jan, pollutant=["nox", "no2"], plot=False)
    assert len(tp_multi.data) == 2 * len(dat_jan)
    assert set(tp_multi.data["variable"].cat.categories) == {"nox", "no2"}
    assert len(tp_multi.plot.axes) == 2
    tp_multi.close()

    # group = True
    tp_grp = timePlot(dat_jan, pollutant=["nox", "no2"], group=True, plot=False)
    assert len(tp_grp.data) == 2 * len(dat_jan)
    assert len(tp_grp.plot.axes) == 1
    tp_grp.close()

    # group as column name
    d_a = dat_jan[["date", "nox"]].copy()
    d_a["site"] = "A"
    d_b = dat_jan[["date", "nox"]].copy()
    d_b["nox"] = d_b["nox"] * 1.2
    d_b["site"] = "B"
    dat_long = pd.concat([d_a, d_b], ignore_index=True)
    tp_site = timePlot(dat_long, pollutant="nox", group="site", plot=False)
    assert "site" in tp_site.data.columns
    assert set(tp_site.data["site"].unique()) == {"A", "B"}
    tp_site.close()

    # avg_time
    tp_day = timePlot(dat_jan, pollutant="nox", avg_time="day", plot=False)
    assert 1 < len(tp_day.data) <= 31
    tp_day.close()

    tp_mon = timePlot(dat_3yr, pollutant="nox", avg_time="month", plot=False)
    assert len(tp_mon.data) == 36
    tp_mon.close()

    # normalise
    tp_norm = timePlot(dat_jan, pollutant="nox", normalise="mean", plot=False)
    assert abs(float(tp_norm.data["value"].mean()) - 1.0) < 1e-9
    tp_norm.close()

    tp_date = timePlot(dat_3yr, pollutant="nox", normalise="1/1/2003", plot=False)
    target = pd.Timestamp("2003-01-01", tz="GMT")
    idx_closest = (pd.to_datetime(tp_date.data["date"]) - target).abs().idxmin()
    assert abs(float(tp_date.data.loc[idx_closest, "value"]) - 100.0) < 1e-6
    tp_date.close()

    # type conditioning, stack, step, log, smooth, windflow, ref lines
    tp_type = timePlot(dat_jan, pollutant="nox", type="weekend", plot=False)
    assert "weekend" in tp_type.data.columns
    assert len(tp_type.plot.axes) == 2
    tp_type.close()

    tp_stack = timePlot(dat_3yr, pollutant="nox", avg_time="month", stack=True, plot=False)
    assert "year" in tp_stack.data.columns
    assert len(tp_stack.plot.axes) == 3
    tp_stack.close()

    tp_feat = timePlot(
        dat_jan,
        pollutant="nox",
        avg_time="day",
        step="vh",
        log=True,
        date_pad=True,
        windflow=True,
        smooth=True,
        smooth_k=6,
        ci=True,
        ref_x="2003-01-15",
        ref_y=100,
        theme="dark",
        plot=False,
    )
    assert isinstance(tp_feat.plot, matplotlib.figure.Figure)
    tp_feat.plot.canvas.draw()
    tp_feat.close()


def test_time_plot_validation(dat_jan: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="percentile"):
        timePlot(dat_jan, pollutant=["nox", "no2"], avg_time="day", percentile=[5, 95], plot=False)

    with pytest.raises(KeyError, match="not found"):
        timePlot(dat_jan, pollutant="nox", group="not_a_column", plot=False)

    with pytest.raises(ValueError, match="at most 2"):
        timePlot(dat_jan, pollutant="nox", type=["season", "weekend", "year"], plot=False)

    with pytest.raises(ValueError, match="stack"):
        timePlot(dat_jan, pollutant="nox", stack=True, type=["season", "weekend"], plot=False)


def test_time_plot_r_parity(dat_jan: pd.DataFrame, dat_3yr: pd.DataFrame) -> None:
    # Daily averages parity
    py_day = timePlot(dat_jan, pollutant=["nox", "no2"], avg_time="day", plot=False)
    r_day = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        tp <- timePlot(dat, pollutant = c("nox", "no2"), avg.time = "day", plot = FALSE)
        tp$data$date <- format(tp$data$date, "%Y-%m-%d %H:%M:%S")
        write.csv(tp$data[, c("date", "variable", "value")], row.names = FALSE)
        """
    )
    py_cmp = py_day.data.copy()
    py_cmp["date_str"] = pd.to_datetime(py_cmp["date"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    py_cmp["variable"] = py_cmp["variable"].astype(str)
    py_cmp = py_cmp.sort_values(["date_str", "variable"]).reset_index(drop=True)
    r_day = r_day.sort_values(["date", "variable"]).reset_index(drop=True)
    assert py_cmp["date_str"].tolist() == r_day["date"].tolist()
    assert py_cmp["variable"].tolist() == r_day["variable"].tolist()
    np.testing.assert_allclose(py_cmp["value"].to_numpy(), r_day["value"].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    py_day.close()

    # Multiple percentiles parity
    py_pct = timePlot(dat_jan, pollutant="nox", avg_time="day", percentile=[5, 95], plot=False)
    r_pct = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        tp <- timePlot(dat, pollutant = "nox", avg.time = "day", percentile = c(5, 95), plot = FALSE)
        tp$data$date <- format(tp$data$date, "%Y-%m-%d %H:%M:%S")
        write.csv(tp$data[, c("date", "variable", "value")], row.names = FALSE)
        """
    )
    py_p = py_pct.data.copy()
    py_p["date_str"] = pd.to_datetime(py_p["date"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    py_p["variable"] = py_p["variable"].astype(str)
    py_p = py_p.sort_values(["date_str", "variable"]).reset_index(drop=True)
    r_pct = r_pct.sort_values(["date", "variable"]).reset_index(drop=True)
    assert py_p["variable"].tolist() == r_pct["variable"].tolist()
    np.testing.assert_allclose(py_p["value"].to_numpy(), r_pct["value"].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    py_pct.close()

    # Normalise by date parity
    py_nd = timePlot(dat_3yr, pollutant="nox", normalise="1/1/2003", plot=False)
    r_nd = r_csv_to_df(
        """
        dat3 <- selectByDate(mydata, year = 2001:2003)
        tp <- timePlot(dat3, pollutant = "nox", normalise = "1/1/2003", plot = FALSE)
        write.csv(data.frame(value = tp$data$value[1:200]), row.names = FALSE)
        """
    )
    np.testing.assert_allclose(
        py_nd.data["value"].iloc[:200].to_numpy(),
        r_nd["value"].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )
    py_nd.close()


# =============================================================================
# timeProp
# =============================================================================


def test_time_prop_structure_and_options(dat_q1: pd.DataFrame, tmp_path) -> None:
    dat = dat_q1[dat_q1["wd"].notna()].copy()
    tp = timeProp(dat, pollutant="so2", proportion="wd", avg_time="month", plot=False)
    assert is_openair(tp)
    assert isinstance(tp.plot, matplotlib.figure.Figure)
    assert isinstance(tp.data, pd.DataFrame)
    assert {"xleft", "xright", "date", "wd", "var2", "var2lag", "Var1"}.issubset(tp.data.columns)

    non_zero = tp.data[tp.data["Var1"] > 0]
    assert (non_zero["var2lag"] < non_zero["var2"]).all()
    assert (tp.data["xleft"] < tp.data["xright"]).all()
    assert (tp.data["Var1"].dropna() >= 0).all()
    assert isinstance(tp.data["wd"].dtype, pd.CategoricalDtype)
    assert len(tp.data["wd"].cat.categories) == 8

    out_png = tmp_path / "tprop.png"
    tp.save(str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 0
    tp.close()

    # normalise = TRUE
    tp_norm = timeProp(dat, pollutant="so2", proportion="wd", avg_time="month", normalise=True, plot=False)
    totals = tp_norm.data.groupby("date", observed=True)["Var1"].sum()
    assert ((totals - 100.0).abs() < 0.01).all()
    tp_norm.close()

    # avg_time = 'day'
    tp_day = timeProp(dat, pollutant="so2", proportion="wd", avg_time="day", plot=False)
    assert tp_day.data["date"].nunique() > tp.data["date"].nunique()
    tp_day.close()

    # numeric proportion -> quantile bins
    tp_ws = timeProp(dat, pollutant="so2", proportion="ws", avg_time="month", plot=False)
    assert isinstance(tp_ws.data["ws"].dtype, pd.CategoricalDtype)
    assert len(tp_ws.data["ws"].cat.categories) <= 4
    tp_ws.close()

    # proportion = None
    tp_none = timeProp(dat, pollutant="so2", proportion=None, avg_time="month", plot=False)
    assert len(tp_none.data) == 3
    tp_none.close()

    # type conditioning
    tp_type = timeProp(dat, pollutant="so2", proportion="wd", avg_time="month", type="weekend", plot=False)
    assert "weekend" in tp_type.data.columns
    assert len(tp_type.plot.axes) == 2
    tp_type.close()

    # error if avg_time and type both season
    with pytest.raises(ValueError, match="season"):
        timeProp(dat, pollutant="so2", avg_time="season", type="season", plot=False)


def test_time_prop_r_parity(dat_q1: pd.DataFrame) -> None:
    dat = dat_q1[dat_q1["wd"].notna()].copy()

    # Monthly wd proportion parity
    py_m = timeProp(dat, pollutant="so2", proportion="wd", avg_time="month", plot=False)
    r_m = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1:3)
        dat <- dat[!is.na(dat$wd), ]
        tp <- timeProp(dat, pollutant = "so2", proportion = "wd", avg.time = "month", plot = FALSE)
        tp$data$xleft <- format(tp$data$xleft, "%Y-%m-%d %H:%M:%S")
        tp$data$xright <- format(tp$data$xright, "%Y-%m-%d %H:%M:%S")
        write.csv(tp$data[, c("xleft", "xright", "wd", "so2", "mean_value", "n", "Var1", "var2", "var2lag")], row.names = FALSE)
        """
    )
    py_df = py_m.data.copy()
    py_df["xleft_s"] = pd.to_datetime(py_df["xleft"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    py_df["xright_s"] = pd.to_datetime(py_df["xright"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    assert len(py_df) == len(r_m)
    assert py_df["xleft_s"].tolist() == r_m["xleft"].tolist()
    assert py_df["xright_s"].tolist() == r_m["xright"].tolist()
    assert py_df["wd"].astype(str).tolist() == r_m["wd"].astype(str).tolist()
    for col in ("so2", "mean_value", "n", "Var1", "var2", "var2lag"):
        np.testing.assert_allclose(py_df[col].to_numpy(), r_m[col].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    py_m.close()

    # Normalised parity
    py_n = timeProp(dat, pollutant="so2", proportion="wd", avg_time="month", normalise=True, plot=False)
    r_n = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1:3)
        dat <- dat[!is.na(dat$wd), ]
        tp <- timeProp(dat, pollutant = "so2", proportion = "wd", avg.time = "month", normalise = TRUE, plot = FALSE)
        write.csv(tp$data[, c("Var1", "var2", "var2lag")], row.names = FALSE)
        """
    )
    for col in ("Var1", "var2", "var2lag"):
        np.testing.assert_allclose(py_n.data[col].to_numpy(), r_n[col].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    py_n.close()

    # Weekly parity
    py_w = timeProp(dat, pollutant="so2", proportion="wd", avg_time="week", plot=False)
    r_w = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1:3)
        dat <- dat[!is.na(dat$wd), ]
        tp <- timeProp(dat, pollutant = "so2", proportion = "wd", avg.time = "week", plot = FALSE)
        tp$data$xleft <- format(tp$data$xleft, "%Y-%m-%d %H:%M:%S")
        write.csv(tp$data[, c("xleft", "wd", "Var1")], row.names = FALSE)
        """
    )
    assert len(py_w.data) == len(r_w)
    assert pd.to_datetime(py_w.data["xleft"]).dt.strftime("%Y-%m-%d %H:%M:%S").tolist() == r_w["xleft"].tolist()
    np.testing.assert_allclose(py_w.data["Var1"].to_numpy(), r_w["Var1"].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    py_w.close()


# =============================================================================
# variationPlot
# =============================================================================


def test_variation_plot_structure_and_options(dat_q1: pd.DataFrame, dat_jan: pd.DataFrame, tmp_path) -> None:
    vp_mean = variationPlot(dat_q1, pollutant="nox", x="hour", B=20, plot=False)
    assert is_openair(vp_mean)
    assert isinstance(vp_mean.plot, matplotlib.figure.Figure)
    assert isinstance(vp_mean.data, pd.DataFrame)
    assert {"x", "group", "mid", "min", "max", "ci", "statistic"}.issubset(vp_mean.data.columns)
    assert (vp_mean.data["statistic"] == "mean").all()
    assert vp_mean.data["x"].dropna().nunique() == 24
    ok = vp_mean.data[["mid", "min", "max"]].notna().all(axis=1)
    assert (vp_mean.data.loc[ok, "mid"] >= vp_mean.data.loc[ok, "min"]).all()
    assert (vp_mean.data.loc[ok, "mid"] <= vp_mean.data.loc[ok, "max"]).all()
    out_png = tmp_path / "vp.png"
    vp_mean.save(str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 0
    vp_mean.close()

    # Median
    vp_med = variationPlot(dat_q1, pollutant="nox", x="hour", statistic="median", plot=False)
    assert (vp_med.data["statistic"] == "median").all()
    assert set(vp_med.data["ci"].unique()) == {0.75, 0.95}
    ok_m = vp_med.data[["mid", "min", "max"]].notna().all(axis=1)
    assert (vp_med.data.loc[ok_m, "mid"] >= vp_med.data.loc[ok_m, "min"]).all()
    assert (vp_med.data.loc[ok_m, "mid"] <= vp_med.data.loc[ok_m, "max"]).all()
    vp_med.close()

    # Normalise
    vp_norm = variationPlot(dat_q1, pollutant="nox", x="hour", normalise=True, B=20, plot=False)
    assert abs(float(vp_norm.data["mid"].mean()) - 1.0) < 0.05
    vp_norm.close()

    # Multiple pollutants & conf_int
    vp_multi = variationPlot(dat_q1, pollutant=["nox", "no2"], x="hour", conf_int=[0.5, 0.95], B=20, plot=False)
    assert list(vp_multi.data["group"].cat.categories) == ["nox", "no2"]
    assert set(vp_multi.data["ci"].unique()) == {0.5, 0.95}
    vp_multi.close()

    # difference = TRUE (pollutants & group)
    vp_diff = variationPlot(dat_q1, pollutant=["nox", "no2"], x="hour", difference=True, B=20, plot=False)
    assert "no2 - nox" in list(vp_diff.data["group"].cat.categories)
    vp_diff.close()

    sp = splitByDate(dat_q1, dates="1/2/2003", labels=["a", "b"])
    vp_diff_grp = variationPlot(sp, pollutant="nox", x="weekday", group="split.by", difference=True, B=20, plot=False)
    assert "b - a" in list(vp_diff_grp.data["group"].cat.categories)
    vp_diff_grp.close()

    # type = "wd" compass layout & 2D faceting
    vp_wd = variationPlot(dat_jan, pollutant="nox", x="hour", type="wd", B=10, plot=False)
    assert len(vp_wd.plot.axes) <= 8
    vp_wd.close()

    vp_2d = variationPlot(dat_q1, pollutant="nox", x="hour", type=["month", "weekend"], B=10, plot=False)
    assert {"type_y", "type_x"}.issubset(vp_2d.data.columns)
    vp_2d.close()

    # windflow
    vp_wf = variationPlot(dat_jan, pollutant="nox", x="hour", B=15, windflow=True, plot=False)
    assert {"ws", "wd"}.issubset(vp_wf.data.columns)
    h0 = dat_jan[pd.to_datetime(dat_jan["date"]).dt.hour == 0]
    u = float((-h0["ws"] * np.sin(np.deg2rad(h0["wd"]))).mean())
    v = float((-h0["ws"] * np.cos(np.deg2rad(h0["wd"]))).mean())
    res0 = vp_wf.data[vp_wf.data["x"] == 0].iloc[0]
    np.testing.assert_allclose(res0["ws"], np.hypot(u, v), rtol=1e-7)
    np.testing.assert_allclose(res0["wd"], (np.degrees(np.arctan2(-u, -v)) % 360.0), rtol=1e-7)
    vp_wf.close()

    # wd as a pollutant (single, multi, and grouped)
    for pols in ("wd", ["nox", "wd"], ["wd", "ws", "nox"]):
        out = variationPlot(dat_jan, pollutant=pols, x="hour", B=10, plot=False)
        exp = [pols] if isinstance(pols, str) else pols
        assert list(out.data["group"].cat.categories) == exp
        out.close()

    wd_dat = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=48, freq="h", tz="GMT"),
            "wd": [350.0, 10.0] * 24,
            "g": ["p"] * 24 + ["q"] * 24,
        }
    )
    for st in ("mean", "median"):
        out_wd = variationPlot(wd_dat, pollutant="wd", x="weekday", group="g", statistic=st, ci=False, B=5, plot=False)
        res_wd = out_wd.data[out_wd.data["mid"].notna()]
        assert res_wd["group"].nunique() == 2
        assert (((res_wd["mid"] + 180.0) % 360.0 - 180.0).abs() < 1e-6).all()
        assert not any(c.endswith(("_u", "_v")) or c == "wd_component" for c in out_wd.data.columns)
        out_wd.close()


def test_variation_plot_validation(dat_jan: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="type"):
        variationPlot(dat_jan, pollutant="nox", x="hour", type=["season", "year", "weekday"], plot=False)

    with pytest.raises(ValueError, match="pollutant"):
        variationPlot(dat_jan, pollutant=["nox", "no2"], x="hour", group="season", plot=False)

    with pytest.raises(ValueError, match="type"):
        variationPlot(dat_jan, pollutant="nox", x="hour", type="nox", plot=False)

    with pytest.raises(ValueError, match="statistic"):
        variationPlot(dat_jan, pollutant="nox", x="hour", statistic="mode", plot=False)

    with pytest.raises(ValueError, match="difference"):
        variationPlot(dat_jan, pollutant=["wd", "nox"], difference=True, plot=False)


def test_variation_plot_r_parity(dat_jan: pd.DataFrame, dat_q1: pd.DataFrame) -> None:
    # Mean parity against live R
    py_vp = variationPlot(dat_jan, pollutant="nox", x="hour", B=500, plot=False)
    r_vp = r_csv_to_df(
        """
        dat1 <- selectByDate(mydata, year = 2003, month = 1)
        vp <- variationPlot(dat1, pollutant = "nox", x = "hour", B = 500, plot = FALSE)
        write.csv(vp$data[, c("x", "mid", "min", "max")], row.names = FALSE)
        """
    )
    py_s = py_vp.data.sort_values("x").reset_index(drop=True)
    r_vp = r_vp.sort_values("x").reset_index(drop=True)
    np.testing.assert_allclose(py_s["mid"].to_numpy(), r_vp["mid"].to_numpy(), rtol=1e-6, atol=1e-6)
    # Bootstrap CIs should match closely (same sample size & distribution)
    np.testing.assert_allclose(py_s["min"].to_numpy(), r_vp["min"].to_numpy(), rtol=0.15, atol=10.0)
    np.testing.assert_allclose(py_s["max"].to_numpy(), r_vp["max"].to_numpy(), rtol=0.15, atol=10.0)
    py_vp.close()

    # wd-as-pollutant manual vector-average parity
    py_wd = variationPlot(dat_jan, pollutant="wd", x="hour", B=20, plot=False)
    py_wds = py_wd.data.sort_values("x").reset_index(drop=True)
    h0 = dat_jan[pd.to_datetime(dat_jan["date"]).dt.hour == 0]
    u0 = float(np.sin(np.deg2rad(h0["wd"])).mean())
    v0 = float(np.cos(np.deg2rad(h0["wd"])).mean())
    np.testing.assert_allclose(py_wds.loc[0, "mid"], np.degrees(np.arctan2(u0, v0)) % 360.0, rtol=1e-7)
    py_wd.close()

    # difference = TRUE parity against live R
    py_diff = variationPlot(dat_q1, pollutant=["nox", "no2"], x="hour", difference=True, B=20, plot=False)
    r_diff = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1:3)
        vp <- variationPlot(dat, pollutant = c("nox", "no2"), x = "hour", difference = TRUE, B = 20, plot = FALSE)
        write.csv(vp$data[, c("x", "group", "mid")], row.names = FALSE)
        """
    )
    py_ds = py_diff.data[py_diff.data["group"] == "no2 - nox"].sort_values("x").reset_index(drop=True)
    r_ds = r_diff[r_diff["group"] == "no2 - nox"].sort_values("x").reset_index(drop=True)
    np.testing.assert_allclose(py_ds["mid"].to_numpy(), r_ds["mid"].to_numpy(), rtol=1e-6, atol=1e-6)
    py_diff.close()

    py_norm = variationPlot(dat_q1, pollutant=["nox", "no2"], x="hour", normalise=True, B=20, plot=False)
    r_norm = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1:3)
        vp <- variationPlot(dat, pollutant = c("nox", "no2"), x = "hour", normalise = TRUE, B = 20, plot = FALSE)
        write.csv(vp$data[, c("x", "group", "mid")], row.names = FALSE)
        """
    )
    py_ns = py_norm.data.assign(group=py_norm.data["group"].astype(str)).sort_values(["group", "x"]).reset_index(drop=True)
    r_norm = r_norm.assign(group=r_norm["group"].astype(str)).sort_values(["group", "x"]).reset_index(drop=True)
    np.testing.assert_allclose(py_ns["mid"].to_numpy(), r_norm["mid"].to_numpy(), rtol=1e-6, atol=1e-6)
    py_norm.close()

    # Median quantiles exact parity against live R
    py_med = variationPlot(dat_q1, pollutant="nox", x="weekday", statistic="median", plot=False)
    r_med = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1:3)
        vp <- variationPlot(dat, pollutant = "nox", x = "weekday", statistic = "median", plot = FALSE)
        write.csv(vp$data[, c("x", "ci", "mid", "min", "max")], row.names = FALSE)
        """
    )
    py_m = py_med.data.copy()
    py_m["x_s"] = py_m["x"].astype(str)
    py_m = py_m.sort_values(["ci", "x_s"]).reset_index(drop=True)
    r_med = r_med.sort_values(["ci", "x"]).reset_index(drop=True)
    assert py_m["x_s"].tolist() == r_med["x"].tolist()
    for col in ("mid", "min", "max"):
        np.testing.assert_allclose(py_m[col].to_numpy(), r_med[col].to_numpy(), rtol=1e-6, atol=1e-6)
    py_med.close()


# =============================================================================
# timeVariation
# =============================================================================


def test_time_variation_structure_and_options(dat_q1: pd.DataFrame, dat_jan: pd.DataFrame, tmp_path) -> None:
    tv = timeVariation(dat_q1, pollutant="nox", B=20, plot=False)
    assert is_openair(tv)
    assert tv.subsets == ["hour.weekday", "hour", "month", "weekday"]
    assert tv.plot["subsets"] == ["hour.weekday", "hour", "month", "weekday"]
    assert tv.data["subsets"] == ["hour.weekday", "hour", "month", "weekday"]
    assert isinstance(tv.main_plot, matplotlib.figure.Figure)
    assert isinstance(tv["main.plot"], matplotlib.figure.Figure)
    assert tv.get_plot("all") is tv.main_plot

    for p in ["hour.weekday", "hour", "month", "weekday"]:
        assert isinstance(tv.plot[p], matplotlib.figure.Figure)
        assert isinstance(tv.data[p], pd.DataFrame)
        assert tv.as_dataframe(p) is tv.data[p]
        d = tv.data[p]
        ok = d[["mid", "min", "max"]].notna().all(axis=1)
        assert (d.loc[ok, "mid"] >= d.loc[ok, "min"]).all()
        assert (d.loc[ok, "mid"] <= d.loc[ok, "max"]).all()

    assert tv.data["hour"]["x"].dropna().nunique() == 24
    assert tv.data["month"]["x"].dropna().nunique() == 12
    assert isinstance(results(tv, subset="hour"), pd.DataFrame)

    main_png = tmp_path / "tv_main.png"
    sub_png = tmp_path / "tv_hour.png"
    tv.save(str(main_png), subset="all")
    tv.save(str(sub_png), subset="hour")
    assert main_png.exists() and main_png.stat().st_size > 0
    assert sub_png.exists() and sub_png.stat().st_size > 0
    tv.close()

    # Custom panels, xlab, ylim list, normalise, difference, windflow, key=False
    tv_custom = timeVariation(
        dat_jan,
        pollutant=["nox", "no2"],
        panels=["hour", "weekday"],
        xlab=["Hour of day", "Day"],
        ylim=[(0, 200), (0, 220)],
        normalise=False,
        difference=True,
        windflow=True,
        key=False,
        B=15,
        plot=False,
    )
    assert tv_custom.subsets == ["hour", "weekday"]
    assert "no2 - nox" in list(tv_custom.data["hour"]["group"].cat.categories)
    assert {"ws", "wd"}.issubset(tv_custom.data["hour"].columns)
    tv_custom.main_plot.canvas.draw()
    tv_custom.close()

    # Deprecated month_last
    with pytest.warns(UserWarning, match="deprecated"):
        tv_ml = timeVariation(dat_jan, pollutant="nox", month_last=True, B=10, plot=False)
    assert tv_ml.subsets == ["hour.weekday", "hour", "weekday", "month"]
    tv_ml.close()


def test_time_variation_validation(dat_jan: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="at most 1"):
        timeVariation(dat_jan, pollutant="nox", type=["season", "year"], B=10, plot=False)

    with pytest.raises(ValueError, match="ylim"):
        timeVariation(dat_jan, pollutant="nox", panels=["hour", "month"], ylim=[(0, 100)], B=10, plot=False)

    with pytest.raises(ValueError, match="xlab"):
        timeVariation(dat_jan, pollutant="nox", panels=["hour", "month"], xlab=["only_one"], B=10, plot=False)

    with pytest.raises(ValueError, match="difference"):
        timeVariation(dat_jan, pollutant=["wd", "nox"], difference=True, plot=False)


def test_time_variation_r_parity(dat_q1: pd.DataFrame) -> None:
    py_tv = timeVariation(dat_q1, pollutant="nox", statistic="median", plot=False)
    for panel in ("hour.weekday", "hour", "month", "weekday"):
        r_df = r_csv_to_df(
            f"""
            dat <- selectByDate(mydata, year = 2003, month = 1:3)
            tv <- timeVariation(dat, pollutant = "nox", statistic = "median", plot = FALSE)
            d <- tv$data[["{panel}"]]
            cols <- intersect(c("x", "type", "ci", "mid", "min", "max"), names(d))
            write.csv(d[, cols], row.names = FALSE)
            """
        )
        py_df = py_tv.data[panel].copy()
        py_df["x_s"] = py_df["x"].astype(str)
        r_df["x_s"] = r_df["x"].astype(str)
        sort_py = ["ci", "type", "x_s"] if "type" in py_df.columns else ["ci", "x_s"]
        sort_r = ["ci", "type", "x_s"] if "type" in r_df.columns else ["ci", "x_s"]
        if "type" in py_df.columns:
            py_df["type"] = py_df["type"].astype(str)
            r_df["type"] = r_df["type"].astype(str)
        py_df = py_df.sort_values(sort_py).reset_index(drop=True)
        r_df = r_df.sort_values(sort_r).reset_index(drop=True)
        assert len(py_df) == len(r_df)
        for col in ("mid", "min", "max"):
            np.testing.assert_allclose(py_df[col].to_numpy(), r_df[col].to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    py_tv.close()
