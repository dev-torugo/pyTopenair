"""Unit tests, rendering checks, and live R parity tests for trend and conditionalEval plots."""

from __future__ import annotations

import io
import math

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from pytopenair.core.generics import is_openair
from pytopenair.data import load_mydata
from pytopenair.plots.conditional_eval import conditionalEval
from pytopenair.plots.trend import TheilSen, smoothTrend, trendLevel
from pytopenair.utils import cutData, selectByDate, timeAverage
from tests.conftest import r_json as _conftest_r_json

_FIX_JSON_PREFIX = r'''
.pyoa_to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.data.frame(x)) {
    cols <- vapply(names(x), function(nm) {
      paste0('"', gsub('"', '\\"', nm, fixed = TRUE), '":', .pyoa_to_json(x[[nm]]))
    }, character(1))
    return(paste0("{", paste(cols, collapse = ","), "}"))
  }
  if (is.matrix(x)) {
    rows <- vapply(seq_len(nrow(x)), function(i) .pyoa_to_json(as.vector(x[i, ])), character(1))
    return(paste0("[", paste(rows, collapse = ","), "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (is.null(nms)) {
      vals <- vapply(x, .pyoa_to_json, character(1))
      return(paste0("[", paste(vals, collapse = ","), "]"))
    }
    items <- vapply(seq_along(x), function(i) {
      paste0('"', gsub('"', '\\"', nms[i]), '":', .pyoa_to_json(x[[i]]))
    }, character(1))
    return(paste0("{", paste(items, collapse = ","), "}"))
  }
  if (inherits(x, "POSIXt") || inherits(x, "Date")) {
    x <- format(x)
  }
  if (is.factor(x)) {
    x <- as.character(x)
  }
  if (length(x) == 0L) return("[]")
  if (is.logical(x)) {
    vals <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
  } else if (is.numeric(x)) {
    vals <- ifelse(is.na(x) | is.nan(x), "null",
                   ifelse(is.infinite(x), ifelse(x > 0, "1e308", "-1e308"),
                          formatC(x, digits = 15, format = "g")))
  } else {
    bs <- intToUtf8(92L)
    esc <- gsub(bs, paste0(bs, bs), as.character(x), fixed = TRUE)
    esc <- gsub('"', paste0(bs, '"'), esc, fixed = TRUE)
    esc <- gsub("\n", paste0(bs, "n"), esc, fixed = TRUE)
    vals <- ifelse(is.na(x), "null", paste0('"', esc, '"'))
  }
  if (length(vals) == 1L) return(vals)
  paste0("[", paste(vals, collapse = ","), "]")
}
'''


def r_json(script: str):
    return _conftest_r_json(f"{_FIX_JSON_PREFIX}\n{script}")


def _to_arr(val) -> np.ndarray:
    if not isinstance(val, list):
        val = [val]
    return np.array([np.nan if v is None else float(v) for v in val], dtype=np.float64)


def _assert_png_renders(res) -> None:
    buf = io.BytesIO()
    res.plot.savefig(buf, format="png", dpi=72)
    assert len(buf.getvalue()) > 1000
    res.close()


@pytest.fixture(scope="module")
def mydata_full() -> pd.DataFrame:
    return load_mydata()


@pytest.fixture(scope="module")
def dat_2001_2003(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=[2001, 2002, 2003])


@pytest.fixture(scope="module")
def dat_2003_jan(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003, month=1)


@pytest.fixture(scope="module")
def ts_default(dat_2001_2003: pd.DataFrame):
    res = TheilSen(dat_2001_2003, pollutant="nox", plot=False, silent=True)
    yield res
    res.close()


@pytest.fixture(scope="module")
def st_default(dat_2001_2003: pd.DataFrame):
    res = smoothTrend(dat_2001_2003, pollutant="nox", plot=False, progress=False)
    yield res
    res.close()


@pytest.fixture(scope="module")
def tl_default(dat_2003_jan: pd.DataFrame):
    res = trendLevel(dat_2003_jan, pollutant="nox", plot=False)
    yield res
    res.close()


@pytest.fixture(scope="module")
def syn_eval_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="h", tz="GMT"),
            "obs": rng.uniform(10.0, 100.0, size=n),
            "mod": rng.uniform(10.0, 100.0, size=n),
            "nox.obs": rng.uniform(5.0, 80.0, size=n),
            "nox.mod": rng.uniform(5.0, 80.0, size=n),
            "ws.obs": rng.uniform(1.0, 10.0, size=n),
            "ws.mod": rng.uniform(1.0, 10.0, size=n),
        }
    )
    df["season"] = cutData(df, type="season")["season"]
    return df


# =============================================================================
# TheilSen
# =============================================================================


def test_theilsen_structure(ts_default, dat_2001_2003):
    assert is_openair(ts_default)
    assert isinstance(ts_default.plot, matplotlib.figure.Figure)
    assert isinstance(ts_default.data, dict)
    assert {"main.data", "res2"}.issubset(ts_default.data.keys())

    md = ts_default.data["main.data"]
    r2 = ts_default.data["res2"]
    assert {"date", "conc", "slope", "lower", "upper"}.issubset(md.columns)
    assert {"slope", "lower", "upper", "p.stars"}.issubset(r2.columns)

    assert len(r2) == 1
    assert float(r2["lower"].iloc[0]) <= float(r2["slope"].iloc[0]) <= float(r2["upper"].iloc[0])
    assert r2["p.stars"].iloc[0] in {"***", "**", "*", "+", ""}

    monthly = timeAverage(dat_2001_2003, avg_time="month", progress=False)
    assert len(md) == len(monthly)
    _assert_png_renders(ts_default)


def test_theilsen_variants_and_validation(dat_2001_2003, ts_default):
    ts_yr = TheilSen(dat_2001_2003, pollutant="nox", avg_time="year", plot=False, silent=True)
    assert len(ts_yr.data["main.data"]) < len(ts_default.data["main.data"])
    ts_yr.close()

    ts_pct = TheilSen(dat_2001_2003, pollutant="nox", slope_percent=True, plot=False, silent=True)
    assert "slope.percent" in ts_pct.data["res2"].columns
    _assert_png_renders(ts_pct)

    ts_seas = TheilSen(dat_2001_2003, pollutant="nox", type="season", plot=False, silent=True)
    assert len(ts_seas.data["res2"]) == 4
    assert "season" in ts_seas.data["res2"].columns
    _assert_png_renders(ts_seas)

    ts_grey = TheilSen(
        dat_2001_2003,
        pollutant="nox",
        cols="greyscale",
        autocor=True,
        ref_y=150,
        plot=True,
        silent=True,
    )
    _assert_png_renders(ts_grey)

    with pytest.raises(ValueError, match="avg_time"):
        TheilSen(dat_2001_2003, pollutant="nox", avg_time="week", plot=False, silent=True)


def test_theilsen_parity_with_r(dat_2001_2003, ts_default):
    r_res = r_json(
        """
        dat <- selectByDate(mydata, year = 2001:2003)
        ts_raw <- TheilSen(dat, pollutant = "nox", plot = FALSE, silent = TRUE)
        ts_ds  <- TheilSen(dat, pollutant = "nox", deseason = TRUE, plot = FALSE, silent = TRUE)
        ts_seas <- TheilSen(dat, pollutant = "nox", type = "season", plot = FALSE, silent = TRUE)
        cat(.pyoa_to_json(list(
          raw_conc = ts_raw$data$main.data$conc,
          raw_res2 = ts_raw$data$res2[, c("slope", "lower", "upper", "intercept", "p", "slope.percent")],
          ds_conc  = ts_ds$data$main.data$conc,
          ds_res2  = ts_ds$data$res2[, c("slope", "lower", "upper", "p")],
          seas_slope = ts_seas$data$res2$slope,
          seas_p     = ts_seas$data$res2$p
        )))
        """
    )

    py_conc = ts_default.data["main.data"]["conc"].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(py_conc, _to_arr(r_res["raw_conc"]), rtol=1e-6, atol=1e-6)

    py_r2 = ts_default.data["res2"].iloc[0]
    r_r2 = r_res["raw_res2"]
    assert math.isclose(float(py_r2["slope"]), float(r_r2["slope"]), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(py_r2["intercept"]), float(r_r2["intercept"]), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(float(py_r2["slope.percent"]), float(r_r2["slope.percent"]), rel_tol=1e-5, abs_tol=1e-5)
    # Bootstrap CIs/p-values use different RNG streams (Python PCG64 vs R MT), so check close agreement
    assert math.isclose(float(py_r2["lower"]), float(r_r2["lower"]), abs_tol=1.5)
    assert math.isclose(float(py_r2["upper"]), float(r_r2["upper"]), abs_tol=1.5)
    assert abs(float(py_r2["p"]) - float(r_r2["p"])) < 0.15

    # Deseasonalised parity
    py_ds = TheilSen(dat_2001_2003, pollutant="nox", deseason=True, plot=False, silent=True)
    np.testing.assert_allclose(
        py_ds.data["main.data"]["conc"].to_numpy(dtype=np.float64),
        _to_arr(r_res["ds_conc"]),
        rtol=0.02,
        atol=3.0,
    )
    assert math.isclose(
        float(py_ds.data["res2"]["slope"].iloc[0]),
        float(r_res["ds_res2"]["slope"]),
        abs_tol=2.5,
    )
    _assert_png_renders(py_ds)

    # Season conditioning slopes match R exactly (median slope is deterministic)
    py_seas = TheilSen(dat_2001_2003, pollutant="nox", type="season", plot=False, silent=True)
    np.testing.assert_allclose(
        py_seas.data["res2"]["slope"].to_numpy(dtype=np.float64),
        _to_arr(r_res["seas_slope"]),
        rtol=1e-5,
        atol=1e-4,
    )
    py_seas.close()


# =============================================================================
# smoothTrend
# =============================================================================


def test_smoothtrend_structure(st_default, dat_2001_2003):
    assert is_openair(st_default)
    assert isinstance(st_default.plot, matplotlib.figure.Figure)
    assert {"data", "fit"}.issubset(st_default.data.keys())

    d_df = st_default.data["data"]
    f_df = st_default.data["fit"]
    assert {"date", "conc", "variable"}.issubset(d_df.columns)
    assert {"date", "pred", "lower", "upper"}.issubset(f_df.columns)
    assert pd.api.types.is_datetime64_any_dtype(f_df["date"])
    assert len(f_df) == 100

    ok = f_df["pred"].notna() & f_df["lower"].notna() & f_df["upper"].notna()
    assert bool((f_df.loc[ok, "lower"] <= f_df.loc[ok, "pred"]).all())
    assert bool((f_df.loc[ok, "pred"] <= f_df.loc[ok, "upper"]).all())

    monthly = timeAverage(dat_2001_2003, avg_time="month", progress=False)
    assert len(d_df) == int(monthly["nox"].notna().sum())
    _assert_png_renders(st_default)


def test_smoothtrend_variants(dat_2001_2003, st_default):
    st_multi = smoothTrend(dat_2001_2003, pollutant=["nox", "no2"], plot=False, progress=False)
    assert set(st_multi.data["data"]["variable"].cat.categories) == {"nox", "no2"}
    _assert_png_renders(st_multi)

    st_p95 = smoothTrend(
        dat_2001_2003, pollutant="o3", statistic="percentile", percentile=95, plot=False, progress=False
    )
    assert len(st_p95.data["fit"]) == 100
    st_p95.close()

    st_pcts = smoothTrend(
        dat_2001_2003,
        pollutant="o3",
        statistic="percentile",
        percentile=[5, 50, 95],
        plot=False,
        progress=False,
    )
    assert len(st_pcts.data["data"]["variable"].cat.categories) == 3
    _assert_png_renders(st_pcts)

    st_seas = smoothTrend(dat_2001_2003, pollutant="nox", type="season", plot=False, progress=False)
    assert "season" in st_seas.data["data"].columns
    assert st_seas.data["data"]["season"].nunique() == 4
    _assert_png_renders(st_seas)

    st_ds = smoothTrend(dat_2001_2003, pollutant="nox", deseason=True, plot=False, progress=False)
    assert not np.allclose(
        st_ds.data["data"]["conc"].to_numpy(dtype=np.float64),
        st_default.data["data"]["conc"].to_numpy(dtype=np.float64),
    )
    _assert_png_renders(st_ds)

    st_noci = smoothTrend(dat_2001_2003, pollutant="nox", ci=False, plot=False, progress=False)
    np.testing.assert_allclose(
        st_noci.data["fit"]["pred"].to_numpy(dtype=np.float64),
        st_default.data["fit"]["pred"].to_numpy(dtype=np.float64),
        rtol=1e-6,
    )
    _assert_png_renders(st_noci)

    st_sim = smoothTrend(dat_2001_2003, pollutant="nox", simulate=True, n=30, autocor=True, plot=False, progress=False)
    assert len(st_sim.data["fit"]) == 100
    st_sim.close()


def test_smoothtrend_parity_with_r(mydata_full):
    r_res = r_json(
        """
        st_full <- smoothTrend(mydata, pollutant = "nox", plot = FALSE, progress = FALSE)
        st_pct  <- smoothTrend(mydata, pollutant = "o3", statistic = "percentile", percentile = c(5, 95), plot = FALSE, progress = FALSE)
        cat(.pyoa_to_json(list(
          full_conc = st_full$data$data$conc,
          full_pred = st_full$data$fit$pred,
          pct_conc  = st_pct$data$data$conc,
          pct_pred  = st_pct$data$fit$pred
        )))
        """
    )

    py_full = smoothTrend(mydata_full, pollutant="nox", plot=False, progress=False)
    np.testing.assert_allclose(
        py_full.data["data"]["conc"].to_numpy(dtype=np.float64),
        _to_arr(r_res["full_conc"]),
        rtol=1e-6,
        atol=1e-6,
    )
    py_pred = py_full.data["fit"]["pred"].to_numpy(dtype=np.float64)
    r_pred = _to_arr(r_res["full_pred"])
    assert np.corrcoef(py_pred, r_pred)[0, 1] > 0.995
    np.testing.assert_allclose(py_pred, r_pred, rtol=0.03, atol=3.0)
    py_full.close()

    py_pct = smoothTrend(
        mydata_full, pollutant="o3", statistic="percentile", percentile=[5, 95], plot=False, progress=False
    )
    np.testing.assert_allclose(
        py_pct.data["data"]["conc"].to_numpy(dtype=np.float64),
        _to_arr(r_res["pct_conc"]),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        py_pct.data["fit"]["pred"].to_numpy(dtype=np.float64),
        _to_arr(r_res["pct_pred"]),
        rtol=0.06,
        atol=2.0,
    )
    py_pct.close()


# =============================================================================
# trendLevel
# =============================================================================


def test_trendlevel_structure_and_stats(tl_default, dat_2003_jan):
    assert is_openair(tl_default)
    assert isinstance(tl_default.plot, matplotlib.figure.Figure)
    assert isinstance(tl_default.data, pd.DataFrame)
    assert {"month", "hour", "nox", "n"}.issubset(tl_default.data.columns)
    assert (tl_default.data["n"] >= 0).all()

    obs_min, obs_max = float(dat_2003_jan["nox"].min()), float(dat_2003_jan["nox"].max())
    non_na = tl_default.data["nox"].dropna()
    assert bool((non_na >= obs_min).all() and (non_na <= obs_max).all())
    _assert_png_renders(tl_default)

    tl_med = trendLevel(dat_2003_jan, pollutant="nox", statistic="median", plot=False)
    assert not np.allclose(tl_default.data["nox"], tl_med.data["nox"])
    tl_med.close()

    tl_max = trendLevel(dat_2003_jan, pollutant="nox", statistic="max", plot=False)
    assert bool((tl_max.data["nox"] >= tl_default.data["nox"]).all())
    tl_max.close()

    tl_freq = trendLevel(dat_2003_jan, pollutant="nox", statistic="frequency", plot=False)
    freq_vals = tl_freq.data["nox"].dropna().to_numpy(dtype=np.float64)
    np.testing.assert_allclose(freq_vals, np.floor(freq_vals))
    assert (freq_vals >= 0).all()
    tl_freq.close()

    tl_fn = trendLevel(
        dat_2003_jan,
        pollutant="nox",
        statistic=lambda arr: float(np.nanmean(arr)),
        plot=False,
    )
    np.testing.assert_allclose(tl_fn.data["nox"], tl_default.data["nox"], rtol=1e-6)
    tl_fn.close()

    tl_custom = trendLevel(dat_2003_jan, pollutant="nox", x="hour", y="weekday", plot=False)
    assert {"hour", "weekday"}.issubset(tl_custom.data.columns)
    _assert_png_renders(tl_custom)

    tl_type = trendLevel(dat_2003_jan, pollutant="nox", type="weekend", plot=False)
    assert "weekend" in tl_type.data.columns
    _assert_png_renders(tl_type)

    tl_strict = trendLevel(dat_2003_jan, pollutant="nox", min_bin=23, plot=False)
    assert int(tl_strict.data["nox"].isna().sum()) >= int(tl_default.data["nox"].isna().sum())
    tl_strict.close()

    tl_cat = trendLevel(
        dat_2003_jan,
        pollutant="nox",
        breaks=[0, 50, 200, 1000],
        cols=["forestgreen", "yellow", "red"],
        plot=False,
    )
    assert isinstance(tl_cat.data["nox"].dtype, pd.CategoricalDtype)
    _assert_png_renders(tl_cat)

    tl_wf = trendLevel(dat_2003_jan, pollutant="nox", windflow=True, plot=False)
    assert {"ws", "wd"}.issubset(tl_wf.data.columns)
    _assert_png_renders(tl_wf)


def test_trendlevel_validation(dat_2003_jan):
    with pytest.raises(ValueError, match="Duplicate"):
        trendLevel(dat_2003_jan, pollutant="nox", x="nox", plot=False)

    with pytest.raises(ValueError, match="statistic"):
        trendLevel(dat_2003_jan, pollutant="nox", statistic="geometric_mean", plot=False)

    with pytest.warns(UserWarning, match="multiple"):
        tl_w = trendLevel(dat_2003_jan, pollutant="nox", x=["month", "hour"], plot=False)
        tl_w.close()

    with pytest.raises(ValueError, match="at most 2"):
        trendLevel(dat_2003_jan, pollutant="nox", type=["weekend", "season", "year"], plot=False)


def test_trendlevel_parity_with_r(dat_2003_jan, tl_default):
    r_res = r_json(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        tl_mean <- trendLevel(dat, pollutant = "nox", plot = FALSE)
        tl_med  <- trendLevel(dat, pollutant = "nox", statistic = "median", plot = FALSE)
        tl_p95  <- trendLevel(dat, pollutant = "nox", statistic = "percentile", percentile = 95, plot = FALSE)
        tl_sd   <- trendLevel(dat, pollutant = "nox", statistic = "sd", plot = FALSE)
        tl_wf   <- trendLevel(dat, pollutant = "nox", windflow = TRUE, plot = FALSE)
        tl_wk   <- trendLevel(dat, pollutant = "nox", type = "weekend", plot = FALSE)
        cat(.pyoa_to_json(list(
          mean_nox = tl_mean$data$nox,
          mean_n   = tl_mean$data$n,
          med_nox  = tl_med$data$nox,
          p95_nox  = tl_p95$data$nox,
          sd_nox   = tl_sd$data$nox,
          wf_ws    = tl_wf$data$ws,
          wf_wd    = tl_wf$data$wd,
          wk_nox   = tl_wk$data$nox
        )))
        """
    )

    np.testing.assert_allclose(tl_default.data["nox"].to_numpy(dtype=np.float64), _to_arr(r_res["mean_nox"]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tl_default.data["n"].to_numpy(dtype=np.float64), _to_arr(r_res["mean_n"]), rtol=0, atol=0)

    for stat_kw, key in [
        ({"statistic": "median"}, "med_nox"),
        ({"statistic": "percentile", "percentile": 95}, "p95_nox"),
        ({"statistic": "sd"}, "sd_nox"),
    ]:
        tl_s = trendLevel(dat_2003_jan, pollutant="nox", plot=False, **stat_kw)
        np.testing.assert_allclose(tl_s.data["nox"].to_numpy(dtype=np.float64), _to_arr(r_res[key]), rtol=1e-6, atol=1e-6)
        tl_s.close()

    tl_wf = trendLevel(dat_2003_jan, pollutant="nox", windflow=True, plot=False)
    np.testing.assert_allclose(tl_wf.data["ws"].to_numpy(dtype=np.float64), _to_arr(r_res["wf_ws"]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tl_wf.data["wd"].to_numpy(dtype=np.float64), _to_arr(r_res["wf_wd"]), rtol=1e-6, atol=1e-6)
    tl_wf.close()

    tl_wk = trendLevel(dat_2003_jan, pollutant="nox", type="weekend", plot=False)
    np.testing.assert_allclose(tl_wk.data["nox"].to_numpy(dtype=np.float64), _to_arr(r_res["wk_nox"]), rtol=1e-6, atol=1e-6)
    tl_wk.close()


# =============================================================================
# conditionalEval
# =============================================================================


def test_conditionaleval_structure_and_modes(syn_eval_df):
    ce_mb = conditionalEval(
        syn_eval_df,
        obs="obs",
        mod="mod",
        var_obs="nox.obs",
        var_mod="nox.mod",
        statistic="MB",
        bins=15,
        seed=123,
        plot=False,
    )
    assert is_openair(ce_mb)
    assert isinstance(ce_mb.plot, matplotlib.figure.Figure)
    assert {"pred.cut", "mean", "lower", "upper", "statistic", "group"}.issubset(ce_mb.data.columns)

    obs_min = min(float(syn_eval_df["obs"].min()), float(syn_eval_df["mod"].min()))
    obs_max = max(float(syn_eval_df["obs"].max()), float(syn_eval_df["mod"].max()))
    pc = ce_mb.data["pred.cut"].dropna()
    assert bool((pc >= math.floor(obs_min)).all() and (pc <= math.ceil(obs_max)).all())

    ok = ce_mb.data["mean"].notna() & ce_mb.data["lower"].notna() & ce_mb.data["upper"].notna()
    assert bool((ce_mb.data.loc[ok, "lower"] <= ce_mb.data.loc[ok, "mean"]).all())
    assert bool((ce_mb.data.loc[ok, "mean"] <= ce_mb.data.loc[ok, "upper"]).all())
    assert (ce_mb.data["statistic"].astype(str) == "MB").all()
    assert (ce_mb.data["group"].astype(str) == "nox.obs").all()
    _assert_png_renders(ce_mb)

    ce_other = conditionalEval(
        syn_eval_df,
        obs="obs",
        mod="mod",
        statistic="season",
        bins=15,
        plot=False,
    )
    assert {"pred.cut", "Freq", "season"}.issubset(ce_other.data.columns)
    totals = ce_other.data.groupby("pred.cut")["Freq"].sum()
    np.testing.assert_allclose(totals.to_numpy(dtype=np.float64), 1.0, atol=1e-9)
    assert bool(((ce_other.data["Freq"] >= 0) & (ce_other.data["Freq"] <= 1)).all())
    _assert_png_renders(ce_other)

    ce_multi = conditionalEval(
        syn_eval_df,
        obs="obs",
        mod="mod",
        var_obs=["nox.obs", "ws.obs"],
        var_mod=["nox.mod", "ws.mod"],
        statistic=["MB", "NMB", "r", "COE"],
        type="season",
        bins=10,
        n_boot=40,
        seed=42,
        plot=False,
    )
    assert set(ce_multi.data["statistic"].cat.categories) == {"MB", "NMB", "r", "COE"}
    assert set(ce_multi.data["group"].cat.categories) == {"nox.obs", "ws.obs"}
    _assert_png_renders(ce_multi)


def test_conditionaleval_validation(syn_eval_df):
    with pytest.raises(ValueError, match="at most 1"):
        conditionalEval(
            syn_eval_df,
            obs="obs",
            mod="mod",
            var_obs="nox.obs",
            var_mod="nox.mod",
            type=["season", "weekend"],
            plot=False,
        )

    with pytest.raises(ValueError, match="var_obs"):
        conditionalEval(
            syn_eval_df,
            obs="obs",
            mod="mod",
            var_obs=["nox.obs", "ws.obs"],
            var_mod="nox.mod",
            statistic="MB",
            bins=10,
            plot=False,
        )


def test_conditionaleval_parity_with_r(tmp_path, syn_eval_df):
    csv_path = tmp_path / "syn_eval.csv"
    df_out = syn_eval_df.copy()
    df_out["date"] = df_out["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_out.to_csv(csv_path, index=False)

    r_res = r_json(
        f"""
        syn <- read.csv("{csv_path.as_posix()}")
        syn$date <- as.POSIXct(syn$date, tz = "GMT")
        set.seed(123)
        ce_other <- conditionalEval(syn, obs = "obs", mod = "mod", statistic = "season", bins = 15, plot = FALSE)
        ce_mb    <- conditionalEval(syn, obs = "obs", mod = "mod", var.obs = "nox.obs", var.mod = "nox.mod", statistic = "MB", bins = 15, plot = FALSE)
        ce_nmb   <- conditionalEval(syn, obs = "obs", mod = "mod", var.obs = "nox.obs", var.mod = "nox.mod", statistic = "NMB", bins = 15, plot = FALSE)
        cat(.pyoa_to_json(list(
          other_pc   = ce_other$data$pred.cut,
          other_seas = as.character(ce_other$data$season),
          other_freq = ce_other$data$Freq,
          mb_pc      = ce_mb$data$pred.cut,
          mb_mean    = ce_mb$data$mean,
          nmb_pc     = ce_nmb$data$pred.cut,
          nmb_mean   = ce_nmb$data$mean
        )))
        """
    )

    py_other = conditionalEval(syn_eval_df, obs="obs", mod="mod", statistic="season", bins=15, plot=False)
    r_other_df = pd.DataFrame(
        {
            "pred.cut": _to_arr(r_res["other_pc"]),
            "season": r_res["other_seas"],
            "r_freq": _to_arr(r_res["other_freq"]),
        }
    )
    r_other_df["pc_key"] = np.round(r_other_df["pred.cut"], 10)
    py_other_cmp = py_other.data.copy()
    py_other_cmp["season"] = py_other_cmp["season"].astype(str)
    py_other_cmp["pc_key"] = np.round(py_other_cmp["pred.cut"], 10)
    merged_other = pd.merge(py_other_cmp, r_other_df, on=["pc_key", "season"], how="outer")
    np.testing.assert_allclose(merged_other["pred.cut_x"], merged_other["pred.cut_y"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(merged_other["Freq"], merged_other["r_freq"], rtol=1e-6, atol=1e-6)
    py_other.close()

    py_mb = conditionalEval(
        syn_eval_df,
        obs="obs",
        mod="mod",
        var_obs="nox.obs",
        var_mod="nox.mod",
        statistic="MB",
        bins=15,
        seed=123,
        plot=False,
    )
    np.testing.assert_allclose(py_mb.data["pred.cut"].to_numpy(dtype=np.float64), _to_arr(r_res["mb_pc"]), rtol=1e-6)
    py_mb_mean = py_mb.data["mean"].to_numpy(dtype=np.float64)
    r_mb_mean = _to_arr(r_res["mb_mean"])
    ok_mb = (~np.isnan(py_mb_mean)) & (~np.isnan(r_mb_mean))
    # Bootstrap means agree within Monte Carlo standard error across bins
    assert np.corrcoef(py_mb_mean[ok_mb], r_mb_mean[ok_mb])[0, 1] > 0.98
    np.testing.assert_allclose(py_mb_mean[ok_mb], r_mb_mean[ok_mb], atol=2.5)
    py_mb.close()

    py_nmb = conditionalEval(
        syn_eval_df,
        obs="obs",
        mod="mod",
        var_obs="nox.obs",
        var_mod="nox.mod",
        statistic="NMB",
        bins=15,
        seed=123,
        plot=False,
    )
    py_nmb_mean = py_nmb.data["mean"].to_numpy(dtype=np.float64)
    r_nmb_mean = _to_arr(r_res["nmb_mean"])
    ok_nmb = (~np.isnan(py_nmb_mean)) & (~np.isnan(r_nmb_mean))
    assert np.corrcoef(py_nmb_mean[ok_nmb], r_nmb_mean[ok_nmb])[0, 1] > 0.98
    np.testing.assert_allclose(py_nmb_mean[ok_nmb], r_nmb_mean[ok_nmb], atol=0.06)
    py_nmb.close()
