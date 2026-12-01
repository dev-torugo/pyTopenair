"""Unit tests and live R-vs-Python parity tests for pytopenair.stats and regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytopenair.data import load_mydata
from pytopenair.stats import (
    aqStats,
    bootMeanDF,
    calcPercentile,
    modStats,
    runRegression,
)
from pytopenair.stats.mod_stats import (
    STAT_FUNCTIONS,
    stat_coe,
    stat_fac2,
    stat_ioa,
    stat_mb,
    stat_mge,
    stat_n,
    stat_nmb,
    stat_nmge,
    stat_r,
    stat_rmse,
)
from pytopenair.stats.regression import (
    regci,
    samp_boot_block,
    sen_theil,
    tsp1reg,
    tsreg,
)
from pytopenair.utils import selectByDate, timeAverage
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
      paste0('"', gsub('"', '\\"', nms[i], fixed = TRUE), '":', .pyoa_to_json(x[[i]]))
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


@pytest.fixture(scope="module")
def mydata_full() -> pd.DataFrame:
    return load_mydata()


@pytest.fixture(scope="module")
def dat_2003(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003)


@pytest.fixture(scope="module")
def dat_2002_2003(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=[2002, 2003])


def test_stats_package_exports():
    assert callable(aqStats)
    assert callable(modStats)
    assert callable(calcPercentile)
    assert callable(runRegression)
    assert callable(bootMeanDF)


# =============================================================================
# aqStats
# =============================================================================


def test_aq_stats_schema_invariants_and_options(dat_2003: pd.DataFrame, dat_2002_2003: pd.DataFrame):
    res_no2 = aqStats(dat_2003, pollutant="no2", progress=False)
    res_pm10 = aqStats(dat_2003, pollutant="pm10", progress=False)
    res_o3 = aqStats(dat_2003, pollutant="o3", latitude=50, longitude=0, progress=False)
    res_multi_long = aqStats(
        dat_2002_2003, pollutant=["no2", "o3"], latitude=50, longitude=0, progress=False
    )
    res_multi_wide = aqStats(
        dat_2002_2003,
        pollutant=["no2", "o3"],
        latitude=50,
        longitude=0,
        transpose=True,
        progress=False,
    )

    expected_no2_cols = {
        "year",
        "date",
        "dat.cap",
        "mean",
        "min",
        "max",
        "median",
        "percentile.95",
        "percentile.99",
        "max_daily",
        "roll_8_max",
        "roll_24_max",
        "hours",
    }
    assert expected_no2_cols.issubset(res_no2.columns)
    assert "days" not in res_no2.columns
    assert "AOT40" not in res_no2.columns

    assert "days" in res_pm10.columns
    assert "hours" not in res_pm10.columns

    assert {"roll.8.O3.gt.100", "roll.8.O3.gt.120", "AOT40"}.issubset(res_o3.columns)
    assert "hours" not in res_o3.columns
    assert "days" not in res_o3.columns

    assert len(res_no2) == 1
    two_yr = aqStats(dat_2002_2003, pollutant="no2", progress=False)
    assert len(two_yr) == 2
    assert sorted(two_yr["year"].tolist()) == [2002, 2003]

    assert len(res_multi_long) == 4
    assert "pollutant" in res_multi_long.columns
    assert set(res_multi_long["pollutant"]) == {"no2", "o3"}

    assert len(res_multi_wide) > len(res_multi_long)
    assert res_multi_wide.shape[1] < res_multi_long.shape[1]

    # Statistical invariants
    assert (res_no2["dat.cap"] >= 0).all() and (res_no2["dat.cap"] <= 100).all()
    assert (res_no2["mean"] >= res_no2["min"]).all()
    assert (res_no2["mean"] <= res_no2["max"]).all()
    assert (res_no2["percentile.99"] >= res_no2["percentile.95"]).all()
    assert (res_no2["max_daily"] <= res_no2["max"]).all()
    assert (res_no2["roll_8_max"] <= res_no2["max"]).all()
    assert (res_no2["roll_24_max"] <= res_no2["max"]).all()

    assert (res_o3["roll.8.O3.gt.100"] >= 0).all()
    assert (res_o3["roll.8.O3.gt.120"] >= 0).all()
    assert (res_o3["roll.8.O3.gt.120"] <= res_o3["roll.8.O3.gt.100"]).all()

    # Custom percentiles
    res_pct = aqStats(dat_2003, pollutant="no2", percentile=[50, 75, 90], progress=False)
    assert {"percentile.50", "percentile.75", "percentile.90"}.issubset(res_pct.columns)
    assert "percentile.95" not in res_pct.columns

    # data_thresh masking
    rng = np.random.default_rng(42)
    dat_gap = dat_2003.copy()
    drop_idx = rng.choice(len(dat_gap), size=int(len(dat_gap) * 0.80), replace=False)
    dat_gap.loc[dat_gap.index[drop_idx], "no2"] = np.nan

    res_thresh = aqStats(dat_gap, pollutant="no2", data_thresh=75, progress=False)
    res_none = aqStats(dat_gap, pollutant="no2", data_thresh=0, progress=False)
    assert pd.isna(res_thresh["mean"].iloc[0])
    assert pd.notna(res_none["mean"].iloc[0])

    dat_allna = dat_2003.copy()
    dat_allna["no2"] = np.nan
    res_allna = aqStats(dat_allna, pollutant="no2", data_thresh=75, progress=False)
    assert res_allna["dat.cap"].iloc[0] == 0.0
    assert pd.isna(res_allna["mean"].iloc[0])


def test_aq_stats_parity_with_r(dat_2003: pd.DataFrame, dat_2002_2003: pd.DataFrame):
    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2003)
        dat2 <- selectByDate(mydata, year = 2002:2003)
        r_no2 <- aqStats(dat, pollutant = "no2", progress = FALSE)
        r_pm10 <- aqStats(dat, pollutant = "pm10", progress = FALSE)
        r_o3 <- aqStats(dat, pollutant = "o3", latitude = 50, longitude = 0, progress = FALSE)
        r_wide <- aqStats(dat2, pollutant = c("no2", "o3"), latitude = 50, longitude = 0,
                          transpose = TRUE, progress = FALSE)
        cat(.pyoa_to_json(list(
          no2 = r_no2,
          pm10 = r_pm10,
          o3 = r_o3,
          wide_names = names(r_wide),
          wide_no2 = r_wide$no2,
          wide_o3 = r_wide$o3,
          wide_stat = r_wide$name
        )))
        """
    )

    py_no2 = aqStats(dat_2003, pollutant="no2", progress=False)
    for col in (
        "dat.cap",
        "mean",
        "min",
        "max",
        "median",
        "percentile.95",
        "percentile.99",
        "hours",
        "max_daily",
        "roll_8_max",
        "roll_24_max",
    ):
        np.testing.assert_allclose(py_no2[col], _to_arr(r_out["no2"][col]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_pm10 = aqStats(dat_2003, pollutant="pm10", progress=False)
    for col in ("dat.cap", "mean", "max_daily", "days", "roll_8_max", "roll_24_max"):
        np.testing.assert_allclose(py_pm10[col], _to_arr(r_out["pm10"][col]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_o3 = aqStats(dat_2003, pollutant="o3", latitude=50, longitude=0, progress=False)
    for col in (
        "dat.cap",
        "mean",
        "max_daily",
        "roll_8_max",
        "roll_24_max",
        "roll.8.O3.gt.100",
        "roll.8.O3.gt.120",
        "AOT40",
    ):
        np.testing.assert_allclose(py_o3[col], _to_arr(r_out["o3"][col]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_wide = aqStats(
        dat_2002_2003,
        pollutant=["no2", "o3"],
        latitude=50,
        longitude=0,
        transpose=True,
        progress=False,
    )
    assert py_wide["name"].tolist() == r_out["wide_stat"]
    np.testing.assert_allclose(py_wide["no2"], _to_arr(r_out["wide_no2"]), rtol=1e-9, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(py_wide["o3"], _to_arr(r_out["wide_o3"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    # Also verify type="season" and align="right" parity
    r_extra = r_json(
        """
        dat <- selectByDate(mydata, year = 2003)
        r_sn <- aqStats(dat, pollutant = "no2", type = "season", progress = FALSE)
        r_al <- aqStats(dat, pollutant = "o3", align = "right", latitude = 50, longitude = 0, progress = FALSE)
        cat(.pyoa_to_json(list(sn = r_sn, al = r_al)))
        """
    )
    py_sn = aqStats(dat_2003, pollutant="no2", type="season", progress=False)
    assert py_sn["season"].astype(str).tolist() == r_extra["sn"]["season"]
    np.testing.assert_allclose(py_sn["mean"], _to_arr(r_extra["sn"]["mean"]), rtol=1e-9, atol=1e-9)

    py_al = aqStats(dat_2003, pollutant="o3", align="right", latitude=50, longitude=0, progress=False)
    np.testing.assert_allclose(py_al["roll_8_max"], _to_arr(r_extra["al"]["roll_8_max"]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(py_al["roll.8.O3.gt.100"], _to_arr(r_extra["al"]["roll.8.O3.gt.100"]), rtol=1e-9, atol=1e-9)


# =============================================================================
# modStats
# =============================================================================


def test_mod_stats_structure_and_individual_helpers(dat_2003: pd.DataFrame):
    ms = modStats(dat_2003, mod="no2", obs="nox")
    expected_cols = ["n", "FAC2", "MB", "MGE", "NMB", "NMGE", "RMSE", "r", "P", "COE", "IOA"]
    assert list(ms.columns) == expected_cols
    assert len(ms) == 1
    assert ms["n"].iloc[0] == int(dat_2003[["no2", "nox"]].dropna().shape[0])

    assert len(STAT_FUNCTIONS) == 10

    ms_season = modStats(dat_2003, mod="no2", obs="nox", type="season")
    assert len(ms_season) == 4
    assert "season" in ms_season.columns

    ms_sub = modStats(dat_2003, mod="no2", obs="nox", statistic=["n", "MB", "r"])
    assert list(ms_sub.columns) == ["n", "MB", "r", "P"]

    # Consistent order and case-insensitive matching
    ms_order = modStats(dat_2003, mod="no2", obs="nox", statistic=["RMSE", "MB"])
    assert list(ms_order.columns) == ["MB", "RMSE"]

    ms_ci = modStats(dat_2003, mod="no2", obs="nox", statistic=["rmse", "Mb", "R"])
    ms_canon = modStats(dat_2003, mod="no2", obs="nox", statistic=["RMSE", "MB", "r"])
    pd.testing.assert_frame_equal(ms_ci, ms_canon)

    # Exact synthetic checks
    perfect = pd.DataFrame({"obs": np.arange(1, 11) * 10.0, "mod": np.arange(1, 11) * 10.0})
    biased = pd.DataFrame({"obs": np.arange(1, 11) * 10.0, "mod": np.arange(1, 11) * 20.0})

    assert stat_n(perfect)["n"].iloc[0] == 10
    assert stat_mb(perfect)["MB"].iloc[0] == 0.0
    assert stat_mb(biased)["MB"].iloc[0] > 0.0
    assert stat_mge(perfect)["MGE"].iloc[0] == 0.0
    assert stat_mge(biased)["MGE"].iloc[0] == stat_mb(biased)["MB"].iloc[0]
    assert stat_nmb(perfect)["NMB"].iloc[0] == 0.0
    assert stat_nmge(perfect)["NMGE"].iloc[0] == 0.0
    assert stat_rmse(perfect)["RMSE"].iloc[0] == 0.0
    assert stat_fac2(perfect)["FAC2"].iloc[0] == 1.0
    assert stat_fac2(pd.DataFrame({"obs": [1.0, 2.0], "mod": [3.0, 6.0]}))["FAC2"].iloc[0] == 0.0
    r_res = stat_r(perfect)
    assert np.isclose(r_res["r"].iloc[0], 1.0)
    assert r_res["P"].iloc[0] >= 0.0
    assert stat_coe(perfect)["COE"].iloc[0] == 1.0
    assert stat_ioa(perfect)["IOA"].iloc[0] == 1.0

    d = pd.DataFrame({"obs": [10.0, 20.0, 30.0], "mod": [5.0, 25.0, 35.0]})
    assert stat_nmge(d)["NMGE"].iloc[0] >= abs(stat_nmb(d)["NMB"].iloc[0])
    assert stat_mge(d)["MGE"].iloc[0] >= abs(stat_mb(d)["MB"].iloc[0])
    assert stat_rmse(d)["RMSE"].iloc[0] >= stat_mge(d)["MGE"].iloc[0]
    assert -1.0 <= stat_ioa(d)["IOA"].iloc[0] <= 1.0

    # Degenerate and <3 pairs cases
    d_small = dat_2003.copy()
    d_small["site"] = "a"
    d_small.loc[d_small.index[:2], "site"] = "b"
    out_small = modStats(d_small, mod="no2", obs="nox", type="site")
    row_b = out_small[out_small["site"] == "b"].iloc[0]
    assert pd.isna(row_b["r"]) and pd.isna(row_b["P"]) and pd.notna(row_b["MB"])

    d_const = dat_2003.copy()
    d_const["nox"] = 5.0
    out_const = modStats(d_const, mod="no2", obs="nox")
    assert pd.isna(out_const["COE"].iloc[0])
    assert pd.isna(out_const["IOA"].iloc[0])
    assert pd.isna(out_const["r"].iloc[0])

    d_zero = dat_2003.copy()
    d_zero["nox"] = 0.0
    out_zero = modStats(d_zero, mod="no2", obs="nox", statistic=["NMB", "NMGE"])
    assert pd.isna(out_zero["NMB"].iloc[0]) and pd.isna(out_zero["NMGE"].iloc[0])

    empty = modStats(pd.DataFrame({"mod": [1.0, np.nan], "obs": [np.nan, 2.0]}))
    assert empty["n"].iloc[0] == 0
    assert empty.drop(columns=["n"]).isna().all(axis=None)

    # Validation errors
    with pytest.raises(ValueError, match="R2"):
        modStats(dat_2003, mod="no2", obs="nox", statistic="R2")
    with pytest.raises(ValueError, match="RMSE"):
        modStats(dat_2003, mod="no2", obs="nox", statistic="rmsee")
    with pytest.raises(TypeError, match="rank_name"):
        modStats(dat_2003, mod="no2", obs="nox", rank_name=["a", "b"])  # type: ignore[arg-type]


def test_mod_stats_ranking_and_parity_with_r(dat_2003: pd.DataFrame):
    models = pd.concat(
        [
            dat_2003.assign(model="A", pred=dat_2003["nox"] * 1.1),
            dat_2003.assign(model="B", pred=dat_2003["nox"] * 0.5),
            dat_2003.assign(model="C", pred=dat_2003["no2"] * 3.0),
        ],
        ignore_index=True,
    )

    out_rank = modStats(models, mod="pred", obs="nox", type="model", rank_name="model")
    assert out_rank["model"].astype(str).tolist() == ["A", "C", "B"]

    out_add = modStats(models, mod="pred", obs="nox", rank_name="model", statistic="MB")
    assert list(out_add.columns) == ["model", "MB", "COE"]
    assert len(out_add) == 3

    out_within = modStats(
        models, mod="pred", obs="nox", type="season", rank_name="model", statistic="COE"
    )
    assert list(out_within.columns) == ["season", "model", "COE"]
    for _, grp in out_within.groupby("season", observed=True):
        assert grp["COE"].is_monotonic_decreasing

    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2003)
        ms <- modStats(dat, mod = "no2", obs = "nox")
        ms_s <- modStats(dat, mod = "no2", obs = "nox", type = "season")
        ms_sp <- modStats(dat, mod = "no2", obs = "nox", statistic = "r", method = "spearman")
        cat(.pyoa_to_json(list(ms = ms, ms_s = ms_s, ms_sp = ms_sp)))
        """
    )

    py_ms = modStats(dat_2003, mod="no2", obs="nox")
    for col in ("n", "FAC2", "MB", "MGE", "NMB", "NMGE", "RMSE", "r", "P", "COE", "IOA"):
        np.testing.assert_allclose(py_ms[col], _to_arr(r_out["ms"][col]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_s = modStats(dat_2003, mod="no2", obs="nox", type="season")
    assert py_s["season"].astype(str).tolist() == r_out["ms_s"]["season"]
    for col in ("n", "FAC2", "MB", "MGE", "NMB", "NMGE", "RMSE", "r", "COE", "IOA"):
        np.testing.assert_allclose(py_s[col], _to_arr(r_out["ms_s"][col]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_sp = modStats(dat_2003, mod="no2", obs="nox", statistic="r", method="spearman")
    np.testing.assert_allclose(py_sp["r"], _to_arr(r_out["ms_sp"]["r"]), rtol=1e-6, atol=1e-6)


# =============================================================================
# calcPercentile
# =============================================================================


def test_calc_percentile_and_parity_with_r(dat_2003: pd.DataFrame):
    pct_single = calcPercentile(dat_2003, pollutant="o3", avg_time="month", percentile=95)
    assert "date" in pct_single.columns
    assert "percentile.95" in pct_single.columns
    assert len(pct_single) == 12

    pct_multi = calcPercentile(dat_2003, pollutant="o3", avg_time="month", percentile=[5, 50, 95])
    assert {"percentile.5", "percentile.50", "percentile.95"}.issubset(pct_multi.columns)
    assert (pct_multi["percentile.5"] <= pct_multi["percentile.50"]).all()
    assert (pct_multi["percentile.50"] <= pct_multi["percentile.95"]).all()

    pct_bounds = calcPercentile(dat_2003, pollutant="o3", avg_time="month", percentile=[0, 100])
    ta_min = timeAverage(dat_2003, avg_time="month", statistic="min")
    np.testing.assert_allclose(pct_bounds["percentile.0"], ta_min["o3"], rtol=1e-6, atol=1e-6)

    assert len(calcPercentile(dat_2003, pollutant="o3", avg_time="year", percentile=50)) == 1
    assert len(calcPercentile(dat_2003, pollutant="o3", avg_time="day", percentile=50)) == 365

    pct_prefix = calcPercentile(dat_2003, pollutant="o3", avg_time="month", percentile=75, prefix="p")
    assert "p75" in pct_prefix.columns and "percentile.75" not in pct_prefix.columns

    rng = np.random.default_rng(7)
    dat_gaps = dat_2003.copy()
    dat_gaps.loc[dat_gaps.index[rng.choice(len(dat_gaps), 500, replace=False)], "o3"] = np.nan
    res_low = calcPercentile(dat_gaps, pollutant="o3", avg_time="month", percentile=50, data_thresh=0)
    res_high = calcPercentile(dat_gaps, pollutant="o3", avg_time="month", percentile=50, data_thresh=100)
    assert res_high["percentile.50"].isna().sum() >= res_low["percentile.50"].isna().sum()

    with pytest.raises(KeyError, match="no_such_col"):
        calcPercentile(dat_2003, pollutant="no_such_col", avg_time="month", percentile=50)

    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2003)
        cp <- calcPercentile(dat, pollutant = "o3", avg.time = "month", percentile = c(5, 50, 95))
        cat(.pyoa_to_json(list(
          dates = format(cp$date, "%Y-%m-%d"),
          p5 = cp$percentile.5,
          p50 = cp$percentile.50,
          p95 = cp$percentile.95
        )))
        """
    )
    assert pct_multi["date"].dt.strftime("%Y-%m-%d").tolist() == r_out["dates"]
    np.testing.assert_allclose(pct_multi["percentile.5"], _to_arr(r_out["p5"]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(pct_multi["percentile.50"], _to_arr(r_out["p50"]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(pct_multi["percentile.95"], _to_arr(r_out["p95"]), rtol=1e-9, atol=1e-9)


# =============================================================================
# runRegression & sen_theil
# =============================================================================


def test_run_regression_and_parity_with_r(mydata_full: pd.DataFrame):
    dat_jan04 = selectByDate(mydata_full, year=2004, month=1)

    with pytest.raises(ValueError, match="run_len"):
        runRegression(dat_jan04, run_len=0)

    # Constant y special case: R2 == 1
    const_y = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=5, freq="h", tz="GMT"),
            "nox": [10.0, 20.0, 30.0, 40.0, 50.0],
            "pm10": [5.0, 5.0, 5.0, 5.0, 5.0],
        }
    )
    rr_const = runRegression(const_y, x="nox", y="pm10", run_len=3, date_pad=False)
    assert np.allclose(rr_const["r_squared"], 1.0)
    assert np.allclose(rr_const["slope"], 0.0)

    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2004, month = 1)
        rr3 <- runRegression(dat, x = "nox", y = "pm10", run.len = 3, date.pad = TRUE)
        rr5 <- runRegression(dat, x = "nox", y = "pm10", run.len = 5, date.pad = FALSE)
        cat(.pyoa_to_json(list(rr3 = rr3, rr5 = rr5)))
        """
    )

    py3 = runRegression(dat_jan04, x="nox", y="pm10", run_len=3, date_pad=True)
    assert list(py3.columns) == [
        "date",
        "date_start",
        "date_end",
        "intercept",
        "slope",
        "r_squared",
        "nox_1",
        "nox_2",
        "pm10_1",
        "pm10_2",
        "delta_nox",
        "delta_pm10",
    ]
    assert py3["date"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist() == r_out["rr3"]["date"]
    for col in ("intercept", "slope", "r_squared", "nox_1", "nox_2", "pm10_1", "pm10_2", "delta_nox", "delta_pm10"):
        np.testing.assert_allclose(py3[col], _to_arr(r_out["rr3"][col]), rtol=1e-9, atol=1e-9)

    py5 = runRegression(dat_jan04, x="nox", y="pm10", run_len=5, date_pad=False)
    for col in ("intercept", "slope", "r_squared", "nox_1", "nox_2", "delta_nox", "delta_pm10"):
        np.testing.assert_allclose(py5[col], _to_arr(r_out["rr5"][col]), rtol=1e-9, atol=1e-9)


def test_sen_theil_helpers_and_parity_with_r():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    y = np.array([2.1, 4.0, 6.2, 8.1, 9.8, 12.2, 14.0, 15.9, 18.1, 20.0])

    # Multivariate Gauss-Seidel check
    X_multi = np.column_stack([x, np.sin(x)])
    y_multi = 1.5 + 2.0 * x - 0.5 * np.sin(x)
    mv_fit = tsreg(X_multi, y_multi)
    assert len(mv_fit["coef"]) == 3
    assert np.isclose(mv_fit["coef"][1], 2.0, atol=0.1)

    # Block bootstrap shape and range
    idx = samp_boot_block(20, 50, block_length=4, rng=np.random.default_rng(1))
    assert idx.shape == (20, 50)
    assert idx.min() >= 0 and idx.max() < 20

    # Parity of tsp1reg & tsreg with openair:::tsp1reg and openair:::tsreg
    r_ts = r_json(
        """
        x <- c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
        y <- c(2.1, 4.0, 6.2, 8.1, 9.8, 12.2, 14.0, 15.9, 18.1, 20.0)
        fit1 <- openair:::tsp1reg(x, y)
        fitm <- openair:::tsreg(cbind(x, sin(x)), 1.5 + 2.0 * x - 0.5 * sin(x))
        cat(.pyoa_to_json(list(
          c1 = as.numeric(fit1$coef),
          r1 = as.numeric(fit1$residuals),
          cm = as.numeric(fitm$coef)
        )))
        """
    )

    py_fit1 = tsp1reg(x, y)
    np.testing.assert_allclose(py_fit1["coef"], _to_arr(r_ts["c1"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_fit1["residuals"], _to_arr(r_ts["r1"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mv_fit["coef"], _to_arr(r_ts["cm"]), rtol=1e-12, atol=1e-12)

    # Bootstrap CI wrapper sen_theil
    st = sen_theil(x, y, nboot=299, alpha=0.05, autocor=False, seed=2)
    assert st["lower.b"] <= st["b"] <= st["upper.b"]
    assert st["p.stars"] in ("***", "**", "*", "+", "")
    assert st["p"] < 0.05
    assert isinstance(st["regci"], pd.DataFrame)
    assert list(st["regci"].columns) == ["ci.low", "ci.up", "Estimate", "S.E.", "p-value"]

    st_ac = regci(x, y, nboot=199, autocor=True, seed=2)["regci"]
    assert st_ac.shape == (2, 5)
