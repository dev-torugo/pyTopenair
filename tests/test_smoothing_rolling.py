"""Comprehensive tests and R parity checks for rolling and smoothing functions."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pytopenair.data import load_mydata
from pytopenair.utils.rolling import rollingMean, rollingQuantile
from pytopenair.utils.select_by_date import selectByDate
from pytopenair.utils.smoothing import (
    GaussianSmooth,
    WhittakerSmooth,
    kzFilter,
    kzaFilter,
)
from tests.conftest import r_json


@pytest.fixture(scope="module")
def jan_2003() -> pd.DataFrame:
    df = load_mydata()
    return selectByDate(df, year=2003, month=1).reset_index(drop=True)


@pytest.fixture(scope="module")
def q1_2003() -> pd.DataFrame:
    df = load_mydata()
    return selectByDate(df, year=2003, month=[1, 2, 3]).reset_index(drop=True)


@pytest.fixture(scope="module")
def year_2003() -> pd.DataFrame:
    df = load_mydata()
    return selectByDate(df, year=2003).reset_index(drop=True)


def _to_float_arr(lst: list) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in lst], dtype=np.float64)


# ---------------------------------------------------------------------------
# rollingMean (mirrors test-rollingMean.R)
# ---------------------------------------------------------------------------


def test_rolling_mean_structure_and_naming(jan_2003: pd.DataFrame):
    res = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=0)
    assert isinstance(res, pd.DataFrame)
    assert len(res) == len(jan_2003)
    assert "rolling8o3" in res.columns
    assert "n_o3" in res.columns

    named = rollingMean(jan_2003, pollutant="o3", width=8, new_name="o3_8h", data_thresh=0)
    assert "o3_8h" in named.columns
    assert "rolling8o3" not in named.columns


def test_rolling_mean_numerical_sanity(jan_2003: pd.DataFrame):
    res = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=0)
    assert pd.api.types.is_numeric_dtype(res["rolling8o3"])
    assert (res["n_o3"] >= 0).all()
    assert (res["n_o3"] <= 8).all()

    obs_min, obs_max = jan_2003["o3"].min(), jan_2003["o3"].max()
    non_na = res["rolling8o3"].dropna()
    assert (non_na >= obs_min - 1e-12).all()
    assert (non_na <= obs_max + 1e-12).all()

    narrow = rollingMean(jan_2003, pollutant="o3", width=2, data_thresh=0)["rolling2o3"]
    wide = rollingMean(jan_2003, pollutant="o3", width=24, data_thresh=0)["rolling24o3"]
    assert wide.var(ddof=1) < narrow.var(ddof=1)

    w1 = rollingMean(jan_2003, pollutant="o3", width=1, data_thresh=0)
    mask = jan_2003["o3"].notna()
    np.testing.assert_allclose(w1.loc[mask, "rolling1o3"], jan_2003.loc[mask, "o3"], atol=1e-6)


def test_rolling_mean_alignment_and_thresh(jan_2003: pd.DataFrame):
    r_right = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=100, align="right")
    r_left = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=100, align="left")
    assert not np.allclose(
        r_right["rolling8o3"].fillna(-999), r_left["rolling8o3"].fillna(-999)
    )
    assert r_right["rolling8o3"].iloc[:7].isna().all()
    assert pd.notna(r_right["rolling8o3"].iloc[-1])
    assert r_left["rolling8o3"].iloc[-7:].isna().all()
    assert pd.notna(r_left["rolling8o3"].iloc[0])

    c1 = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=0, align="center")
    c2 = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=0, align="centre")
    pd.testing.assert_frame_equal(c1, c2)

    gaps = jan_2003.copy()
    gaps.loc[gaps.index[::7], "o3"] = np.nan
    low = rollingMean(gaps, pollutant="o3", width=8, data_thresh=0)
    high = rollingMean(gaps, pollutant="o3", width=8, data_thresh=100)
    assert high["rolling8o3"].isna().sum() >= low["rolling8o3"].isna().sum()


def test_rolling_mean_edge_cases_and_validation(jan_2003: pd.DataFrame):
    all_na = jan_2003.copy()
    all_na["o3"] = np.nan
    out_na = rollingMean(all_na, pollutant="o3", width=8, data_thresh=0)
    assert out_na["rolling8o3"].isna().all()

    dat_gap = jan_2003[~jan_2003["date"].dt.hour.isin([12, 13, 14])].copy()
    padded = rollingMean(dat_gap, pollutant="o3", width=8, data_thresh=0, date_pad=True)
    assert len(padded) == len(dat_gap)

    bad = jan_2003.copy()
    bad["o3"] = "a"
    with pytest.raises(TypeError, match="must be numeric"):
        rollingMean(bad, pollutant="o3", width=8)

    chr_df = jan_2003.copy()
    chr_df["o3"] = chr_df["o3"].astype(str)
    with pytest.warns(UserWarning, match="Converted"):
        out_chr = rollingMean(chr_df, pollutant="o3", width=8, data_thresh=0)
    ref = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=0)
    np.testing.assert_allclose(out_chr["rolling8o3"], ref["rolling8o3"], equal_nan=True)

    with pytest.raises(KeyError, match="Can't find"):
        rollingMean(jan_2003, pollutant="nope", width=8)

    with pytest.raises(ValueError, match="data_thresh"):
        rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=-1)
    with pytest.raises(ValueError, match="data_thresh"):
        rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=101)
    with pytest.raises(ValueError, match="align"):
        rollingMean(jan_2003, pollutant="o3", width=8, align="diagonal")


# ---------------------------------------------------------------------------
# rollingQuantile (mirrors test-rollingQuantile.R)
# ---------------------------------------------------------------------------


def test_rolling_quantile_structure_and_naming(q1_2003: pd.DataFrame):
    res = rollingQuantile(q1_2003, pollutant="o3", width=8, probs=0.5)
    assert len(res) == len(q1_2003)
    assert "q_o3_0.5" in res.columns
    assert "n_o3" in res.columns

    rm = rollingMean(q1_2003, pollutant="o3", width=8)
    np.testing.assert_array_equal(res["n_o3"], rm["n_o3"])

    multi = rollingQuantile(q1_2003, pollutant="o3", width=8, probs=[0.05, 0.95])
    assert {"q_o3_0.05", "q_o3_0.95"}.issubset(multi.columns)

    named = rollingQuantile(
        q1_2003, pollutant="o3", width=8, probs=[0.05, 0.95], new_name=["o3_low", "o3_high"]
    )
    assert {"o3_low", "o3_high"}.issubset(named.columns)
    assert not {"q_o3_0.05", "q_o3_0.95"}.intersection(named.columns)
    np.testing.assert_allclose(named["o3_low"], multi["q_o3_0.05"], equal_nan=True)
    np.testing.assert_allclose(named["o3_high"], multi["q_o3_0.95"], equal_nan=True)

    with pytest.raises(ValueError, match="new_name"):
        rollingQuantile(q1_2003, probs=[0.05, 0.95], new_name="one")
    with pytest.raises(ValueError, match="new_name"):
        rollingQuantile(q1_2003, probs=[0.05, 0.95], new_name=["a", "a"])
    with pytest.raises(ValueError, match="new_name"):
        rollingQuantile(q1_2003, probs=0.5, new_name=1)  # type: ignore[arg-type]


def test_rolling_quantile_sanity_alignment_and_validation(q1_2003: pd.DataFrame):
    res = rollingQuantile(q1_2003, pollutant="o3", width=8, probs=[0.1, 0.9], data_thresh=0)
    both = res["q_o3_0.1"].notna() & res["q_o3_0.9"].notna()
    assert (res.loc[both, "q_o3_0.9"] >= res.loc[both, "q_o3_0.1"]).all()

    r_right = rollingQuantile(
        q1_2003, pollutant="o3", width=24, probs=0.5, align="right", data_thresh=100
    )
    r_left = rollingQuantile(
        q1_2003, pollutant="o3", width=24, probs=0.5, align="left", data_thresh=100
    )
    assert r_right["q_o3_0.5"].iloc[:23].isna().all()
    assert pd.notna(r_right["q_o3_0.5"].iloc[-1])
    assert r_left["q_o3_0.5"].iloc[-23:].isna().all()
    assert pd.notna(r_left["q_o3_0.5"].iloc[0])

    with pytest.raises(ValueError, match="probs"):
        rollingQuantile(q1_2003, pollutant="o3", width=8, probs=-0.1)
    with pytest.raises(ValueError, match="probs"):
        rollingQuantile(q1_2003, pollutant="o3", width=8, probs=1.1)

    w1 = rollingQuantile(q1_2003, pollutant="o3", width=1, probs=0.5, data_thresh=0)
    mask = q1_2003["o3"].notna()
    np.testing.assert_allclose(w1.loc[mask, "q_o3_0.5"], q1_2003.loc[mask, "o3"], atol=1e-6)

    dat_gap = q1_2003[q1_2003["date"].dt.month != 2].copy()
    padded = rollingQuantile(dat_gap, pollutant="o3", width=8, probs=0.5, date_pad=True)
    assert len(padded) == len(dat_gap)


# ---------------------------------------------------------------------------
# GaussianSmooth (mirrors test-GaussianSmooth.R)
# ---------------------------------------------------------------------------


def test_gaussian_smooth_behavior(q1_2003: pd.DataFrame):
    res = GaussianSmooth(q1_2003, pollutant="o3", sigma=24)
    assert len(res) == len(q1_2003)
    assert {"smooth_o3", "n_o3"}.issubset(res.columns)
    assert (res["n_o3"] >= 0).all()

    named = GaussianSmooth(q1_2003, pollutant="o3", sigma=24, new_name="o3_gauss")
    assert "o3_gauss" in named.columns
    assert "smooth_o3" not in named.columns
    assert "n_o3" in named.columns

    multi = GaussianSmooth(q1_2003, pollutant=["o3", "no2"], sigma=24)
    assert {"smooth_o3", "smooth_no2", "n_o3", "n_no2"}.issubset(multi.columns)

    with pytest.warns(UserWarning, match="does not match"):
        GaussianSmooth(q1_2003, pollutant=["o3", "no2"], sigma=24, new_name="just_one")

    narrow = GaussianSmooth(q1_2003, pollutant="o3", sigma=2, data_thresh=0)["smooth_o3"]
    wide = GaussianSmooth(q1_2003, pollutant="o3", sigma=120, data_thresh=0)["smooth_o3"]
    assert wide.var(ddof=1) < narrow.var(ddof=1)

    res_nopad = GaussianSmooth(q1_2003, pollutant="o3", sigma=24, date_pad=False)
    res_pad = GaussianSmooth(q1_2003, pollutant="o3", sigma=24, date_pad=True)
    np.testing.assert_allclose(res_nopad["smooth_o3"], res_pad["smooth_o3"], equal_nan=True)

    with pytest.raises(ValueError, match="data_thresh"):
        GaussianSmooth(q1_2003, pollutant="o3", sigma=24, data_thresh=-1)
    with pytest.raises(ValueError, match="data_thresh"):
        GaussianSmooth(q1_2003, pollutant="o3", sigma=24, data_thresh=101)


# ---------------------------------------------------------------------------
# WhittakerSmooth (mirrors test-WhittakerSmooth.R)
# ---------------------------------------------------------------------------


def test_whittaker_smooth_behavior(year_2003: pd.DataFrame):
    res = WhittakerSmooth(year_2003, pollutant="o3", lambda_=100)
    assert len(res) == len(year_2003)
    assert "smooth_o3" in res.columns

    named = WhittakerSmooth(year_2003, pollutant="o3", lambda_=100, new_name="o3_smooth")
    assert "o3_smooth" in named.columns
    assert "smooth_o3" not in named.columns

    multi = WhittakerSmooth(year_2003, pollutant=["o3", "no2"], lambda_=100)
    assert {"smooth_o3", "smooth_no2"}.issubset(multi.columns)

    s_low = WhittakerSmooth(year_2003, pollutant="o3", lambda_=1)["smooth_o3"]
    s_high = WhittakerSmooth(year_2003, pollutant="o3", lambda_=1e6)["smooth_o3"]
    assert s_high.var(ddof=1) < s_low.var(ddof=1)

    bl = WhittakerSmooth(year_2003, pollutant="o3", lambda_=100, p=0.05)
    assert {"o3_baseline", "o3_increment"}.issubset(bl.columns)
    assert "smooth_o3" not in bl.columns
    non_na = year_2003["o3"].notna() & bl["o3_baseline"].notna()
    np.testing.assert_allclose(
        bl.loc[non_na, "o3_increment"],
        year_2003.loc[non_na, "o3"] - bl.loc[non_na, "o3_baseline"],
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="between 0 and 1"):
        WhittakerSmooth(year_2003, pollutant="o3", lambda_=100, p=1.5)
    with pytest.raises(ValueError, match="length 1 or the same length"):
        WhittakerSmooth(year_2003, pollutant=["o3", "no2"], lambda_=100, p=[0.01, 0.05, 0.1])
    with pytest.warns(UserWarning, match="ignored"):
        WhittakerSmooth(year_2003, pollutant="o3", lambda_=100, p=0.05, new_name="ignored")

    dat_gap = year_2003[year_2003["date"].dt.month != 6].copy()
    padded = WhittakerSmooth(dat_gap, pollutant="o3", lambda_=100, date_pad=True)
    assert len(padded) == len(dat_gap)


# ---------------------------------------------------------------------------
# kzFilter & kzaFilter
# ---------------------------------------------------------------------------


def test_kz_and_kza_filter_structure_and_validation(q1_2003: pd.DataFrame):
    with pytest.raises(ValueError, match="at least 3"):
        kzFilter(q1_2003, pollutant="o3", m=[2, 5])
    with pytest.raises(ValueError, match="length 1 or"):
        kzFilter(q1_2003, pollutant="o3", m=[3, 13], k=[2, 3, 4])
    with pytest.raises(ValueError, match="at least 1"):
        kzaFilter(q1_2003, pollutant="o3", m=[3, 13], k=0)

    with pytest.warns(UserWarning, match="numbered names"):
        single_m = kzFilter(q1_2003, pollutant="o3", m=5, k=2)
    assert {"kz_5", "comp_1", "comp_2"}.issubset(single_m.columns)

    with pytest.warns(UserWarning, match="numbered names"):
        no_comp = kzFilter(q1_2003, pollutant="o3", m=[3, 13], k=2, components=False)
    assert {"kz_3", "kz_13"}.issubset(no_comp.columns)
    assert "sub_day" not in no_comp.columns

    # Exact decomposition identity: sum of components == original pollutant where all non-NA
    dec = kzFilter(
        q1_2003,
        pollutant="o3",
        m=[3, 13],
        k=[3, 3],
        comp_names=["fast", "mid", "slow"],
    )
    valid = dec[["o3", "fast", "mid", "slow"]].notna().all(axis=1)
    np.testing.assert_allclose(
        dec.loc[valid, "fast"] + dec.loc[valid, "mid"] + dec.loc[valid, "slow"],
        dec.loc[valid, "o3"],
        atol=1e-12,
    )

    # KZA decomposition identity too
    dec_kza = kzaFilter(
        q1_2003,
        pollutant="o3",
        m=[3, 13],
        k=[3, 3],
        sensitivity=1.5,
        comp_names=["fast", "mid", "slow"],
    )
    valid_a = dec_kza[["o3", "fast", "mid", "slow"]].notna().all(axis=1)
    np.testing.assert_allclose(
        dec_kza.loc[valid_a, "fast"] + dec_kza.loc[valid_a, "mid"] + dec_kza.loc[valid_a, "slow"],
        dec_kza.loc[valid_a, "o3"],
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Live R openair parity tests
# ---------------------------------------------------------------------------


def test_r_parity_rolling_mean_and_quantile(jan_2003: pd.DataFrame):
    # Include a gap in the slice to test date_pad = TRUE parity as well
    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        rm_c <- rollingMean(dat, pollutant = "o3", width = 8, data.thresh = 50, align = "centre")
        rm_r <- rollingMean(dat, pollutant = "o3", width = 8, data.thresh = 75, align = "right")
        rm_t <- rollingMean(dat, pollutant = "o3", width = 6, data.thresh = 0, type = "weekday")

        dat_gap <- dat[!(lubridate::hour(dat$date) %in% 12:14), ]
        rm_pad <- rollingMean(dat_gap, pollutant = "o3", width = 8, data.thresh = 50, date.pad = TRUE)

        rq <- rollingQuantile(
          dat, pollutant = "o3", width = 12, data.thresh = 50,
          align = "left", probs = c(0.05, 0.5, 0.95)
        )

        cat(.pyoa_to_json(list(
          rm_c_val = rm_c$rolling8o3,
          rm_c_n = rm_c$n_o3,
          rm_r_val = rm_r$rolling8o3,
          rm_t_val = rm_t$rolling6o3,
          rm_pad_val = rm_pad$rolling8o3,
          rq_05 = rq$q_o3_0.05,
          rq_50 = rq$q_o3_0.5,
          rq_95 = rq$q_o3_0.95,
          rq_n = if ("n_o3" %in% names(rq)) rq$n_o3 else rq$counts
        )))
        """
    )

    py_c = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=50, align="centre")
    np.testing.assert_allclose(py_c["rolling8o3"], _to_float_arr(r_out["rm_c_val"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_array_equal(py_c["n_o3"], np.array(r_out["rm_c_n"], dtype=np.int64))

    py_r = rollingMean(jan_2003, pollutant="o3", width=8, data_thresh=75, align="right")
    np.testing.assert_allclose(py_r["rolling8o3"], _to_float_arr(r_out["rm_r_val"]), rtol=1e-10, atol=1e-10, equal_nan=True)

    py_t = rollingMean(jan_2003, pollutant="o3", width=6, data_thresh=0, type="weekday")
    np.testing.assert_allclose(py_t["rolling6o3"], _to_float_arr(r_out["rm_t_val"]), rtol=1e-10, atol=1e-10, equal_nan=True)

    dat_gap = jan_2003[~jan_2003["date"].dt.hour.isin([12, 13, 14])].copy()
    py_pad = rollingMean(dat_gap, pollutant="o3", width=8, data_thresh=50, date_pad=True)
    np.testing.assert_allclose(py_pad["rolling8o3"], _to_float_arr(r_out["rm_pad_val"]), rtol=1e-10, atol=1e-10, equal_nan=True)

    py_rq = rollingQuantile(
        jan_2003,
        pollutant="o3",
        width=12,
        data_thresh=50,
        align="left",
        probs=[0.05, 0.5, 0.95],
    )
    np.testing.assert_allclose(py_rq["q_o3_0.05"], _to_float_arr(r_out["rq_05"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(py_rq["q_o3_0.5"], _to_float_arr(r_out["rq_50"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(py_rq["q_o3_0.95"], _to_float_arr(r_out["rq_95"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_array_equal(py_rq["n_o3"], np.array(r_out["rq_n"], dtype=np.int64))


def test_r_parity_gaussian_and_whittaker(jan_2003: pd.DataFrame):
    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        gs <- GaussianSmooth(dat, pollutant = c("o3", "no2"), sigma = 6, data.thresh = 25)

        dat_gap <- dat[!(lubridate::hour(dat$date) %in% 12:14), ]
        gs_pad <- GaussianSmooth(dat_gap, pollutant = "o3", sigma = 6, data.thresh = 25, date.pad = TRUE)

        ws1 <- WhittakerSmooth(dat, pollutant = "o3", lambda = 50, d = 1)
        ws2 <- WhittakerSmooth(dat, pollutant = c("o3", "no2"), lambda = 100, d = 2)

        # Leading/trailing NA trimming in ALS baseline mode
        dat_trim <- dat
        dat_trim$o3[1:5] <- NA_real_
        dat_trim$o3[(nrow(dat_trim)-3):nrow(dat_trim)] <- NA_real_
        wb <- WhittakerSmooth(dat_trim, pollutant = "o3", lambda = 100, d = 2, p = 0.05)

        cat(.pyoa_to_json(list(
          gs_o3 = gs$smooth_o3,
          gs_no2 = gs$smooth_no2,
          gs_n_o3 = gs$n_o3,
          gs_pad_o3 = gs_pad$smooth_o3,
          ws1_o3 = ws1$smooth_o3,
          ws2_o3 = ws2$smooth_o3,
          ws2_no2 = ws2$smooth_no2,
          wb_base = wb$o3_baseline,
          wb_inc = wb$o3_increment
        )))
        """
    )

    py_gs = GaussianSmooth(jan_2003, pollutant=["o3", "no2"], sigma=6, data_thresh=25)
    np.testing.assert_allclose(py_gs["smooth_o3"], _to_float_arr(r_out["gs_o3"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(py_gs["smooth_no2"], _to_float_arr(r_out["gs_no2"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_array_equal(py_gs["n_o3"], np.array(r_out["gs_n_o3"], dtype=np.int64))

    dat_gap = jan_2003[~jan_2003["date"].dt.hour.isin([12, 13, 14])].copy()
    py_gs_pad = GaussianSmooth(dat_gap, pollutant="o3", sigma=6, data_thresh=25, date_pad=True)
    np.testing.assert_allclose(py_gs_pad["smooth_o3"], _to_float_arr(r_out["gs_pad_o3"]), rtol=1e-10, atol=1e-10, equal_nan=True)

    py_ws1 = WhittakerSmooth(jan_2003, pollutant="o3", lambda_=50, d=1)
    np.testing.assert_allclose(py_ws1["smooth_o3"], _to_float_arr(r_out["ws1_o3"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_ws2 = WhittakerSmooth(jan_2003, pollutant=["o3", "no2"], lambda_=100, d=2)
    np.testing.assert_allclose(py_ws2["smooth_o3"], _to_float_arr(r_out["ws2_o3"]), rtol=1e-9, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(py_ws2["smooth_no2"], _to_float_arr(r_out["ws2_no2"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    dat_trim = jan_2003.copy()
    dat_trim.iloc[:5, dat_trim.columns.get_loc("o3")] = np.nan
    dat_trim.iloc[-4:, dat_trim.columns.get_loc("o3")] = np.nan
    py_wb = WhittakerSmooth(dat_trim, pollutant="o3", lambda_=100, d=2, p=0.05)
    np.testing.assert_allclose(py_wb["o3_baseline"], _to_float_arr(r_out["wb_base"]), rtol=1e-9, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(py_wb["o3_increment"], _to_float_arr(r_out["wb_inc"]), rtol=1e-9, atol=1e-9, equal_nan=True)


def test_whittaker_gcv_and_inf_handling(jan_2003: pd.DataFrame):
    df_inf = jan_2003.copy()
    df_inf.loc[df_inf.index[10], "o3"] = np.inf
    df_inf.loc[df_inf.index[20], "o3"] = -np.inf

    res_inf = WhittakerSmooth(df_inf, pollutant="o3", lambda_=24, d=2)
    assert np.isfinite(res_inf["smooth_o3"]).all()

    # Keyword aliases lam= and **{"lambda": ...}
    res_lam = WhittakerSmooth(jan_2003, pollutant="o3", lam=24, d=2)
    res_kw = WhittakerSmooth(jan_2003, pollutant="o3", d=2, **{"lambda": 24})
    res_def = WhittakerSmooth(jan_2003, pollutant="o3", lambda_=24, d=2)
    np.testing.assert_allclose(res_lam["smooth_o3"], res_def["smooth_o3"])
    np.testing.assert_allclose(res_kw["smooth_o3"], res_def["smooth_o3"])

    res_gcv = WhittakerSmooth(jan_2003, pollutant="o3", lambda_=None, d=2)
    assert np.isfinite(res_gcv["smooth_o3"]).all()

    # Short < 3 valid obs warns and returns NaN
    tiny = jan_2003.iloc[:5].copy()
    tiny["o3"] = np.nan
    tiny.iloc[0, tiny.columns.get_loc("o3")] = 10.0
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res_tiny = WhittakerSmooth(tiny, pollutant="o3", lambda_=24)
    assert any("Not enough" in str(w.message) for w in rec)
    assert res_tiny["smooth_o3"].isna().all()


def test_r_parity_kz_and_kza_filter(jan_2003: pd.DataFrame):
    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        kz1 <- kzFilter(
          dat, pollutant = "o3", m = c(3L, 13L, 49L), k = c(5L, 5L, 3L),
          comp.names = c("sub_day", "diurnal", "synoptic", "trend")
        )
        kz_narrow <- kzFilter(
          dat[1:25, ], pollutant = c("o3", "no2"), m = c(3L, 9L), k = 2L,
          comp.names = c("fast", "mid", "slow"), to_narrow = TRUE
        )
        kza1 <- kzaFilter(
          dat, pollutant = "o3", m = c(3L, 13L), k = 3L, sensitivity = 1.5,
          comp.names = c("fast", "mid", "slow")
        )
        cat(.pyoa_to_json(list(
          kz_3 = kz1$kz_3,
          kz_13 = kz1$kz_13,
          kz_49 = kz1$kz_49,
          sub_day = kz1$sub_day,
          diurnal = kz1$diurnal,
          synoptic = kz1$synoptic,
          trend = kz1$trend,
          narrow_comp_idx = as.integer(kz_narrow$component),
          narrow_val = kz_narrow$value,
          kza_3 = kza1$kza_3,
          kza_13 = kza1$kza_13,
          kza_fast = kza1$fast,
          kza_slow = kza1$slow
        )))
        """
    )

    py_kz = kzFilter(
        jan_2003,
        pollutant="o3",
        m=[3, 13, 49],
        k=[5, 5, 3],
        comp_names=["sub_day", "diurnal", "synoptic", "trend"],
    )
    for col in ("kz_3", "kz_13", "kz_49", "sub_day", "diurnal", "synoptic", "trend"):
        np.testing.assert_allclose(
            py_kz[col], _to_float_arr(r_out[col]), rtol=1e-10, atol=1e-10, equal_nan=True
        )

    py_narrow = kzFilter(
        jan_2003.iloc[:25].copy(),
        pollutant=["o3", "no2"],
        m=[3, 9],
        k=2,
        comp_names=["fast", "mid", "slow"],
        to_narrow=True,
    )
    # R factor codes are 1-based into categories
    assert (py_narrow["component"].cat.codes.to_numpy() + 1).tolist() == r_out["narrow_comp_idx"]
    assert list(py_narrow["component"].cat.categories) == [
        "fast_o3",
        "mid_o3",
        "slow_o3",
        "fast_no2",
        "mid_no2",
        "slow_no2",
    ]
    np.testing.assert_allclose(
        py_narrow["value"], _to_float_arr(r_out["narrow_val"]), rtol=1e-10, atol=1e-10, equal_nan=True
    )

    py_kza = kzaFilter(
        jan_2003,
        pollutant="o3",
        m=[3, 13],
        k=3,
        sensitivity=1.5,
        comp_names=["fast", "mid", "slow"],
    )
    np.testing.assert_allclose(py_kza["kza_3"], _to_float_arr(r_out["kza_3"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(py_kza["kza_13"], _to_float_arr(r_out["kza_13"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(py_kza["fast"], _to_float_arr(r_out["kza_fast"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(py_kza["slow"], _to_float_arr(r_out["kza_slow"]), rtol=1e-10, atol=1e-10, equal_nan=True)
