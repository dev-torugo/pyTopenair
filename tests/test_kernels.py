"""Parity tests for C++ kernels and mydata against R openair."""

from __future__ import annotations

import numpy as np
import pytest

from pytopenair.core import kernels
from pytopenair.data import load_mydata
from tests.conftest import r_json


def test_mydata_shape_and_columns():
    df = load_mydata()
    assert df.shape == (65533, 10)
    assert list(df.columns) == ["date", "ws", "wd", "nox", "no2", "o3", "pm10", "so2", "co", "pm25"]
    assert str(df["date"].dt.tz) == "GMT"


def test_kernels_match_r():
    x = [1.0, 2.0, np.nan, 4.0, 5.0, 8.0, 10.0, np.nan, 6.0, 3.0, 2.0, 4.0]
    r_x = "c(1, 2, NA, 4, 5, 8, 10, NA, 6, 3, 2, 4)"

    r_out = r_json(
        f"""
        x <- {r_x}
        g <- openair:::rolling_gaussian_cpp(x, sigma = 1.5, threshold = 0.5)
        ra <- openair:::rolling_average_cpp(x, width = 3L, alignment = "centre", threshold = 0.5, statistic = "both", probs = c(0.25, 0.75))
        kz <- openair:::kz_cpp(x, m = 3L, k = 2L, data_thresh = 0.5)
        kza <- openair:::kza_cpp(x, m = 3L, k = 2L, sensitivity = 1.0, data_thresh = 0.5)
        ws <- openair:::whittaker_smooth(x, lambda = 10.0, d = 2L)
        wb <- openair:::whittaker_baseline(x, lambda = 100.0, p = 0.01, d = 2L, n_iter = 5L)
        cat(.pyoa_to_json(list(
          g_val = g$values, g_cnt = g$counts,
          ra_val = ra$values, ra_q = ra$quantiles,
          kz = kz, kza = kza,
          ws = ws$smoothed, wb = wb$baseline
        )))
        """
    )

    def to_arr(lst):
        return np.array([np.nan if v is None else float(v) for v in lst], dtype=np.float64)

    g_py = kernels.rolling_gaussian_cpp(x, sigma=1.5, threshold=0.5)
    np.testing.assert_allclose(g_py["values"], to_arr(r_out["g_val"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_array_equal(g_py["counts"], np.array(r_out["g_cnt"]))

    ra_py = kernels.rolling_average_cpp(x, width=3, alignment="centre", threshold=0.5, statistic="both", probs=[0.25, 0.75])
    np.testing.assert_allclose(ra_py["values"], to_arr(r_out["ra_val"]), rtol=1e-10, atol=1e-10, equal_nan=True)
    r_q = np.array([[np.nan if v is None else float(v) for v in row] for row in r_out["ra_q"]], dtype=np.float64)
    np.testing.assert_allclose(ra_py["quantiles"], r_q, rtol=1e-10, atol=1e-10, equal_nan=True)

    kz_py = kernels.kz_cpp(x, m=3, k=2, data_thresh=0.5)
    np.testing.assert_allclose(kz_py, to_arr(r_out["kz"]), rtol=1e-10, atol=1e-10, equal_nan=True)

    kza_py = kernels.kza_cpp(x, m=3, k=2, sensitivity=1.0, data_thresh=0.5)
    np.testing.assert_allclose(kza_py, to_arr(r_out["kza"]), rtol=1e-10, atol=1e-10, equal_nan=True)

    ws_py = kernels.whittaker_smooth(x, lam=10.0, d=2)
    np.testing.assert_allclose(ws_py["smoothed"], to_arr(r_out["ws"]), rtol=1e-9, atol=1e-9)

    wb_py = kernels.whittaker_baseline(x, lam=100.0, p=0.01, d=2, n_iter=5)
    np.testing.assert_allclose(wb_py["baseline"], to_arr(r_out["wb"]), rtol=1e-9, atol=1e-9)
