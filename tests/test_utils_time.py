"""Unit tests and live R-vs-Python parity tests for openair data & time utilities."""

from __future__ import annotations

from datetime import date
import warnings

import numpy as np
import pandas as pd
import pytest

from pytopenair.data import load_mydata
from pytopenair.utils import (
    binData,
    bootMeanDF,
    cutData,
    datePad,
    selectByDate,
    selectRunning,
    splitByDate,
    timeAverage,
)
from tests.conftest import r_csv_to_df, r_json as _conftest_r_json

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


@pytest.fixture(scope="module")
def mydata_full() -> pd.DataFrame:
    return load_mydata()


@pytest.fixture(scope="module")
def dat_2003(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003)


@pytest.fixture(scope="module")
def dat_2003_jan(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003, month=1)


@pytest.fixture(scope="module")
def dat_2003_jun(mydata_full: pd.DataFrame) -> pd.DataFrame:
    return selectByDate(mydata_full, year=2003, month=6)


# =============================================================================
# cutData
# =============================================================================


def test_cut_data_structure_and_validation(dat_2003: pd.DataFrame, dat_2003_jun: pd.DataFrame):
    assert cutData(dat_2003_jun).equals(dat_2003_jun)
    assert cutData(dat_2003_jun, type=None).equals(dat_2003_jun)

    res_multi = cutData(dat_2003, type=["year", "month"])
    assert res_multi.shape[1] == dat_2003.shape[1] + 2
    assert res_multi.shape[0] == len(dat_2003)
    assert {"year", "month"}.issubset(res_multi.columns)

    res_named = cutData(dat_2003_jun, type="month", names="mon")
    assert "mon" in res_named.columns and "month" not in res_named.columns

    with pytest.raises(ValueError, match="Length"):
        cutData(dat_2003_jun, type=["year", "month"], names="just_one")

    with pytest.raises(ValueError, match="neither"):
        cutData(dat_2003_jun, type="not_a_column")

    no_na = dat_2003[dat_2003["nox"].notna()].copy()
    res_suf = cutData(no_na, type="nox", suffix="_cut")
    assert "nox_cut" in res_suf.columns
    assert pd.api.types.is_numeric_dtype(res_suf["nox"])


def test_cut_data_built_in_edge_cases(dat_2003: pd.DataFrame, dat_2003_jun: pd.DataFrame):
    assert list(cutData(dat_2003_jun, type="month")["month"].cat.categories) == ["June"]
    assert len(cutData(dat_2003_jun, type="month", drop="none")["month"].cat.categories) == 12

    wd_sun = cutData(dat_2003, type="weekday", start_day=0)
    assert wd_sun["weekday"].cat.categories[0] == "Sunday"

    south = cutData(dat_2003, type="season", hemisphere="southern")
    north = cutData(dat_2003, type="season", hemisphere="northern")
    assert list(south["season"].cat.categories) != list(north["season"].cat.categories)

    wint = cutData(dat_2003, type="season", start_season="winter")
    assert wint["season"].cat.categories[0].startswith("winter")

    # Constant numeric column & empty middle quantile bins
    const_df = pd.DataFrame({"z": [5.0] * 10})
    assert list(cutData(const_df, type="z")["z"].cat.categories) == ["z 5"]
    assert list(cutData(const_df, type="z", is_axis=True)["z"].cat.categories) == ["5"]

    sparse_df = pd.DataFrame({"z": [0.0, 10.0]})
    out_sparse = cutData(sparse_df, type="z")
    assert out_sparse["z"].astype(str).tolist() == ["z 0 to 2.5", "z 7.5 to 10"]
    assert len(out_sparse["z"].cat.categories) == 4

    # Row order independence
    rev_dat = dat_2003.iloc[::-1].reset_index(drop=True)
    for t in ("monthyear", "quarteryear", "seasonyear", "week"):
        assert list(cutData(rev_dat, type=t)[t].cat.categories) == list(
            cutData(dat_2003, type=t)[t].cat.categories
        )

    # drop='outside' with shuffled data
    shuf = dat_2003.sample(frac=1.0, random_state=1).reset_index(drop=True)
    for t in ("monthyear", "quarteryear", "seasonyear"):
        out_shuf = cutData(shuf, type=t, drop="outside")
        assert not out_shuf[t].isna().any()
        assert list(out_shuf[t].cat.categories) == list(
            cutData(dat_2003, type=t, drop="outside")[t].cat.categories
        )


def test_cut_data_parity_with_r(dat_2003: pd.DataFrame):
    # Test all built-in types on 2003 data (subsampled every 17th row for fast JSON transfer)
    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2003)
        d_sub <- dat[seq(1, nrow(dat), by = 17), ]
        types <- c("year", "hour", "week", "month", "monthyear", "quarter",
                   "quarteryear", "season", "seasonyear", "weekday", "weekend", "default")
        res <- list()
        for (t in types) {
          c_out <- cutData(d_sub, type = t)
          res[[t]] <- list(levels = levels(c_out[[t]]), vals = as.character(c_out[[t]]))
        }
        c_wd <- cutData(d_sub[!is.na(d_sub$wd), ], type = "wd", wd.res = 16)
        res[["wd16"]] <- list(levels = levels(c_wd$wd), vals = as.character(c_wd$wd))

        c_dst <- cutData(d_sub, type = "dst", local.tz = "Europe/London")
        res[["dst"]] <- list(levels = levels(c_dst$dst), vals = as.character(c_dst$dst))

        d_bst <- d_sub
        attr(d_bst$date, "tzone") <- "Europe/London"
        c_dl <- suppressWarnings(cutData(d_bst, type = "daylight", latitude = 51, longitude = -0.5))
        res[["daylight_bst"]] <- list(levels = levels(c_dl$daylight), vals = as.character(c_dl$daylight))

        c_nox <- cutData(d_sub[!is.na(d_sub$nox), ], type = "nox", n.levels = 4)
        res[["nox"]] <- list(levels = levels(c_nox$nox), vals = as.character(c_nox$nox))

        cat(.pyoa_to_json(res))
        """
    )

    d_sub = dat_2003.iloc[::17].reset_index(drop=True)
    for t in (
        "year",
        "hour",
        "week",
        "month",
        "monthyear",
        "quarter",
        "quarteryear",
        "season",
        "seasonyear",
        "weekday",
        "weekend",
        "default",
    ):
        py_res = cutData(d_sub, type=t)[t]
        r_lvls = [r_out[t]["levels"]] if isinstance(r_out[t]["levels"], str) else r_out[t]["levels"]
        assert list(py_res.cat.categories) == r_lvls, f"levels mismatch for {t}"
        assert py_res.astype(str).tolist() == r_out[t]["vals"], f"values mismatch for {t}"

    py_wd = cutData(d_sub[d_sub["wd"].notna()], type="wd", wd_res=16)["wd"]
    assert list(py_wd.cat.categories) == r_out["wd16"]["levels"]
    assert py_wd.astype(str).tolist() == r_out["wd16"]["vals"]

    py_dst = cutData(d_sub, type="dst", local_tz="Europe/London")["dst"]
    assert list(py_dst.cat.categories) == r_out["dst"]["levels"]
    assert py_dst.astype(str).tolist() == r_out["dst"]["vals"]

    d_bst = d_sub.copy()
    d_bst["date"] = d_bst["date"].dt.tz_convert("Europe/London")
    py_dl = cutData(d_bst, type="daylight", latitude=51.0, longitude=-0.5)["daylight"]
    assert list(py_dl.cat.categories) == r_out["daylight_bst"]["levels"]
    assert py_dl.astype(str).tolist() == r_out["daylight_bst"]["vals"]

    py_nox = cutData(d_sub[d_sub["nox"].notna()], type="nox", n_levels=4)["nox"]
    assert list(py_nox.cat.categories) == r_out["nox"]["levels"]
    assert py_nox.astype(str).tolist() == r_out["nox"]["vals"]


# =============================================================================
# selectByDate
# =============================================================================


def test_select_by_date_unit_and_validation(mydata_full: pd.DataFrame):
    res_empty = selectByDate(mydata_full, start="2020-01-01", end="2020-12-31")
    assert len(res_empty) == 0

    assert len(selectByDate(mydata_full)) == len(mydata_full)

    with pytest.raises(KeyError, match="date"):
        selectByDate(pd.DataFrame({"x": [1, 2, 3]}))

    bad = mydata_full.iloc[:10].copy()
    bad["date"] = bad["date"].astype(str)
    with pytest.raises(TypeError, match="date"):
        selectByDate(bad)

    with pytest.raises(ValueError, match="Could not parse"):
        selectByDate(mydata_full, start="2003-06")
    with pytest.raises(ValueError, match="Could not parse"):
        selectByDate(mydata_full, start="31/02/2003")
    with pytest.raises(ValueError, match="Could not parse"):
        selectByDate(mydata_full, start=2003)
    with pytest.raises(ValueError, match="single date"):
        selectByDate(mydata_full, start=["1/1/2003", "1/1/2004"])
    with pytest.raises(ValueError, match="single date"):
        selectByDate(mydata_full, end=np.nan)
    with pytest.raises(ValueError, match="month"):
        selectByDate(mydata_full, month=[1, 13])
    with pytest.raises(ValueError, match="hour"):
        selectByDate(mydata_full, hour=24)
    with pytest.raises(ValueError, match="day"):
        selectByDate(mydata_full, day=32)
    with pytest.raises(ValueError, match="day"):
        selectByDate(mydata_full, day="Funday")

    date_only_df = pd.DataFrame(
        {"date": [date(2003, 1, d) for d in range(1, 11)], "x": range(10)}
    )
    with pytest.raises(ValueError, match="hour"):
        selectByDate(date_only_df, hour=5)
    assert len(selectByDate(date_only_df, start="3/1/2003")) == 8

    # End as Date covers full day; leap year month format works
    res_leap = selectByDate(mydata_full, start="2004-02", end="2004-02", format="%Y-%m")
    assert res_leap["date"].min() == pd.Timestamp("2004-02-01 00:00:00", tz="GMT")
    assert res_leap["date"].max() == pd.Timestamp("2004-02-29 23:00:00", tz="GMT")

    res_date_end = selectByDate(mydata_full, start=date(2003, 1, 31), end=date(2003, 1, 31))
    assert len(res_date_end) == 24


def test_select_by_date_parity_with_r(mydata_full: pd.DataFrame):
    r_counts = r_json(
        """
        res <- list(
          s1 = nrow(selectByDate(mydata, start = "1/6/2003", end = "30/6/2003")),
          s2 = nrow(selectByDate(mydata, year = c(2003, 2005), month = c("jan", "jul"))),
          s3 = nrow(selectByDate(mydata, day = "weekday", hour = 7:19)),
          s4 = nrow(selectByDate(mydata, day = c("Mon", "Fri"))),
          s5 = nrow(selectByDate(mydata, start = "1/1/2003", end = "28/2/2003"))
        )
        cat(.pyoa_to_json(res))
        """
    )

    assert len(selectByDate(mydata_full, start="1/6/2003", end="30/6/2003")) == r_counts["s1"]
    assert len(selectByDate(mydata_full, year=[2003, 2005], month=["jan", "jul"])) == r_counts["s2"]
    assert len(selectByDate(mydata_full, day="weekday", hour=range(7, 20))) == r_counts["s3"]
    assert len(selectByDate(mydata_full, day=["Mon", "Fri"])) == r_counts["s4"]
    assert len(selectByDate(mydata_full, start="2003", end="2003-02", format=["%Y-%m", "%Y"])) == r_counts["s5"]


# =============================================================================
# splitByDate
# =============================================================================


def test_split_by_date_unit_and_edge_cases(dat_2003: pd.DataFrame):
    s_single = splitByDate(dat_2003, dates="1/7/2003", labels=["before", "after"])
    assert s_single.shape[1] == dat_2003.shape[1] + 1
    assert isinstance(s_single["split.by"].dtype, pd.CategoricalDtype)
    assert s_single["split.by"].cat.ordered
    assert list(s_single["split.by"].cat.categories) == ["before", "after"]

    # Boundary right=True vs right=False
    split_dt = pd.Timestamp("2003-07-01", tz="GMT")
    assert s_single.loc[s_single["date"] == split_dt, "split.by"].iloc[0] == "before"
    s_right_false = splitByDate(
        dat_2003, dates="1/7/2003", labels=["before", "after"], right=False
    )
    assert s_right_false.loc[s_right_false["date"] == split_dt, "split.by"].iloc[0] == "after"

    # Date-class data with POSIXct split & NA preservation
    df_date = pd.DataFrame({"date": [date(2020, 1, d) for d in range(1, 6)]})
    assert splitByDate(df_date, dates="2020-01-03", labels=["before", "after"])["split.by"].astype(str).tolist() == [
        "before",
        "before",
        "before",
        "after",
        "after",
    ]
    assert splitByDate(
        df_date, dates="2020-01-03", labels=["before", "after"], right=False
    )["split.by"].astype(str).tolist() == ["before", "before", "after", "after", "after"]

    # Automatic labels
    assert list(splitByDate(dat_2003, dates="1/7/2003")["split.by"].cat.categories) == [
        "before 2003-07-01",
        "after 2003-07-01",
    ]
    assert list(
        splitByDate(dat_2003, dates=["2003-04-01", "2003-10-01"])["split.by"].cat.categories
    ) == ["<= 2003-04-01", "2003-04-01 to 2003-10-01", "> 2003-10-01"]
    assert list(
        splitByDate(dat_2003, dates=["2003-04-01", "2003-10-01"], right=False)[
            "split.by"
        ].cat.categories
    ) == ["< 2003-04-01", "2003-04-01 to 2003-10-01", ">= 2003-10-01"]
    assert list(
        splitByDate(dat_2003, dates="2003-07-01 06:00:30")["split.by"].cat.categories
    ) == ["before 2003-07-01 06:00:30", "after 2003-07-01 06:00:30"]

    # Input data preserved (including NaT)
    inp = dat_2003.iloc[[2, 0, 1]].copy().reset_index(drop=True)
    inp.loc[1, "date"] = pd.NaT
    res_na = splitByDate(inp, dates="1/7/2003")
    assert pd.isna(res_na.loc[1, "split.by"])

    # Errors
    with pytest.raises(ValueError, match="mismatch"):
        splitByDate(dat_2003, dates="1/7/2003", labels=["only_one"])
    with pytest.raises(ValueError, match="increasing"):
        splitByDate(dat_2003, dates=["1/10/2003", "1/4/2003"], labels=["a", "b", "c"])
    with pytest.raises(ValueError, match="unique"):
        splitByDate(dat_2003, labels=["a", "a"])
    with pytest.raises(ValueError, match="name"):
        splitByDate(dat_2003, name="date")
    with pytest.raises(TypeError, match="right"):
        splitByDate(dat_2003, right="yes")  # type: ignore[arg-type]


def test_split_by_date_parity_with_r(dat_2003: pd.DataFrame):
    r_out = r_json(
        """
        dat <- selectByDate(mydata, year = 2003)
        d_sub <- dat[seq(1, nrow(dat), by = 50), ]
        s1 <- splitByDate(d_sub, dates = c("1/4/2003", "1/10/2003"), labels = c("early", "mid", "late"))
        gmt1 <- d_sub
        gmt1$date <- lubridate::with_tz(gmt1$date, "Etc/GMT-1")
        s2 <- splitByDate(gmt1, dates = "1/7/2003", labels = c("before", "after"))
        cat(.pyoa_to_json(list(
          s1_lvls = levels(s1$split.by), s1_vals = as.character(s1$split.by),
          s2_lvls = levels(s2$split.by), s2_vals = as.character(s2$split.by)
        )))
        """
    )

    d_sub = dat_2003.iloc[::50].reset_index(drop=True)
    py_s1 = splitByDate(d_sub, dates=["1/4/2003", "1/10/2003"], labels=["early", "mid", "late"])["split.by"]
    assert list(py_s1.cat.categories) == r_out["s1_lvls"]
    assert py_s1.astype(str).tolist() == r_out["s1_vals"]

    gmt1 = d_sub.copy()
    gmt1["date"] = gmt1["date"].dt.tz_convert("Etc/GMT-1")
    py_s2 = splitByDate(gmt1, dates="1/7/2003", labels=["before", "after"])["split.by"]
    assert list(py_s2.cat.categories) == r_out["s2_lvls"]
    assert py_s2.astype(str).tolist() == r_out["s2_vals"]


# =============================================================================
# datePad
# =============================================================================


def test_date_pad_unit_and_parity_with_r(mydata_full: pd.DataFrame):
    jan_week = selectByDate(mydata_full, year=2003, month=1, day=range(1, 8))
    gappy = jan_week.drop(index=[1, 4, 9]).reset_index(drop=True)

    padded = datePad(gappy)
    assert len(padded) == len(jan_week)
    assert padded["date"].min() == gappy["date"].min()
    assert padded["date"].max() == gappy["date"].max()
    assert not padded["date"].duplicated().any()
    assert padded.loc[padded["date"].isin(jan_week.loc[[1, 4, 9], "date"]), "no2"].isna().all()

    # Single row returned unchanged
    assert len(datePad(mydata_full.iloc[:1])) == 1
    with pytest.raises(KeyError, match="date"):
        datePad(pd.DataFrame({"no2": [1, 2, 3]}))

    # Date-class multi-day padding & error on sub-daily
    dd = pd.DataFrame({"date": [date(2020, 1, 1), date(2020, 1, 3), date(2020, 1, 7)], "x": [1, 2, 3]})
    dd_pad = datePad(dd)
    assert dd_pad["date"].tolist() == [date(2020, 1, 1), date(2020, 1, 3), date(2020, 1, 5), date(2020, 1, 7)]
    assert pd.isna(dd_pad.loc[2, "x"])
    with pytest.raises(ValueError, match="whole number of days"):
        datePad(dd, interval="1 hour")
    with pytest.raises(ValueError, match="whole number of days"):
        datePad(dd, interval="36 hour")

    # Live R parity for gap filling, explicit start/end, and 30-min fill=TRUE
    r_pad = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1, day = 1:2)
        gappy <- dat[-c(2, 5, 10), ]
        out <- datePad(gappy, start.date = "2002-12-31", interval = "30 min", fill = TRUE)
        out$date <- format(out$date, "%Y-%m-%d %H:%M:%S")
        write.csv(out[, c("date", "nox", "no2")], row.names = FALSE)
        """
    )
    day2 = selectByDate(mydata_full, year=2003, month=1, day=[1, 2])
    gappy2 = day2.drop(index=[1, 4, 9]).reset_index(drop=True)
    py_pad = datePad(gappy2, start_date="31/12/2002", interval="30 min", fill=True)
    assert py_pad["date"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist() == r_pad["date"].tolist()
    np.testing.assert_allclose(py_pad["nox"].to_numpy(), r_pad["nox"].to_numpy(), equal_nan=True)
    np.testing.assert_allclose(py_pad["no2"].to_numpy(), r_pad["no2"].to_numpy(), equal_nan=True)


# =============================================================================
# selectRunning
# =============================================================================


def test_select_running_unit_and_parity_with_r(dat_2003_jan: pd.DataFrame):
    dates = pd.date_range("2023-01-01 00:00", periods=20, freq="1h", tz="GMT")
    nox = [600.0] * 6 + [50.0] * 4 + [600.0] * 3 + [50.0] * 7
    syn = pd.DataFrame({"date": dates, "nox": nox})

    res_flag = selectRunning(syn, pollutant="nox", criterion=">", run_len=6, threshold=500, mode="flag")
    assert (res_flag.loc[0:5, "criterion"] == "yes").all()
    assert (res_flag.loc[10:12, "criterion"] == "no").all()

    res_filt = selectRunning(syn, pollutant="nox", criterion=">", run_len=6, threshold=500, mode="filter")
    assert len(res_filt) == 6
    assert (res_filt["nox"] > 500).all()

    res_lt = selectRunning(syn, pollutant="nox", criterion="<", run_len=4, threshold=100, mode="flag")
    assert (res_lt.loc[6:9, "criterion"] == "yes").all()
    assert (res_lt.loc[0:5, "criterion"] == "no").all()

    # Numeric strings converted with warning; non-numeric errors
    chr_df = dat_2003_jan.copy()
    chr_df["nox"] = chr_df["nox"].astype(str)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sr_chr = selectRunning(chr_df, pollutant="nox", criterion=">", run_len=5, threshold=100)
        assert any("Converted" in str(item.message) for item in w)

    bad_df = dat_2003_jan.copy()
    bad_df["nox"] = "a"
    with pytest.raises(TypeError, match="must be numeric"):
        selectRunning(bad_df, pollutant="nox", threshold=100)

    with pytest.raises(ValueError, match="criterion"):
        selectRunning(dat_2003_jan, criterion="~>")
    with pytest.raises(ValueError, match="mode"):
        selectRunning(dat_2003_jan, mode="summarise")

    # Live R parity on Jan 2003 (both flag and filter, and with type="weekend")
    r_sr = r_json(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        f1 <- selectRunning(dat, pollutant = "nox", criterion = ">", run.len = 5, threshold = 100, mode = "flag")
        f2 <- selectRunning(dat, pollutant = "nox", criterion = ">", run.len = 5, threshold = 100, mode = "filter")
        f3 <- selectRunning(dat, pollutant = "nox", criterion = ">=", run.len = 3, threshold = 200, type = "weekend", mode = "flag")
        cat(.pyoa_to_json(list(
          flag = as.character(f1$criterion),
          filt_dates = format(f2$date, "%Y-%m-%d %H:%M:%S"),
          wknd_flag = as.character(f3$criterion)
        )))
        """
    )

    py_f1 = selectRunning(dat_2003_jan, pollutant="nox", criterion=">", run_len=5, threshold=100, mode="flag")
    assert py_f1["criterion"].tolist() == r_sr["flag"]
    assert sr_chr["criterion"].tolist() == r_sr["flag"]

    py_f2 = selectRunning(dat_2003_jan, pollutant="nox", criterion=">", run_len=5, threshold=100, mode="filter")
    assert py_f2["date"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist() == r_sr["filt_dates"]

    py_f3 = selectRunning(
        dat_2003_jan, pollutant="nox", criterion=">=", run_len=3, threshold=200, type="weekend", mode="flag"
    )
    assert py_f3["criterion"].tolist() == r_sr["wknd_flag"]


# =============================================================================
# timeAverage
# =============================================================================


def test_time_average_validation_and_edge_cases(dat_2003: pd.DataFrame, dat_2003_jan: pd.DataFrame):
    with pytest.raises(ValueError, match="statistic"):
        timeAverage(dat_2003, avg_time="day", statistic="geometric_mean")
    with pytest.raises(ValueError, match="Data capture"):
        timeAverage(dat_2003, avg_time="day", data_thresh=101)
    with pytest.raises(ValueError, match="Percentile"):
        timeAverage(dat_2003, avg_time="day", statistic="percentile", percentile=110)
    with pytest.raises(ValueError, match="not recognised"):
        timeAverage(dat_2003, avg_time="fortnight")
    with pytest.raises(ValueError, match="start_date"):
        timeAverage(dat_2003_jan, start_date="foo")
    with pytest.raises(ValueError, match="end_date"):
        timeAverage(dat_2003_jan, end_date="12/31/2003")

    # Vector wd 350/10 case
    two_hrs = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-01 00:00", "2023-01-01 01:00"], utc=True).tz_convert("GMT"),
            "wd": [350.0, 10.0],
            "ws": [2.0, 2.0],
        }
    )
    res_wd = timeAverage(two_hrs, avg_time="day")
    assert res_wd["wd"].iloc[0] <= 10.0 or res_wd["wd"].iloc[0] >= 350.0


def test_time_average_parity_with_r(dat_2003: pd.DataFrame, dat_2003_jan: pd.DataFrame):
    # Compare day, month, year, 2 month, 3 day, season, data.thresh, vector.ws, statistics, expansion
    r_day = r_csv_to_df(
        """
        dat <- selectByDate(mydata, year = 2003)
        out <- timeAverage(dat, avg.time = "day", progress = FALSE)
        out$date <- format(out$date, "%Y-%m-%d %H:%M:%S")
        write.csv(out, row.names = FALSE)
        """
    )
    py_day = timeAverage(dat_2003, avg_time="day")
    assert len(py_day) == 365
    assert py_day["date"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist() == r_day["date"].tolist()
    for col in ("ws", "wd", "nox", "no2", "o3", "pm10"):
        np.testing.assert_allclose(py_day[col].to_numpy(), r_day[col].to_numpy(), rtol=1e-9, atol=1e-9, equal_nan=True)

    # Multi-unit & calendar & vector.ws & data.thresh & statistics
    r_checks = r_json(
        """
        dat <- selectByDate(mydata, year = 2003)
        dat1 <- selectByDate(mydata, year = 2003, month = 1)
        ta_2m <- timeAverage(dat, avg.time = "2 month", progress = FALSE)
        ta_3d <- timeAverage(dat, avg.time = "3 day", progress = FALSE)
        ta_sn <- timeAverage(dat, avg.time = "season", progress = FALSE)
        ta_vw <- timeAverage(dat1, avg.time = "day", vector.ws = TRUE, data.thresh = 75, progress = FALSE)
        ta_p95 <- timeAverage(dat, avg.time = "month", statistic = "percentile", percentile = 95, progress = FALSE)
        ta_dc <- timeAverage(dat1, avg.time = "day", statistic = "data.cap", progress = FALSE)
        ta_exp <- timeAverage(dat1, avg.time = "15 min", fill = TRUE, progress = FALSE)
        ta_type <- timeAverage(dat1, avg.time = "week", type = "weekend", progress = FALSE)
        cat(.pyoa_to_json(list(
          d2m = format(ta_2m$date, "%Y-%m-%d"), no2_2m = ta_2m$no2,
          d3d = format(ta_3d$date, "%Y-%m-%d"), no2_3d = ta_3d$no2,
          dsn = format(ta_sn$date, "%Y-%m-%d"), no2_sn = ta_sn$no2,
          ws_vw = ta_vw$ws, wd_vw = ta_vw$wd, no2_vw = ta_vw$no2,
          p95_no2 = ta_p95$no2,
          dc_nox = ta_dc$nox,
          exp_n = nrow(ta_exp), exp_no2_head = head(ta_exp$no2, 12),
          type_wknd = as.character(ta_type$weekend), type_no2 = ta_type$no2
        )))
        """
    )

    def to_arr(lst):
        return np.array([np.nan if v is None else float(v) for v in lst], dtype=np.float64)

    py_2m = timeAverage(dat_2003, avg_time="2 month")
    assert py_2m["date"].dt.strftime("%Y-%m-%d").tolist() == r_checks["d2m"]
    np.testing.assert_allclose(py_2m["no2"], to_arr(r_checks["no2_2m"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_3d = timeAverage(dat_2003, avg_time="3 day")
    assert py_3d["date"].dt.strftime("%Y-%m-%d").tolist() == r_checks["d3d"]
    np.testing.assert_allclose(py_3d["no2"], to_arr(r_checks["no2_3d"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_sn = timeAverage(dat_2003, avg_time="season")
    assert py_sn["date"].dt.strftime("%Y-%m-%d").tolist() == r_checks["dsn"]
    np.testing.assert_allclose(py_sn["no2"], to_arr(r_checks["no2_sn"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_vw = timeAverage(dat_2003_jan, avg_time="day", vector_ws=True, data_thresh=75)
    np.testing.assert_allclose(py_vw["ws"], to_arr(r_checks["ws_vw"]), rtol=1e-9, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(py_vw["wd"], to_arr(r_checks["wd_vw"]), rtol=1e-9, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(py_vw["no2"], to_arr(r_checks["no2_vw"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_p95 = timeAverage(dat_2003, avg_time="month", statistic="percentile", percentile=95)
    np.testing.assert_allclose(py_p95["no2"], to_arr(r_checks["p95_no2"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_dc = timeAverage(dat_2003_jan, avg_time="day", statistic="data.cap")
    np.testing.assert_allclose(py_dc["nox"], to_arr(r_checks["dc_nox"]), rtol=1e-9, atol=1e-9, equal_nan=True)

    py_exp = timeAverage(dat_2003_jan, avg_time="15 min", fill=True)
    assert len(py_exp) == r_checks["exp_n"]
    np.testing.assert_allclose(py_exp["no2"].iloc[:12], to_arr(r_checks["exp_no2_head"]), equal_nan=True)

    py_type = timeAverage(dat_2003_jan, avg_time="week", type="weekend")
    assert py_type["weekend"].astype(str).tolist() == r_checks["type_wknd"]
    np.testing.assert_allclose(py_type["no2"], to_arr(r_checks["type_no2"]), rtol=1e-9, atol=1e-9, equal_nan=True)


# =============================================================================
# binData & bootMeanDF
# =============================================================================


def test_bin_data_and_boot_mean_df_unit_and_parity(dat_2003_jan: pd.DataFrame):
    # bootMeanDF CLT deterministic path (n >= 1000) parity with R
    x_large = np.sin(np.arange(1, 1201, dtype=np.float64)) * 2.5 + 10.0
    py_bm = bootMeanDF(x_large, conf_int=0.95)
    r_bm = r_json(
        """
        x <- sin(seq_len(1200)) * 2.5 + 10.0
        res <- bootMeanDF(x, conf.int = 0.95)
        cat(.pyoa_to_json(as.list(res[1, ])))
        """
    )
    np.testing.assert_allclose(py_bm["mean"].iloc[0], r_bm["mean"], rtol=1e-9)
    np.testing.assert_allclose(py_bm["min"].iloc[0], r_bm["min"], rtol=1e-9)
    np.testing.assert_allclose(py_bm["max"].iloc[0], r_bm["max"], rtol=1e-9)
    assert int(py_bm["n"].iloc[0]) == r_bm["n"]

    # bootMeanDF edge cases
    assert pd.isna(bootMeanDF([np.nan] * 5)["min"].iloc[0])
    assert bootMeanDF([42.0])["n"].iloc[0] == 1
    with pytest.raises(TypeError, match="vector"):
        bootMeanDF(pd.DataFrame({"x": [1, 2]}))
    with pytest.raises(TypeError, match="must be numeric"):
        bootMeanDF([date(2020, 1, 1), date(2020, 1, 2)])

    # binData validation
    bad = dat_2003_jan.copy()
    bad["site"] = "a"
    with pytest.raises(TypeError, match="must be numeric"):
        binData(bad, bin="site", uncer="nox", B=20)
    with pytest.raises(KeyError, match="Can't find"):
        binData(dat_2003_jan, bin="nope", uncer="nox", B=20)

    # binData parity with R on intervals, breaks, n, and type
    r_bd = r_json(
        """
        dat <- selectByDate(mydata, year = 2003, month = 1)
        b_n <- binData(dat, bin = "ws", uncer = "nox", n = 10, B = 50)
        b_int <- binData(dat, bin = "ws", uncer = "nox", interval = 2, B = 50)
        b_brk <- binData(dat, bin = "ws", uncer = "nox", breaks = c(0, 2, 4, 6, 8, 15), B = 50)
        b_typ <- binData(dat, bin = "ws", uncer = "nox", type = "weekend", n = 5, B = 50)
        # Sort by interval/type factor level order for deterministic comparison
        b_n <- b_n[order(b_n$interval), ]
        b_int <- b_int[order(b_int$interval), ]
        b_brk <- b_brk[order(b_brk$interval), ]
        b_typ <- b_typ[order(b_typ$interval, b_typ$weekend), ]
        cat(.pyoa_to_json(list(
          n_int = as.character(b_n$interval), n_ws = b_n$ws, n_nox = b_n$nox, n_cnt = b_n$n,
          i_int = as.character(b_int$interval), i_nox = b_int$nox, i_cnt = b_int$n,
          k_int = as.character(b_brk$interval), k_nox = b_brk$nox, k_cnt = b_brk$n,
          t_int = as.character(b_typ$interval), t_wk = as.character(b_typ$weekend), t_nox = b_typ$nox
        )))
        """
    )

    py_bn = binData(dat_2003_jan, bin="ws", uncer="nox", n=10, B=50, rng=42)
    assert py_bn["interval"].astype(str).tolist() == r_bd["n_int"]
    np.testing.assert_allclose(py_bn["ws"], r_bd["n_ws"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(py_bn["nox"], r_bd["n_nox"], rtol=1e-9, atol=1e-9)
    assert py_bn["n"].tolist() == r_bd["n_cnt"]
    assert (py_bn["min"] <= py_bn["mean"]).all() and (py_bn["mean"] <= py_bn["max"]).all()

    py_bint = binData(dat_2003_jan, bin="ws", uncer="nox", interval=2, B=50, rng=42)
    assert py_bint["interval"].astype(str).tolist() == r_bd["i_int"]
    np.testing.assert_allclose(py_bint["nox"], r_bd["i_nox"], rtol=1e-9, atol=1e-9)
    assert py_bint["n"].tolist() == r_bd["i_cnt"]

    py_bbrk = binData(dat_2003_jan, bin="ws", uncer="nox", breaks=[0, 2, 4, 6, 8, 15], B=50, rng=42)
    assert py_bbrk["interval"].astype(str).tolist() == r_bd["k_int"]
    np.testing.assert_allclose(py_bbrk["nox"], r_bd["k_nox"], rtol=1e-9, atol=1e-9)
    assert py_bbrk["n"].tolist() == r_bd["k_cnt"]

    py_btyp = binData(dat_2003_jan, bin="ws", uncer="nox", type="weekend", n=5, B=50, rng=42)
    assert py_btyp["interval"].astype(str).tolist() == r_bd["t_int"]
    assert py_btyp["weekend"].astype(str).tolist() == r_bd["t_wk"]
    np.testing.assert_allclose(py_btyp["nox"], r_bd["t_nox"], rtol=1e-9, atol=1e-9)
