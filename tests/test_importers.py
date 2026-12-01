"""Offline unit and parity tests for all 13 openair importer functions."""

from __future__ import annotations

import gzip
import io
import os
import subprocess
import tempfile
from unittest.mock import MagicMock, patch
import warnings

import numpy as np
import pandas as pd
import pytest

from pytopenair.importers import (
    importADMS,
    importAQE,
    importAURN,
    importEurope,
    importImperial,
    importKCL,
    importLocal,
    importMeta,
    importNI,
    importSAQN,
    importTraj,
    importUKAQ,
    importWAQN,
)
from pytopenair.importers._r_io import parse_r_bytes, read_rdata_bytes, read_rds_bytes
from pytopenair.importers._utils import normalise_source, ukaq_network_info
from pytopenair.importers.adms import simplify_names_adms
from tests.conftest import run_r


def _make_mock_response(content: bytes, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    return resp


def _r_save_bytes(r_expr: str, ext: str = ".rds") -> bytes:
    """Use Rscript to serialize an R object/workspace to real .rds or .RData bytes."""
    import shutil
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript is not available in this environment")
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, f"obj{ext}")
        script = f"{r_expr}\n" + (
            f"saveRDS(obj, '{path}')" if ext == ".rds" else f"save(list = objs, file = '{path}')"
        )
        subprocess.run(["Rscript", "-e", script], check=True)
        with open(path, "rb") as fh:
            return fh.read()


# ---------------------------------------------------------------------------
# Fixtures mimicking R test-importMeta.R and test-importUKAQ.R
# ---------------------------------------------------------------------------

def _fake_raw_meta(
    code,
    site,
    location_type,
    latitude,
    longitude,
    parameter,
    start_date,
    end_date,
    ratified_to="2020-12-31",
    **extra,
) -> pd.DataFrame:
    n = len(code)
    data = {
        "site_id": code,
        "site_name": site,
        "location_type": location_type,
        "latitude": latitude,
        "longitude": longitude,
        "parameter": parameter,
        "Parameter_name": parameter,
        "start_date": start_date,
        "end_date": end_date,
        "ratified_to": [ratified_to] * n,
        "zone": ["Zone"] * n,
        "agglomeration": [np.nan] * n,
        "local_authority": ["Authority"] * n,
    }
    data.update(extra)
    return pd.DataFrame(data)


FAKE_AURN_META = _fake_raw_meta(
    code=["MY1", "MY1", "MY1", "NOTT", "NOTT", "CLOS", "GLA4"],
    site=[
        "London Marylebone Road",
        "London Marylebone Road",
        "London Marylebone Road",
        "Nottingham Centre",
        "Nottingham Centre",
        "Closed Site",
        "Glasgow Kerbside",
    ],
    location_type=[
        "Urban traffic",
        "Urban traffic",
        "Urban traffic",
        "Urban Background",
        "Urban Background",
        "unknown unknown",
        "Urban Traffic",
    ],
    latitude=[51.52, 51.52, 51.52, 52.95, 52.95, 53.0, 55.86],
    longitude=[-0.15, -0.15, -0.15, -1.15, -1.15, -1.0, -4.26],
    parameter=["NO2", "NOXasNO2", "O3", "NO2", "BENZENE", "NO2", "NO2"],
    start_date=[
        "1997-01-01", "1997-01-01", "2010-01-01",
        "2000-01-01", "2000-01-01", "1990-01-01", "2000-01-01",
    ],
    end_date=[
        "ongoing", "ongoing", "ongoing",
        "ongoing", "2005-06-30", "2000-12-31", "ongoing",
    ],
)

FAKE_SAQN_META = _fake_raw_meta(
    code=["GLA4"],
    site=["Glasgow Kerbside"],
    location_type=["Urban Traffic"],
    latitude=[55.86],
    longitude=[-4.26],
    parameter=["NO2"],
    start_date=["2000-01-01"],
    end_date=["ongoing"],
)

FAKE_LOCAL_META = _fake_raw_meta(
    code=["EL3", "EL3"],
    site=["Elmbridge - Hampton Court Parade", "Elmbridge Hampton Court Parade"],
    location_type=["unknown unknown", "Urban traffic"],
    latitude=[51.401, 51.402],
    longitude=[-0.343, -0.344],
    parameter=["NO2", "NO2"],
    start_date=["2009-01-01", "2009-01-01"],
    end_date=["ongoing", "ongoing"],
    provider=["Londonair", "AQDM"],
    pcode=["london", "aqdm"],
).drop(columns=["ratified_to"])


def _fake_site_file(code: str, year: int = 2020, site: str | None = None) -> dict[str, pd.DataFrame]:
    site_name = site or f"Site {code}"
    stem = f"{code}_{year}"
    hours = pd.date_range("2020-01-01", periods=48, freq="1h", tz="GMT")
    days = pd.date_range("2020-01-01", periods=2, freq="1D", tz="GMT")
    return {
        stem: pd.DataFrame({
            "date": hours,
            "NO": 1.0,
            "NO2": 2.0,
            "NOXasNO2": 3.0,
            "O3": 4.0,
            "PM10": 5.0,
            "ETHANE": 6.0,
            "wd": 180.0,
            "ws": 2.0,
            "temp": 10.0,
            "site": site_name,
            "code": pd.Categorical([code] * 48),
        }),
        f"{stem}_daily_mean": pd.DataFrame({
            "date": days,
            "NO2": 2.0,
            "PM10": 5.0,
            "site": site_name,
            "code": pd.Categorical([code] * 2),
        }),
        f"{stem}_daily": pd.DataFrame({
            "date": days,
            "GR10": 15.0,
            "site": site_name,
            "code": pd.Categorical([code] * 2),
        }),
    }


FAKE_ANNUAL = pd.DataFrame({
    "Year": [2020, 2020],
    "code": pd.Categorical(["MY1", "NOTT"]),
    "site": pd.Categorical(["Site MY1", "Site NOTT"]),
    "NO.mean": [1.0, 1.0],
    "NO.capture": [90.0, 90.0],
    "NO2.mean": [2.0, 2.0],
    "NO2.capture": [91.0, 91.0],
    "NOXasNO2.mean": [3.0, 3.0],
    "NOXasNO2.capture": [92.0, 92.0],
    "O3.mean": [4.0, 4.0],
    "O3.capture": [93.0, 93.0],
    "O3.summer.capture": [94.0, 94.0],
    "O3.mean.daily.max.8hour": [5.0, 5.0],
    "PM10.mean": [6.0, 6.0],
    "PM10.capture": [95.0, 95.0],
    "GR10.mean": [7.0, 7.0],
    "GR10.capture": [96.0, 96.0],
    "ETHANE.mean": [8.0, 8.0],
    "ETHANE.capture": [97.0, 97.0],
})

FAKE_MONTHLY = pd.DataFrame({
    "Date": pd.Categorical(["2020-01-01", "2020-02-01"]),
    "code": pd.Categorical(["MY1", "MY1"]),
    "site": pd.Categorical(["Site MY1", "Site MY1"]),
    "NO2.mean": [2.0, 2.0],
    "NO2.capture": [91.0, 91.0],
})

FAKE_DAQI = pd.DataFrame({
    "Date": pd.Categorical(["2020-01-01"] * 4),
    "code": pd.Categorical(["MY1"] * 4),
    "site": pd.Categorical(["Site MY1"] * 4),
    "pollutant": pd.Categorical(["no2", "o3", "pm10", "pm2.5"]),
    "concentration": [10.0] * 4,
    "poll_index": [1, 4, 7, 10],
    "measurement_period": pd.Categorical(["Daily mean"] * 4),
})

FAKE_UKA_META = pd.DataFrame({
    "source": ["aurn", "aurn", "aurn", "aurn", "aurn", "saqn", "local", "local"],
    "code": ["MY1", "MY1", "MY1", "MY1", "NOTT", "GLA4", "EL3", "EL3"],
    "site": [
        "Site MY1", "Site MY1", "Site MY1", "Site MY1",
        "Site NOTT", "Site GLA4", "Site EL3", "Site EL3",
    ],
    "site_type": [
        "Urban Traffic", "Urban Traffic", "Urban Traffic", "Urban Traffic",
        "Urban Background", "Urban Traffic", "Urban Traffic", "Unknown",
    ],
    "latitude": [51.52, 51.52, 51.52, 51.52, 52.95, 55.86, 51.40, 51.41],
    "longitude": [-0.15, -0.15, -0.15, -0.15, -1.15, -4.26, -0.34, -0.35],
    "variable": ["NO2", "O3", "NOx", "PM10", "NO2", "NO2", "NO2", "NO2"],
    "ratified_to": pd.to_datetime(
        ["2020-01-01 12:00"] * 6 + [None, None], utc=True
    ).tz_convert("GMT"),
    "zone": ["Zone"] * 8,
    "agglomeration": ["Agglomeration"] * 8,
    "local_authority": ["Authority"] * 8,
    "provider": [None] * 6 + ["Londonair", "AQDM"],
    "pcode": [None] * 6 + ["london", "aqdm"],
})


# ---------------------------------------------------------------------------
# 1. RData / RDS / Parquet binary reader & network utility tests
# ---------------------------------------------------------------------------

def test_r_binary_readers_and_parquet_mocked_http():
    rds_raw = _r_save_bytes(
        "obj <- data.frame(a = 1:3, b = c('x', NA, 'z'), d = as.POSIXct('2020-01-01 00:00:00', tz='GMT'))",
        ext=".rds",
    )
    rdata_raw = _r_save_bytes(
        "MY1_2020 <- data.frame(x = c(1.5, NA_real_), f = factor(c('a', 'b'))); objs <- 'MY1_2020'",
        ext=".RData",
    )
    pq_buf = io.BytesIO()
    pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}).to_parquet(pq_buf, index=False)
    pq_raw = pq_buf.getvalue()

    df_rds = read_rds_bytes(rds_raw)
    assert list(df_rds.columns) == ["a", "b", "d"]
    assert df_rds["a"].tolist() == [1, 2, 3]
    assert pd.isna(df_rds["b"].iloc[1])
    assert str(df_rds["d"].dt.tz) == "GMT"

    env_rdata = read_rdata_bytes(rdata_raw)
    assert "MY1_2020" in env_rdata
    assert np.isnan(env_rdata["MY1_2020"]["x"].iloc[1])
    assert list(env_rdata["MY1_2020"]["f"]) == ["a", "b"]

    df_pq = parse_r_bytes(pq_raw, "https://example.com/test.parquet")
    assert df_pq.to_dict(orient="list") == {"x": [1, 2], "y": ["a", "b"]}


def test_network_helpers():
    assert normalise_source(["AURN", "saqd", "LMAM", "niaqn", "kcl", "waqn"]) == [
        "aurn", "saqn", "local", "ni", "imperial", "waqn"
    ]
    assert ukaq_network_info(["waqn", "local"], "abbr") == ["WAQ", "LMAM"]
    assert ukaq_network_info("aurn", "url") == "https://uk-air.defra.gov.uk/openair/R_data/"


# ---------------------------------------------------------------------------
# 2. importADMS tests (all 4 ADMS file formats + simplify_names_adms parity)
# ---------------------------------------------------------------------------

def test_adms_simplify_names_matches_r():
    sample_names = [
        "1/LMO", "PHI", "U", "T0C", "BL DEPTH", "CLOUD",
        "ALBEDO(D)", "Z0 (MET)", "Time(s)", "X(m)", "Conc|ug/m3|NOx|All sources|-| 1hr",
    ]
    py_res = simplify_names_adms(sample_names)
    r_quoted = ", ".join(f'"{s}"' for s in sample_names)
    r_out = run_r(f'cat(paste(importADMS(simplify.names, names = c({r_quoted})), collapse="\\n"))').splitlines()
    assert py_res == r_out

    table = importADMS("simplify.names")
    assert {"adms.input", "r.handling", "simplify.names"} <= set(table.columns)
    assert importADMS("simplify.names", names="PHI") == "WD"


def test_import_adms_bgd(tmp_path):
    bgd_file = tmp_path / "sample.bgd"
    bgd_file.write_text(
        "BACKGROUNDVERSION2\n"
        "3\n"
        "NOx\n"
        "NO2\n"
        "O3\n"
        "UNITS:\n"
        "ug/m3\n"
        "ug/m3\n"
        "ppb\n"
        "DATA:\n"
        "2020,1,0,10.0,5.0,-999\n"
        "2020,1,1,12.0,6.0,30.0\n"
        "2020,999,0,1.0,2.0,3.0\n"
    )
    with pytest.warns(UserWarning, match="Missing dates detected"):
        df = importADMS(bgd_file)

    assert list(df.columns) == ["date", "nox", "no2", "o3"]
    assert len(df) == 2
    assert str(df["date"].dt.tz) == "GMT"
    assert pd.isna(df["o3"].iloc[0])
    assert df["o3"].iloc[1] == 30.0
    assert df.attrs["comment"] == ["units: ug/m3, ug/m3, ppb"]

    df_keep = importADMS(bgd_file, drop_input_dates=False, drop_case=False, keep_units=False)
    assert "bgd.year" in df_keep.columns
    assert "NOx" in df_keep.columns
    assert "comment" not in df_keep.attrs


def test_import_adms_met(tmp_path):
    met_file = tmp_path / "sample.met"
    met_file.write_text(
        "VARIABLES:\n"
        "6\n"
        "YEAR\n"
        "TDAY\n"
        "THOUR\n"
        "U\n"
        "PHI\n"
        "T0C\n"
        "DATA:\n"
        "2020,15,12,4.5,270,8.2\n"
        "2020,15,13,-999,0,9.1\n"
    )
    df = importADMS(met_file)
    assert list(df.columns) == ["date", "ws", "wd", "temp"]
    assert len(df) == 2
    assert df["date"].iloc[0] == pd.Timestamp("2020-01-15 12:00:00", tz="GMT")
    assert pd.isna(df["ws"].iloc[1])
    assert df["wd"].iloc[0] == 270


def test_import_adms_mop(tmp_path):
    mop_file = tmp_path / "sample.mop"
    mop_file.write_text(
        "INPUT_DATA:,TYEAR,TDAY,THOUR,U,PHI,TEMP,RHU,CLOUD,PROCESSED_DATA:,H,1/LMO\n"
        "1,2020,1,0,3.5,0,10.0,80,4,2,500,0.01,\n"
        "1,2020,1,1,4.0,180,11.0,75,3,2,200,-0.01,\n"
    )
    df = importADMS(mop_file)
    assert list(df.columns) == [
        "date", "ws", "wd", "air_temp", "rhu", "cl", "H", "recip_lmo", "H_LMO", "stability"
    ]
    assert df["wd"].iloc[0] == 360.0
    assert df["H_LMO"].iloc[0] == pytest.approx(5.0)
    assert list(df["stability"]) == ["Stable", "Unstable"]

    df_all = importADMS(mop_file, all=True, add_prefixes=["in", "out"])
    assert "in.ws" in df_all.columns
    assert "out.h" in df_all.columns


def test_import_adms_pst(tmp_path):
    pst_file = tmp_path / "sample.pst"
    pst_file.write_text(
        "Hour,Day,Year,Time(s),Receptor name,X(m),Conc|ug/m3|NOx|All sources|-| 1hr\n"
        "0,1,2020,,R1,100,12.5\n"
        "1,1,2020,,R1,100,-999\n"
    )
    df = importADMS(pst_file)
    assert "time.s." not in df.columns
    assert list(df.columns) == ["date", "receptor.name", "x", "nox"]
    assert df["nox"].iloc[0] == 12.5
    assert pd.isna(df["nox"].iloc[1])
    assert "units:" in df.attrs["comment"][0]


def test_import_adms_validation(tmp_path):
    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("hello")
    with pytest.raises(ValueError, match="File extension not recognised"):
        importADMS(bad_ext)
    with pytest.raises(ValueError, match="not recognised as an ADMS .met"):
        importADMS(bad_ext, file_type="met")


# ---------------------------------------------------------------------------
# 3. importMeta tests (matching test-importMeta.R + mocked HTTP RData/CSV.gz)
# ---------------------------------------------------------------------------

def _patch_meta(files: dict[str, pd.DataFrame] | None = None):
    if files is None:
        files = {
            "AURN": FAKE_AURN_META,
            "SCOT": FAKE_SAQN_META,
            "LMAM": FAKE_LOCAL_META,
        }
    requested: list[str] = []

    def fake_read(url: str):
        requested.append(url)
        abbr = os.path.basename(url).replace("_metadata.RData", "")
        if abbr not in files:
            return None
        return {"meta": files[abbr]}

    return patch("pytopenair.importers._utils.read_remote_file", side_effect=fake_read), requested


def test_import_meta_argument_validation():
    patcher, _ = _patch_meta()
    with patcher:
        with pytest.raises(ValueError, match="aurn"):
            importMeta("aurm")
        with pytest.raises(ValueError, match="Both `lat` and `lng`"):
            importMeta(lat=51.5)
        with pytest.raises(ValueError, match="single number"):
            importMeta(lat=[51, 52], lng=[-1, -2])
        with pytest.raises(ValueError, match="single number"):
            importMeta(lat="51.5", lng=-0.1)  # type: ignore[arg-type]
        with pytest.warns(UserWarning, match="ignored unless"):
            importMeta(max_n=3)


def test_import_meta_aliases_and_ukaq():
    patcher, requested = _patch_meta()
    with patcher:
        out = importMeta("SAQD")
        assert out["source"].unique().tolist() == ["saqn"]
        assert requested == [
            "https://www.scottishairquality.scot/openair/R_data/SCOT_metadata.RData"
        ]

    all_files = {
        "AURN": FAKE_AURN_META,
        "AQE": FAKE_AURN_META,
        "SCOT": FAKE_SAQN_META,
        "WAQ": FAKE_SAQN_META,
        "NI": FAKE_SAQN_META,
        "LMAM": FAKE_LOCAL_META,
    }
    patcher2, requested2 = _patch_meta(all_files)
    with patcher2:
        importMeta("ukaq")
        assert [os.path.basename(u) for u in requested2] == [
            f"{abbr}_metadata.RData" for abbr in ("AURN", "AQE", "SCOT", "WAQ", "NI", "LMAM")
        ]


def test_import_meta_basic_and_all():
    patcher, _ = _patch_meta()
    with patcher:
        out = importMeta("aurn")
        assert list(out.columns) == ["source", "site", "code", "latitude", "longitude", "site_type"]
        assert out["code"].tolist() == ["MY1", "NOTT", "CLOS", "GLA4"]
        assert out["site_type"].tolist() == [
            "Urban Traffic", "Urban Background", "Unknown", "Urban Traffic"
        ]

        out_all = importMeta("aurn", all=True)
        assert len(out_all) == len(FAKE_AURN_META)
        assert {"variable", "start_date", "end_date", "ratified_to"} <= set(out_all.columns)
        assert "NOx" in out_all["variable"].tolist()
        assert "NOXasNO2" not in out_all["variable"].tolist()
        assert str(out_all["start_date"].dt.tz) == "GMT"
        assert (out_all["end_date"].isna()).tolist() == (FAKE_AURN_META["end_date"] == "ongoing").tolist()


def test_import_meta_filtering_and_spatial():
    patcher, _ = _patch_meta()
    with patcher:
        assert importMeta("aurn", year=1995)["code"].tolist() == ["CLOS"]
        assert importMeta("aurn", year=2003)["code"].tolist() == ["MY1", "NOTT", "GLA4"]
        assert importMeta("aurn", year=range(1999, 2004))["code"].tolist() == ["MY1"]

        out_2008 = importMeta("aurn", year=2008, all=True)
        assert "BENZENE" not in out_2008["variable"].tolist()
        assert "O3" not in out_2008["variable"].tolist()

        assert importMeta("aurn", pollutant="O3")["code"].tolist() == ["MY1"]
        assert importMeta("aurn", pollutant="nox")["code"].tolist() == ["MY1"]
        assert importMeta("aurn", pollutant="hc")["code"].tolist() == ["NOTT"]
        assert importMeta("aurn", pollutant=["o3", "benzene"])["code"].tolist() == ["MY1", "NOTT"]
        with pytest.warns(UserWarning, match="No metadata"):
            empty = importMeta("aurn", pollutant="no")
            assert len(empty) == 0

        assert importMeta("aurn", code=["my1", "NOTT"])["code"].tolist() == ["MY1", "NOTT"]
        assert importMeta("aurn", site="nottingham")["code"].tolist() == ["NOTT"]
        assert importMeta("aurn", site=["london", "glasgow"])["code"].tolist() == ["MY1", "GLA4"]
        assert importMeta("aurn", site_type="urban traffic")["code"].tolist() == ["MY1", "GLA4"]

        with pytest.warns(UserWarning, match="No metadata"):
            assert len(importMeta("aurn", code="zzz9")) == 0

        assert (importMeta(["aurn", "saqn"])["code"] == "GLA4").sum() == 1
        assert (importMeta(["aurn", "saqn"], duplicate=True)["code"] == "GLA4").sum() == 2

        loc = importMeta("local", all=True)
        assert loc["pcode"].tolist() == ["london", "aqdm"]
        assert "ratified_to" not in loc.columns

        nearest = importMeta("aurn", lat=51.5, lng=-0.14, max_n=2)
        near = importMeta("aurn", lat=51.5, lng=-0.14, max_dist=50)
        assert nearest["code"].tolist() == ["MY1", "NOTT"]
        assert nearest["distance_km"].is_monotonic_increasing
        assert near["code"].tolist() == ["MY1"]

        # CRS 27700 (Buckingham Palace ~ 529090, 179645)
        bng_near = importMeta("aurn", lat=179645, lng=529090, crs=27700, max_dist=50)
        assert bng_near["code"].tolist() == ["MY1"]

        prio = importMeta(["local", "saqn", "aurn"], duplicate=True)
        assert prio["source"].unique().tolist() == ["aurn", "saqn", "local"]
        assert importMeta(["saqn", "aurn"], code="gla4")["source"].tolist() == ["aurn"]


def test_import_meta_unavailable_and_http_rdata_mock():
    patcher, _ = _patch_meta({"AURN": FAKE_AURN_META})
    with patcher:
        with pytest.warns(UserWarning, match='Could not import metadata for `source` "saqn"'):
            out = importMeta(["aurn", "saqn"])
        assert out["source"].unique().tolist() == ["aurn"]

    patcher_empty, _ = _patch_meta({})
    with patcher_empty:
        with pytest.warns(UserWarning):
            with pytest.raises(RuntimeError, match="Could not import metadata for any"):
                importMeta(["aurn", "saqn"])

    # Mocked HTTP returning real RData bytes for AURN
    rdata_bytes = _r_save_bytes(
        """
        meta <- data.frame(
          site_id = 'MY1', site_name = 'London Marylebone Road',
          location_type = 'Urban traffic', latitude = 51.52, longitude = -0.15,
          parameter = 'NO2', start_date = '1997-01-01', end_date = 'ongoing',
          ratified_to = '2020-12-31', zone = 'Greater London',
          agglomeration = NA_character_, local_authority = 'Westminster'
        )
        objs <- 'meta'
        """,
        ext=".RData",
    )
    with patch("pytopenair.importers._utils.requests.get", return_value=_make_mock_response(rdata_bytes)):
        out_http = importMeta("aurn")
        assert out_http["code"].tolist() == ["MY1"]
        assert out_http["site_type"].tolist() == ["Urban Traffic"]


# ---------------------------------------------------------------------------
# 4. importUKAQ & wrapper tests (matching test-importUKAQ.R + HTTP RDS/RData)
# ---------------------------------------------------------------------------

def _patch_ukaq(files: dict[str, object] | None = None, meta_df: pd.DataFrame | None = None):
    files = files or {}
    meta_source = FAKE_UKA_META if meta_df is None else meta_df
    requested: list[str] = []

    def fake_read(url: str):
        requested.append(url)
        for key, val in files.items():
            if key in url:
                return val
        return None

    def fake_import_meta(source="aurn", **_kwargs):
        src_list = [source] if isinstance(source, str) else list(source)
        if "ukaq" in src_list:
            src_list = ["aurn", "aqe", "saqn", "waqn", "ni", "local"]
        return meta_source[meta_source["source"].isin(src_list)].copy()

    return (
        patch("pytopenair.importers._utils.read_remote_file", side_effect=fake_read),
        patch("pytopenair.importers.ukaq.importMeta", side_effect=fake_import_meta),
        requested,
    )


def test_import_ukaq_validation():
    p_read, p_meta, _ = _patch_ukaq()
    with p_read, p_meta:
        with pytest.raises(ValueError, match="annual"):
            importUKAQ("my1", 2020, source="aurn", data_type="anual")
        with pytest.raises(ValueError, match="year"):
            importUKAQ("my1")
        with pytest.raises(ValueError, match="site.*must be supplied"):
            importUKAQ(year=2020)
        with pytest.raises(ValueError, match="source"):
            importUKAQ(year=2020, data_type="annual")
        with pytest.raises(ValueError, match="aurn"):
            importUKAQ("my1", 2020, source="aurm")
        with pytest.raises(ValueError, match="Length of"):
            importUKAQ(["my1", "nott", "gla4"], 2020, source=["aurn", "saqn"])
        with pytest.raises(ValueError, match="not available for locally managed"):
            with pytest.warns(UserWarning):
                importUKAQ(site="el3", year=2020, source="local", data_type="daqi")
        with pytest.raises(ValueError, match="meta_columns"):
            importUKAQ("my1", 2020, source="aurn", meta=True, meta_columns="provider")


def test_import_ukaq_site_data_and_options():
    p_read, p_meta, requested = _patch_ukaq({"GLA4_2020": _fake_site_file("GLA4")})
    with p_read, p_meta:
        out = importUKAQ("GLA4", 2020, source="SAQD", data_type="Hourly")
        assert out["source"].unique().tolist() == ["saqn"]
        assert requested == [
            "https://www.scottishairquality.scot/openair/R_data/GLA4_2020.RData"
        ]

    p_read, p_meta, _ = _patch_ukaq({"MY1_2020": _fake_site_file("MY1")})
    with p_read, p_meta:
        out = importUKAQ("my1", 2020, source="aurn")
        assert list(out.columns[:4]) == ["source", "site", "code", "date"]
        assert len(out) == 48
        assert str(out["date"].dt.tz) == "GMT"
        assert {"nox", "air_temp", "ws", "wd"} <= set(out.columns)
        assert not ({"noxasno2", "temp", "ethane"} & set(out.columns))

        out_hc = importUKAQ("my1", 2020, source="aurn", hc=True)
        assert "ethane" in out_hc.columns

        out_poll = importUKAQ("my1", 2020, source="aurn", pollutant=["NO2", "o3"])
        assert set(out_poll.columns) == {"source", "site", "code", "date", "no2", "o3", "ws", "wd", "air_temp"}

        out_nomet = importUKAQ("my1", 2020, source="aurn", meteo=False)
        assert not ({"ws", "wd", "air_temp"} & set(out_nomet.columns))

        out_daily = importUKAQ("my1", 2020, source="aurn", data_type="daily")
        out_daily_pm10 = importUKAQ("my1", 2020, source="aurn", data_type="daily", pollutant="pm10")
        assert len(out_daily) == 2
        assert {"no2", "pm10", "gr_pm10"} <= set(out_daily.columns)
        assert list(out_daily_pm10.columns) == ["source", "site", "code", "date", "pm10", "gr_pm10"]

        with pytest.warns(UserWarning, match="only available for hourly"):
            importUKAQ("my1", 2020, source="aurn", data_type="daily", ratified=True)

        out_narrow = importUKAQ("my1", 2020, source="aurn", pollutant=["no2", "o3"], to_narrow=True)
        assert {"pollutant", "value"} <= set(out_narrow.columns)
        assert set(out_narrow["pollutant"]) == {"no2", "o3"}
        assert len(out_narrow) == 96

        wide_qc = importUKAQ(
            "my1", 2020, source="aurn", pollutant=["no2", "o3"],
            ratified=True, meta=True, meta_columns="site_type",
        )
        assert list(wide_qc.columns) == [
            "source", "site", "code", "date", "no2", "o3",
            "no2_qc", "o3_qc", "ws", "wd", "air_temp", "site_type",
        ]
        assert wide_qc["no2_qc"].tolist() == [True] * 24 + [False] * 24
        assert wide_qc["o3_qc"].tolist() == [True] * 24 + [False] * 24

        narrow_qc = importUKAQ(
            "my1", 2020, source="aurn", pollutant=["no2", "o3"], ratified=True, to_narrow=True
        )
        assert narrow_qc["qc"].sum() == 48

        with pytest.raises(ValueError, match="No data returned"):
            importUKAQ("my1", 2020, source="aurn", data_type="15min")
        with pytest.raises(ValueError, match="No data returned"):
            importUKAQ("my1", 2019, source="aurn")


def test_import_ukaq_sorting_verbose_local_and_guessing():
    p_read, p_meta, _ = _patch_ukaq({
        "MY1_2020": _fake_site_file("MY1", site="B site"),
        "NOTT_2020": _fake_site_file("NOTT", site="A site"),
        "GLA4_2020": _fake_site_file("GLA4", site="C site"),
    })
    with p_read, p_meta:
        out = importUKAQ(["gla4", "my1", "nott"], 2020, source=["saqn", "aurn", "aurn"], pollutant="no2")
        pairs = list(dict.fromkeys(zip(out["source"], out["code"])))
        assert pairs == [("aurn", "NOTT"), ("aurn", "MY1"), ("saqn", "GLA4")]

    p_read2, p_meta2, _ = _patch_ukaq({"MY1_2020": _fake_site_file("MY1")})
    with p_read2, p_meta2:
        with warnings.catch_warnings(record=True) as w_silent:
            warnings.simplefilter("always")
            importUKAQ(["my1", "nott"], [2019, 2020], source="aurn", pollutant="no2")
            assert len(w_silent) == 0

        with pytest.warns(UserWarning) as rec:
            out_v = importUKAQ(["my1", "nott"], [2019, 2020], source="aurn", pollutant="no2", verbose=True)
        msg = str(rec[0].message)
        assert "3 site-year combinations" in msg
        assert "MY1 (aurn): 2019" in msg
        assert "NOTT (aurn): 2019, 2020" in msg
        assert out_v["code"].unique().tolist() == ["MY1"]

    # Local provider subfolder search + NA qc flags
    p_read3, p_meta3, req3 = _patch_ukaq({"aqdm/EL3_2020": _fake_site_file("EL3")})
    with p_read3, p_meta3:
        with pytest.warns(UserWarning, match="locally managed"):
            out_loc = importUKAQ("el3", 2020, source="local", pollutant="no2", verbose=True)
        assert len(out_loc) == 48
        assert set(req3) == {
            "https://uk-air.defra.gov.uk/openair/LMAM/R_data/london/EL3_2020.RData",
            "https://uk-air.defra.gov.uk/openair/LMAM/R_data/aqdm/EL3_2020.RData",
        }
        with pytest.warns(UserWarning, match="Ratification information is not available"):
            out_loc_qc = importUKAQ("el3", 2020, source="local", pollutant="no2", ratified=True)
        assert out_loc_qc["no2_qc"].isna().all()

    # Guessing source + unknown code error
    p_read4, p_meta4, _ = _patch_ukaq({
        "MY1_2020": _fake_site_file("MY1"),
        "GLA4_2020": _fake_site_file("GLA4"),
    })
    with p_read4, p_meta4:
        guessed = importUKAQ(["my1", "gla4"], 2020, pollutant="no2")
        assert list(dict.fromkeys(zip(guessed["source"], guessed["code"]))) == [
            ("aurn", "MY1"), ("saqn", "GLA4")
        ]
        with pytest.raises(ValueError, match="Unknown site codes"):
            importUKAQ("zzz9", 2020)

    p_read5, p_meta5, _ = _patch_ukaq({}, meta_df=FAKE_UKA_META[FAKE_UKA_META["source"] != "saqn"])
    with p_read5, p_meta5:
        with pytest.raises(ValueError, match='Metadata could not be imported for "aqe", "saqn"'):
            importUKAQ("gla4", 2020)


def test_import_ukaq_network_stats_and_wrappers():
    p_read, p_meta, req = _patch_ukaq({
        "summary_annual_AURN_2020": FAKE_ANNUAL,
        "summary_monthly_AURN_2020": FAKE_MONTHLY,
        "annual_DAQI_AURN_2020": FAKE_DAQI,
        "BEL0_2020": _fake_site_file("BEL0"),
        "MY1_2020": _fake_site_file("MY1"),
        "BN1_2020": _fake_site_file("BN1"),
        "GLA4_2020": _fake_site_file("GLA4"),
        "CARD_2020": _fake_site_file("CARD"),
        "aqdm/EL3_2020": _fake_site_file("EL3"),
    })
    with p_read, p_meta:
        ann = importUKAQ(year=2020, source="aurn", data_type="annual")
        assert req[0] == "https://uk-air.defra.gov.uk/openair/R_data/summary_annual_AURN_2020.rds"
        assert ann["code"].tolist() == ["MY1", "NOTT"]
        assert {"nox", "nox_capture", "o3.daily.max.8hour"} <= set(ann.columns)
        assert "ethane" not in ann.columns

        no = importUKAQ("my1", 2020, source="aurn", data_type="annual", pollutant="NO")
        o3 = importUKAQ(year=2020, source="aurn", data_type="annual", pollutant="o3")
        pm10 = importUKAQ(year=2020, source="aurn", data_type="annual", pollutant="pm10")
        assert no["code"].tolist() == ["MY1"]
        assert set(no.columns) == {"source", "code", "site", "date", "no", "no_capture"}
        assert set(o3.columns) == {
            "source", "code", "site", "date", "o3", "o3_capture", "o3.summer_capture", "o3.daily.max.8hour"
        }
        assert set(pm10.columns) == {
            "source", "code", "site", "date", "pm10", "pm10_capture", "gr10", "gr10_capture"
        }

        ann_narrow = importUKAQ(
            year=2020, source="aurn", data_type="annual", pollutant=["no2", "o3"], to_narrow=True
        )
        assert {"species", "value", "data_capture"} <= set(ann_narrow.columns)
        assert set(ann_narrow["species"]) == {"no2", "o3", "o3.summer", "o3.daily.max.8hour"}
        assert ann_narrow.loc[
            (ann_narrow["code"] == "MY1") & (ann_narrow["species"] == "no2"), "data_capture"
        ].iloc[0] == 91.0

        mon = importUKAQ(year=2020, source="aurn", data_type="monthly")
        assert mon["date"].dt.strftime("%Y-%m-%d").tolist() == ["2020-01-01", "2020-02-01"]

        daqi = importUKAQ(year=2020, source="aurn", data_type="daqi")
        assert daqi["band"].cat.categories.tolist() == ["Low", "Moderate", "High", "Very High"]
        assert daqi["band"].astype(str).tolist() == ["Low", "Moderate", "High", "Very High"]
        pm_daqi = importUKAQ("my1", 2020, source="aurn", data_type="daqi", pollutant="PM2.5")
        assert pm_daqi["pollutant"].tolist() == ["pm2.5"]

        # Wrapper checks
        assert importAURN("my1", 2020)["source"].unique().tolist() == ["aurn"]
        assert importAQE("bn1", 2020)["source"].unique().tolist() == ["aqe"]
        assert importSAQN("gla4", 2020)["source"].unique().tolist() == ["saqn"]
        assert importWAQN("card", 2020)["source"].unique().tolist() == ["waqn"]
        assert importNI("bel0", 2020)["source"].unique().tolist() == ["ni"]
        with pytest.warns(UserWarning, match="locally managed"):
            assert importLocal("el3", 2020)["source"].unique().tolist() == ["local"]


def test_import_ukaq_mocked_http_rds():
    rds_bytes = _r_save_bytes(
        """
        obj <- data.frame(
          Year = 2020L,
          code = factor('MY1'),
          site = factor('Site MY1'),
          NO2.mean = 25.4,
          NO2.capture = 98.0
        )
        """,
        ext=".rds",
    )
    with patch("pytopenair.importers._utils.requests.get", return_value=_make_mock_response(rds_bytes)):
        out = importAURN(year=2020, data_type="annual")
        assert out["code"].tolist() == ["MY1"]
        assert out["no2"].iloc[0] == pytest.approx(25.4)
        assert out["no2_capture"].iloc[0] == pytest.approx(98.0)


# ---------------------------------------------------------------------------
# 5. importImperial & importKCL tests
# ---------------------------------------------------------------------------

def test_import_imperial_and_kcl():
    sites_df = pd.DataFrame({
        "SiteCode": ["MY1"],
        "SiteName": ["Marylebone Road"],
        "Classification": ["Kerbside"],
        "Latitude": [51.5225],
        "Longitude": [-0.1546],
        "OpeningDate": ["1997-01-01"],
        "ClosingDate": [None],
    })
    site_rdata = _r_save_bytes(
        """
        x <- data.frame(
          date = as.POSIXct(c('2010-01-01 00:00:00', '2010-01-01 02:00:00'), tz = 'GMT'),
          site = c('MY1', 'MY1'),
          NOX = c(10, 20),
          NO2 = c(5, 10),
          O3 = c(15, 20),
          SO2 = c(2, 4),
          CO = c(1, 2),
          PM10_raw = c(10, 10),
          pmfr = c(-2, -3),
          pmfb = c(8, 7),
          extra_col = c(99, 100)
        )
        objs <- 'x'
        """,
        ext=".RData",
    )
    sites_rdata = _r_save_bytes(
        """
        sites <- data.frame(
          SiteCode = 'MY1', SiteName = 'Marylebone Road',
          Classification = 'Kerbside', Latitude = 51.5225, Longitude = -0.1546,
          OpeningDate = '1997-01-01', ClosingDate = NA_character_
        )
        objs <- 'sites'
        """,
        ext=".RData",
    )
    met_rdata = _r_save_bytes(
        """
        met <- data.frame(
          date = as.POSIXct(c('2010-01-01 00:00:00', '2010-01-01 01:00:00', '2010-01-01 02:00:00'), tz = 'GMT'),
          ws = c(2.0, 2.5, 3.0),
          wd = c(180, 190, 200)
        )
        objs <- 'met'
        """,
        ext=".RData",
    )

    def fake_get(url: str, timeout: float = 30.0):
        if "sites.RData" in url:
            return _make_mock_response(sites_rdata)
        if "MY1_2010.RData" in url:
            return _make_mock_response(site_rdata)
        if "metData.RData" in url:
            return _make_mock_response(met_rdata)
        return _make_mock_response(b"", status_code=404)

    with patch("pytopenair.importers._utils.requests.get", side_effect=fake_get):
        df = importImperial("my1", 2010, meteo=True, meta=True)
        # Padded missing 01:00 hour => 3 rows
        assert len(df) == 3
        assert df["site"].unique().tolist() == ["Marylebone Road"]
        assert df["nox"].iloc[0] == pytest.approx(10 * 1.91)
        assert df["no2"].iloc[0] == pytest.approx(5 * 1.91)
        assert df["o3"].iloc[0] == pytest.approx(15 * 2.00)
        assert df["so2"].iloc[0] == pytest.approx(2 * 2.66)
        assert df["co"].iloc[0] == pytest.approx(1 * 1.16)
        assert df["pm10_raw"].iloc[0] == pytest.approx(10 * 1.30)
        assert df["v10"].iloc[0] == pytest.approx(2.0)
        assert df["nv10"].iloc[0] == pytest.approx(8.0)
        assert "extra_col" not in df.columns
        assert {"ws", "wd", "latitude", "longitude", "site_type"} <= set(df.columns)

        df_vol = importImperial("my1", 2010, units="volume", extra=True, to_narrow=True)
        assert {"pollutant", "value"} <= set(df_vol.columns)
        assert "extra_col" in df_vol["pollutant"].tolist()

        with pytest.warns(DeprecationWarning, match="superseded"):
            df_kcl = importKCL("my1", 2010, met=True)
        assert {"ws", "wd"} <= set(df_kcl.columns)
        assert len(sites_df) == 1


# ---------------------------------------------------------------------------
# 6. importEurope tests (mocked HTTP gzipped CSV responses)
# ---------------------------------------------------------------------------

def test_import_europe():
    with pytest.raises(ValueError, match="discontinued"):
        importEurope("debw118", 2025)

    obs_csv = (
        "date,date_end,site,variable,process,summary,validity,unit,value\n"
        "2020-01-01 00:00:00,2020-01-01 01:00:00,debw118,no2,1,1,1,ug/m3,40.0\n"
        "2020-01-01 00:00:00,2020-01-01 01:00:00,debw118,no2,1,1,1,ug/m3,99.0\n"
        "2020-01-01 00:00:00,2020-01-01 01:00:00,debw118,o3,1,1,2,ug/m3,30.0\n"
        "2020-01-01 01:00:00,2020-01-01 02:00:00,debw118,no2,1,1,-1,ug/m3,999.0\n"
        "2020-01-01 02:00:00,2020-01-01 03:00:00,debw118,no2,1,2,1,ug/m3,50.0\n"
    ).encode("utf-8")
    obs_gz = gzip.compress(obs_csv)

    sites_csv = (
        "site,site_name,latitude,longitude,elevation,country,country_iso_code,"
        "site_type,site_area,date_start,date_end,network,eu_code,eoi_code,data_source\n"
        "debw118,Stuttgart,48.78,9.20,250,Germany,DE,traffic,urban,2000-01-01 00:00:00,2023-12-31 00:00:00,DE,EU1,EOI1,EEA\n"
    ).encode("utf-8")
    sites_gz = gzip.compress(sites_csv)

    def fake_get(url: str, timeout: float = 30.0):
        if "sites.gz" in url:
            return _make_mock_response(sites_gz)
        if "debw118_2020.csv.gz" in url:
            return _make_mock_response(obs_gz)
        return _make_mock_response(b"", status_code=404)

    with patch("pytopenair.importers._utils.requests.get", side_effect=fake_get):
        with pytest.warns(UserWarning, match="Duplicated date-site-variable"):
            df = importEurope("DEBW118", 2020, meta=True)
        assert len(df) == 1
        assert df["code"].tolist() == ["debw118"]
        assert df["no2"].iloc[0] == 40.0
        assert df["o3"].iloc[0] == 30.0
        assert df["site"].iloc[0] == "Stuttgart"

        with pytest.warns(DeprecationWarning, match="discontinued"):
            narrow = importEurope("debw118", 2020, to_narrow=True)
        assert {"variable", "value"} <= set(narrow.columns)
        assert len(narrow) == 3  # invalid (-1) and summary != 1 filtered out


# ---------------------------------------------------------------------------
# 7. importTraj tests (mocked HTTP .RData and local .RData file)
# ---------------------------------------------------------------------------

def test_import_traj(tmp_path):
    with pytest.raises(ValueError, match="Only one site"):
        importTraj(site=["london", "paris"], year=2009)

    traj_rdata = _r_save_bytes(
        """
        traj <- data.frame(
          date = as.POSIXct(c('2009-01-01 00:00:00', '2009-01-01 00:00:00'), tz = 'GMT'),
          receptor = c(1L, 1L),
          year = c(2009L, 2009L),
          month = c(1L, 1L),
          day = c(1L, 1L),
          hour = c(0L, 0L),
          hour.inc = c(0L, -1L),
          lat = c(51.5, 51.4),
          lon = c(-0.1, -0.2),
          height = c(10.0, 25.0),
          pressure = c(1013.0, 1010.0),
          EXTRA = c(1, 2)
        )
        objs <- 'traj'
        """,
        ext=".RData",
    )

    def fake_get(url: str, timeout: float = 30.0):
        if "london2009.RData" in url:
            return _make_mock_response(traj_rdata)
        return _make_mock_response(b"", status_code=404)

    with patch("pytopenair.importers._utils.requests.get", side_effect=fake_get):
        with pytest.warns(UserWarning, match="london2010 does not exist"):
            df = importTraj(site="London", year=[2009, 2010])
        assert len(df) == 2
        assert "extra" in df.columns
        assert {"date", "lat", "lon", "hour.inc"} <= set(df.columns)

    # Local trajectory .RData file
    local_file = tmp_path / "london2009.RData"
    local_file.write_bytes(traj_rdata)
    df_local = importTraj(site="london", year=2009, local=tmp_path)
    assert len(df_local) == 2
    assert df_local["lat"].tolist() == [51.5, 51.4]
