"""Import air quality data from European database until February 2024."""

from __future__ import annotations

import os
from typing import Sequence
import warnings

import pandas as pd

from pytopenair.importers import _utils
from pytopenair.importers._utils import as_list
from pytopenair.importers.meta import importMeta

_REMOTE_PATH = "http://aq-data.ricardo-aea.com/R_data/saqgetr/observations"


def _read_saq_observations(file_url: str, tz: str) -> pd.DataFrame:
    df = _utils.read_remote_file(file_url)
    if df is None or len(df) == 0:
        warnings.warn(f"{os.path.basename(file_url)} is missing.", UserWarning, stacklevel=3)
        return pd.DataFrame()
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_convert(tz)
    df["date_end"] = pd.to_datetime(df["date_end"], errors="coerce", utc=True).dt.tz_convert(tz)
    return df


def _get_saq_observations_worker(file_url: str, tz: str) -> pd.DataFrame:
    df = _read_saq_observations(file_url, tz)
    if len(df) == 0:
        return df
    return df[df["validity"].isin([1, 2, 3]) | df["validity"].isna()].copy()


def _make_saq_observations_wider(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["date", "date_end", "site", "variable", "value"]].copy()
    dupes = df.duplicated(subset=["date", "site", "variable"], keep="first")
    if dupes.any():
        warnings.warn(
            "Duplicated date-site-variable combinations detected, observations have been removed...",
            UserWarning,
            stacklevel=3,
        )
        df = df.loc[~dupes].copy()

    df = df.sort_values(["date", "date_end", "site"], kind="mergesort")
    wide = df.pivot(index=["date", "date_end", "site"], columns="variable", values="value")
    wide = wide.reindex(sorted(wide.columns), axis=1).reset_index()
    wide.columns.name = None
    return wide


def importEurope(
    site: str | Sequence[str],
    year: int | Sequence[int],
    tz: str = "UTC",
    meta: bool = False,
    to_narrow: bool = False,
    progress: bool = True,
) -> pd.DataFrame | None:
    """Import hourly European air quality data (retired after February 2024)."""
    if site is None:
        raise ValueError("`site` must be provided.")
    if year is None:
        raise ValueError("`year` must be provided.")

    sites = sorted({str(s).lower() for s in as_list(site)})
    years = sorted({int(y) for y in as_list(year)})
    if not sites or not years:
        raise ValueError("`site` and `year` must not be empty.")

    msg = (
        "`importEurope` has been discontinued and cannot import data after February 2024. "
        "Consider using the EEA Air Quality Download Service instead."
    )
    if any(y > 2024 for y in years):
        raise ValueError(msg)
    warnings.warn(msg, DeprecationWarning, stacklevel=2)

    file_remotes = [
        f"{_REMOTE_PATH}/{y}/air_quality_data_site_{s}_{y}.csv.gz"
        for s in sites
        for y in years
    ]

    parts = [_get_saq_observations_worker(url, tz=tz) for url in file_remotes]
    non_empty = [p for p in parts if len(p) > 0]
    if not non_empty:
        warnings.warn("No data available.", UserWarning, stacklevel=2)
        return None

    df = pd.concat(non_empty, ignore_index=True)
    df = df[df["summary"] == 1].copy()

    if not to_narrow:
        df = _make_saq_observations_wider(df)
    else:
        df = df.drop(columns=[c for c in ("summary", "process", "validity") if c in df.columns])

    df = df.drop(columns=["date_end"]).rename(columns={"site": "code"})

    if meta:
        meta_df = importMeta("europe")
        df = df.merge(meta_df, on="code", how="left")

    df = df.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    return df
