"""Import monitoring site metadata for UK and European air quality networks."""

from __future__ import annotations

import re
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd

from pytopenair.importers import _utils
from pytopenair.importers._utils import (
    UKAQ_SOURCES,
    arg_match,
    as_list,
    bng_to_wgs84,
    haversine_km,
    normalise_source,
    ukaq_network_info,
)

_ALL_SOURCES: tuple[str, ...] = (*UKAQ_SOURCES, "imperial", "europe")

_HYDROCARBONS: tuple[str, ...] = (
    "123TMB", "124TMB", "135TMB", "13BDIENE", "1BUTENE", "1PENTEN",
    "2MEPENT", "3MEPENT", "ACETALDEHYDE", "ACETONE", "BENZENE",
    "c2BUTENE", "c2PENTEN", "CYCLOPENTANE", "ETHANE", "ETHANOL",
    "ETHBENZ", "ETHENE", "ETHYNE", "iBUTANE", "iBUTENE", "iOCTANE",
    "iPENTANE", "ISOPRENE", "MEPENT", "mpXYLENE", "mXYLENE",
    "nBUTANE", "nHEPTANE", "nHEXANE", "nNONANE", "nOCTANE",
    "nPENTANE", "oXYLENE", "PROPANE", "PROPENE", "pXYLENE",
    "t2BUTENE", "t2PENTEN", "TOLUENE",
)


def _read_object(url: str) -> Any:
    env = _utils.read_remote_file(url)
    if env is None:
        raise RuntimeError(f"Could not read {url!r}.")
    if isinstance(env, dict):
        if not env:
            raise RuntimeError(f"Empty RData archive at {url!r}.")
        return next(iter(env.values()))
    return env


def _warn_empty_meta() -> None:
    warnings.warn(
        "No metadata has been returned. Check the `year`, `code`, `site`, "
        "`pollutant` and/or `max_dist` arguments.",
        UserWarning,
        stacklevel=3,
    )


def _is_single_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.number)) and not isinstance(x, bool) and not np.isnan(x)


def importMeta(
    source: str | Sequence[str] = "aurn",
    year: int | Sequence[int] | None = None,
    pollutant: str | Sequence[str] | None = None,
    code: str | Sequence[str] | None = None,
    site: str | Sequence[str] | None = None,
    site_type: str | Sequence[str] | None = None,
    lat: float | None = None,
    lng: float | None = None,
    crs: int | str = 4326,
    max_dist: float | None = None,
    max_n: int | None = None,
    all: bool = False,
    duplicate: bool = False,
) -> pd.DataFrame:
    """Import site metadata for UK and European air quality monitoring networks."""
    sources = normalise_source(source)
    if "ukaq" in sources:
        sources = list(UKAQ_SOURCES)
    if "all" in sources:
        sources = list(_ALL_SOURCES)

    sources = arg_match(sources, _ALL_SOURCES, arg_name="source")
    # Fixed priority order: AURN, devolved networks, local, imperial, europe
    sources = [s for s in _ALL_SOURCES if s in sources]

    if (lat is None) != (lng is None):
        raise ValueError("Both `lat` and `lng` must be provided to filter sites by distance.")

    if lat is not None:
        if not _is_single_number(lat) or not _is_single_number(lng):
            raise ValueError("`lat` and `lng` must each be a single number.")
    elif max_dist is not None or max_n is not None:
        warnings.warn(
            "`max_dist` and `max_n` are ignored unless `lat` and `lng` are provided.",
            UserWarning,
            stacklevel=2,
        )

    years = [int(y) for y in as_list(year)] if year is not None else None
    pollutants = [str(p) for p in as_list(pollutant)] if pollutant is not None else None

    def _get_meta(src: str) -> pd.DataFrame:
        if src == "imperial":
            df = _read_imperial_meta(
                "https://londonair.org.uk/r_data/sites.RData",
                all=all,
                years=years,
            )
        elif src == "europe":
            df = _read_saqgetr_meta(
                "http://aq-data.ricardo-aea.com/R_data/saqgetr/helper_tables/sites.gz",
                years=years,
            )
        else:
            url = f"{ukaq_network_info(src, 'url')}{ukaq_network_info(src, 'abbr')}_metadata.RData"
            df = _read_wsp_meta(url, all=all, years=years, pollutants=pollutants)
        df = df.copy()
        df.insert(0, "source", src)
        return df

    meta_parts: list[pd.DataFrame] = []
    for src in sources:
        try:
            meta_parts.append(_get_meta(src))
        except Exception as exc:
            warnings.warn(
                f'Could not import metadata for `source` "{src}"; it has been skipped. ({exc})',
                UserWarning,
                stacklevel=2,
            )

    if not meta_parts:
        raise RuntimeError(
            "Could not import metadata for any `source`. Check your internet connection or try again later."
        )

    meta = pd.concat(meta_parts, ignore_index=True)

    if len(meta) == 0:
        _warn_empty_meta()
        return meta

    if code is not None and "code" in meta.columns:
        code_set = {str(c).lower() for c in as_list(code)}
        meta = meta[meta["code"].astype(str).str.lower().isin(code_set)].copy()
        if len(meta) == 0:
            _warn_empty_meta()
            return meta

    if site is not None and "site" in meta.columns:
        pattern = "|".join(re.escape(str(s)) if False else str(s) for s in as_list(site))
        meta = meta[meta["site"].astype(str).str.contains(pattern, case=False, na=False, regex=True)].copy()
        if len(meta) == 0:
            _warn_empty_meta()
            return meta

    if site_type is not None and "site_type" in meta.columns:
        st_set = {str(s).lower() for s in as_list(site_type)}
        meta = meta[meta["site_type"].astype(str).str.lower().isin(st_set)].copy()
        if len(meta) == 0:
            _warn_empty_meta()
            return meta

    if not all:
        cols = ["source", "site", "code", "latitude", "longitude", "site_type"]
        meta = meta[[c for c in cols if c in meta.columns]].copy()

    if not duplicate:
        subset = (
            ["code", "latitude", "longitude", "variable"]
            if (all and "variable" in meta.columns)
            else ["code", "latitude", "longitude"]
        )
        meta = meta.drop_duplicates(subset=subset, keep="first").copy()

    if lat is not None and lng is not None:
        target_lat, target_lng = float(lat), float(lng)
        if crs != 4326 and str(crs).upper() not in ("4326", "EPSG:4326"):
            if str(crs) in ("27700", "EPSG:27700"):
                target_lat, target_lng = bng_to_wgs84(target_lng, target_lat)
            else:
                try:
                    import pyproj  # type: ignore[import-not-found]

                    tr = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
                    target_lng, target_lat = tr.transform(target_lng, target_lat)
                except ImportError as exc:
                    raise ImportError("`pyproj` is required for CRS other than 4326 or 27700.") from exc

        n_before = len(meta)
        meta = meta.dropna(subset=["latitude", "longitude"]).copy()
        if len(meta) != n_before:
            warnings.warn(
                f"Dropping {n_before - len(meta)} station(s) with missing latitude & longitude.",
                UserWarning,
                stacklevel=2,
            )

        meta["distance_km"] = haversine_km(
            meta["latitude"].to_numpy(),
            meta["longitude"].to_numpy(),
            target_lat,
            target_lng,
        )
        meta = meta.sort_values("distance_km", kind="mergesort").reset_index(drop=True)

        if max_dist is not None:
            meta = meta[meta["distance_km"] <= float(max_dist)].copy()
            if len(meta) == 0:
                _warn_empty_meta()
                return meta

        if max_n is not None:
            site_dists = meta[["source", "code", "distance_km"]].drop_duplicates()
            nsmallest = site_dists.nsmallest(int(max_n), "distance_km", keep="all")
            keys = set(zip(nsmallest["source"], nsmallest["code"]))
            mask = [k in keys for k in zip(meta["source"], meta["code"])]
            meta = meta.loc[mask].copy()

    return meta.reset_index(drop=True)


def _read_wsp_meta(
    url: str,
    all: bool,
    years: list[int] | None,
    pollutants: list[str] | None,
) -> pd.DataFrame:
    meta = _read_object(url).copy()
    meta = meta.rename(
        columns={
            "site_id": "code",
            "site_name": "site",
            "location_type": "site_type",
            "parameter": "variable",
        }
    )

    for col in ("code", "site", "site_type", "variable"):
        if col in meta.columns and isinstance(meta[col].dtype, pd.CategoricalDtype):
            meta[col] = meta[col].astype(str)

    meta["start_date"] = pd.to_datetime(meta["start_date"], errors="coerce", utc=True).dt.tz_convert("GMT")
    meta["site_type"] = (
        meta["site_type"]
        .astype(str)
        .str.replace("Urban traffic", "Urban Traffic", regex=False)
        .str.replace("unknown unknown", "Unknown", regex=False)
    )

    if "ratified_to" in meta.columns:
        meta["ratified_to"] = pd.to_datetime(
            meta["ratified_to"], errors="coerce", utc=True
        ).dt.tz_convert("GMT")

    end_raw = meta["end_date"].astype(str)
    ongoing_mask = end_raw == "ongoing"
    today_str = pd.Timestamp.now("GMT").strftime("%Y-%m-%d")
    end_filled = end_raw.where(~ongoing_mask, today_str)
    meta["end_date"] = pd.to_datetime(end_filled, errors="coerce", utc=True).dt.tz_convert("GMT")

    if years is not None:
        end_year = meta["end_date"].dt.year
        start_year = meta["start_date"].dt.year
        meta.loc[ongoing_mask, "end_date"] = pd.NaT
        meta = meta[(start_year <= min(years)) & (end_year >= max(years))].copy()
    else:
        meta.loc[ongoing_mask, "end_date"] = pd.NaT

    meta.loc[meta["variable"] == "NOXasNO2", "variable"] = "NOx"

    if pollutants is not None:
        expanded: list[str] = []
        for p in pollutants:
            if p.lower() == "hc":
                expanded.extend(_HYDROCARBONS)
            else:
                expanded.append(p)
        p_set = {p.lower() for p in expanded}
        meta = meta[meta["variable"].astype(str).str.lower().isin(p_set)].copy()

    if not all:
        dedup_cols = [c for c in ("code", "pcode") if c in meta.columns]
        if dedup_cols:
            meta = meta.drop_duplicates(subset=dedup_cols, keep="first").copy()

    return meta


def _read_imperial_meta(
    url: str,
    all: bool,
    years: list[int] | None,
) -> pd.DataFrame:
    meta = _read_object(url).copy()
    meta = meta.rename(
        columns={
            "SiteCode": "code",
            "SiteName": "site",
            "Classification": "site_type",
            "Latitude": "latitude",
            "Longitude": "longitude",
        }
    )

    if years is not None:
        closing = pd.to_datetime(meta["ClosingDate"], errors="coerce")
        end_year = closing.dt.year.fillna(pd.Timestamp.now("UTC").year)
        opening = pd.to_datetime(meta["OpeningDate"], errors="coerce")
        start_year = opening.dt.year
        meta = meta[(start_year <= min(years)) & (end_year >= max(years))].copy()

    return meta


def _read_saqgetr_meta(
    url: str,
    years: list[int] | None,
) -> pd.DataFrame:
    warnings.warn(
        "`importEurope` has been discontinued and cannot import data after February 2024. "
        "Consider using the EEA Air Quality Download Service instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    meta = _utils.read_remote_file(url)
    if meta is None:
        raise RuntimeError(f"Could not read {url!r}.")
    meta = meta.copy()
    meta["date_start"] = pd.to_datetime(meta["date_start"], errors="coerce", utc=True)
    meta["date_end"] = pd.to_datetime(meta["date_end"], errors="coerce", utc=True)

    if years is not None:
        end_year = meta["date_end"].dt.year.fillna(pd.Timestamp.now("UTC").year)
        start_year = meta["date_start"].dt.year
        meta = meta[(start_year <= min(years)) & (end_year >= max(years))].copy()

    return meta.rename(columns={"site": "code", "site_name": "site"})
