"""Import air quality data from Imperial College London (formerly KCL) networks."""

from __future__ import annotations

from typing import Any, Sequence
import warnings

import pandas as pd

from pytopenair.importers import _utils
from pytopenair.importers._utils import as_list
from pytopenair.importers.meta import importMeta


def _read_rdata_dict(url: str) -> dict[str, Any]:
    obj = _utils.read_remote_file(url)
    if obj is None:
        raise RuntimeError(f"Could not read {url!r}.")
    if isinstance(obj, dict):
        return obj
    return {"data": obj}


def _pad_hourly_site(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < 2:
        return df
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("GMT")
    site_val = df["site"].iloc[0] if "site" in df.columns else None
    full_idx = pd.date_range(df["date"].min(), df["date"].max(), freq="1h", tz="GMT")
    out = pd.DataFrame({"date": full_idx}).merge(df, on="date", how="left")
    if "site" in out.columns and site_val is not None:
        out["site"] = out["site"].fillna(site_val)
    return out


def importImperial(
    site: str | Sequence[str],
    year: int | Sequence[int],
    pollutant: str | Sequence[str] = "all",
    meta: bool = False,
    meteo: bool = False,
    extra: bool = False,
    units: str = "mass",
    to_narrow: bool = False,
    progress: bool = True,
) -> pd.DataFrame | None:
    """Import hourly mean data from Imperial College London air pollution networks."""
    if site is None:
        raise ValueError("`site` must be provided.")
    if year is None:
        raise ValueError("`year` must be provided.")

    sites_req = [str(s).upper() for s in as_list(site)]
    years_req = [int(y) for y in as_list(year)]
    if not sites_req or not years_req:
        raise ValueError("`site` and `year` must not be empty.")

    sites_env = _read_rdata_dict("http://londonair.org.uk/r_data/sites.RData")
    sites_df = sites_env.get("sites", next(iter(sites_env.values())))
    site_map: dict[str, str] = {}
    for code_req in sites_req:
        matched = sites_df[sites_df["SiteCode"].astype(str).str.upper() == code_req]
        if len(matched) > 0:
            site_map[code_req] = str(matched["SiteName"].iloc[0])

    files = [f"{s}_{y}" for s in sites_req for y in years_req]

    parts: list[pd.DataFrame] = []
    for fname in files:
        url = f"http://londonair.org.uk/r_data/{fname}.RData"
        try:
            env = _read_rdata_dict(url)
            x = env.get("x", next(iter(env.values()))).copy()
            x["date"] = pd.to_datetime(x["date"], utc=True).dt.tz_convert("GMT")
            start = pd.Timestamp(
                year=int(x["date"].iloc[0].year),
                month=1,
                day=1,
                hour=0,
                minute=0,
                second=0,
                tz="GMT",
            )
            if x["date"].iloc[0] != start:
                first_row = pd.DataFrame({"date": [start], "site": [x["site"].iloc[0]]})
                x = pd.concat([first_row, x], ignore_index=True)
            x = _pad_hourly_site(x)
            parts.append(x)
        except Exception:
            warnings.warn(f"{fname} does not exist - ignoring that one.", UserWarning, stacklevel=2)

    if not parts:
        warnings.warn("No data to import - check site codes and year.", UserWarning, stacklevel=2)
        return None

    thedata = pd.concat(parts, ignore_index=True)
    if len(thedata) < 1:
        warnings.warn("No data to import - check site codes and year.", UserWarning, stacklevel=2)
        return None

    thedata["code"] = thedata["site"].astype(str)
    if site_map:
        thedata["site"] = thedata["code"].map(lambda c: site_map.get(c, c))

    thedata.columns = [c.lower() for c in thedata.columns]

    pollutants = [str(p).lower() for p in as_list(pollutant)]
    if pollutants and pollutants != ["all"]:
        keep_cols = ["date", *[p for p in pollutants if p in thedata.columns], "site", "code"]
        thedata = thedata[keep_cols].copy()

    if units == "mass":
        factors = {"nox": 1.91, "no2": 1.91, "o3": 2.00, "so2": 2.66, "co": 1.16, "pm10_raw": 1.30}
        for col, mult in factors.items():
            if col in thedata.columns:
                thedata[col] = thedata[col] * mult
    else:
        if "pm10" in thedata.columns and "pm10_raw" in thedata.columns:
            thedata["pm10_raw"] = thedata["pm10_raw"] * 1.30

    if "pmfr" in thedata.columns:
        thedata = thedata.rename(columns={"pmfr": "v10"})
        thedata["v10"] = -1 * thedata["v10"]
    if "p2fr" in thedata.columns:
        thedata = thedata.rename(columns={"p2fr": "v2.5"})
        thedata["v2.5"] = -1 * thedata["v2.5"]
    if "pmfb" in thedata.columns:
        thedata = thedata.rename(columns={"pmfb": "nv10"})
    if "p2fb" in thedata.columns:
        thedata = thedata.rename(columns={"p2fb": "nv2.5"})

    if not extra:
        the_names = {
            "date", "co", "nox", "no2", "no", "o3", "so2",
            "pm10", "pm10_raw", "pm25", "v10", "v2.5", "nv10", "nv2.5",
            "code", "site",
        }
        thedata = thedata[[c for c in thedata.columns if c in the_names]].copy()

    if len(thedata) == 0:
        return None

    time_diff_days = (pd.Timestamp.now("GMT") - thedata["date"].max()).total_seconds() / 86400.0
    if time_diff_days < 180:
        warnings.warn("Some of the more recent data may not be ratified.", UserWarning, stacklevel=2)

    if meteo:
        met_env = _read_rdata_dict("http://londonair.org.uk/r_data/metData.RData")
        met_df = met_env.get("met", next(iter(met_env.values()))).copy()
        met_df["date"] = pd.to_datetime(met_df["date"], utc=True).dt.tz_convert("GMT")
        thedata = thedata.merge(met_df, on="date", how="inner")

    thedata["date"] = pd.to_datetime(thedata["date"], utc=True).dt.tz_convert("GMT")
    thedata = thedata.sort_values(["site", "date"], kind="mergesort").reset_index(drop=True)

    if meta:
        meta_data = importMeta(source="imperial")
        thedata = thedata.merge(meta_data, on=["code", "site"], how="inner")

    if to_narrow:
        id_vars = ["date", "site", "code"]
        if meta:
            for extra_id in ("latitude", "longitude", "site_type", "site.type"):
                if extra_id in thedata.columns:
                    id_vars.append(extra_id)
        thedata = thedata.melt(id_vars=id_vars, var_name="pollutant", value_name="value")
        thedata = thedata.sort_values(
            ["site", "code", "pollutant", "date"], kind="mergesort"
        ).reset_index(drop=True)

    return thedata


def importKCL(
    site: str | Sequence[str],
    year: int | Sequence[int],
    pollutant: str | Sequence[str] = "all",
    met: bool = False,
    units: str = "mass",
    extra: bool = False,
    meta: bool = False,
    to_narrow: bool = False,
    progress: bool = True,
) -> pd.DataFrame | None:
    """Deprecated alias for :func:`importImperial`."""
    warnings.warn(
        "`importKCL` has been superseded by, and is equivalent to, `importImperial`. "
        "Please use `importImperial` going forward.",
        DeprecationWarning,
        stacklevel=2,
    )
    return importImperial(
        site=site,
        year=year,
        pollutant=pollutant,
        meteo=met,
        units=units,
        meta=meta,
        extra=extra,
        to_narrow=to_narrow,
        progress=progress,
    )
