"""Import air quality data from UK Air Pollution Networks (AURN, AQE, SAQN, WAQN, NI, Local)."""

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
    normalise_source,
    ukaq_network_info,
)
from pytopenair.importers.imperial import importKCL
from pytopenair.importers.meta import importMeta

_SITE_FILE_COLUMNS: tuple[str, ...] = (
    "site", "code", "date",
    "co", "nox", "no2", "no", "o3", "so2",
    "pm10", "pm2.5", "v10", "v2.5", "nv10", "nv2.5",
    "gr_pm10", "gr_pm2.5",
    "ws", "wd", "temp",
)

_SUMMARY_FILE_COLUMNS: tuple[str, ...] = (
    "date", "uka_code", "code", "site", "year",
    "o3", "o3_capture", "o3.summer_capture", "o3.daily.max.8hour",
    "o3.aot40v", "o3.aot40f", "somo35", "somo35_capture",
    "no", "no_capture", "no2", "no2_capture", "nox", "nox_capture",
    "so2", "so2_capture", "co", "co_capture",
    "pm10", "pm10_capture", "nv10", "nv10_capture", "v10", "v10_capture",
    "pm2.5", "pm2.5_capture", "nv2.5", "nv2.5_capture", "v2.5", "v2.5_capture",
    "gr10", "gr10_capture", "gr2.5", "gr2.5_capture", "gr_pm2.5", "gr_pm10",
)

_ALLOWED_TYPES: tuple[str, ...] = (
    "hourly", "daily", "monthly", "annual", "daqi",
    "15min", "15_min", "24_hour", "8_hour", "daily_max_8",
)

_OBJECT_SUFFIX: dict[str, str] = {
    "hourly": "",
    "15min": "_15min",
    "daily": "_daily_mean",
    "8_hour": "_8hour_mean",
    "24_hour": "_24hour_mean",
    "daily_max_8": "_daily_max_8hour",
}


def _guess_site_source(site: Sequence[str]) -> list[str]:
    ukaq_meta = importMeta("ukaq").copy()
    ukaq_meta["source"] = pd.Categorical(ukaq_meta["source"], categories=list(UKAQ_SOURCES), ordered=True)
    ukaq_meta["code"] = ukaq_meta["code"].astype(str).str.upper()
    ukaq_meta = ukaq_meta.sort_values("source", kind="mergesort").drop_duplicates(
        subset=["site", "code", "latitude", "longitude"], keep="first"
    )

    req_df = pd.DataFrame({"code": [str(s).upper() for s in site]})
    source_tbl = req_df.merge(ukaq_meta, on="code", how="left")

    if source_tbl["source"].isna().any():
        unknown = source_tbl.loc[source_tbl["source"].isna(), "code"].tolist()
        present_sources = set(ukaq_meta["source"].dropna().astype(str))
        unavailable = [s for s in UKAQ_SOURCES if s not in present_sources]
        msg = (
            "Unknown site codes detected. Please ensure all site codes can be found in `importMeta`.\n"
            f"Unknown site codes: {unknown}"
        )
        if unavailable:
            unavail_str = ", ".join(f'"{u}"' for u in unavailable)
            msg += (
                f"\nMetadata could not be imported for {unavail_str}, so sites in these networks cannot be found."
                "\nSpecify `source` to import these sites directly."
            )
        raise ValueError(msg)

    if len(source_tbl) > len(site):
        first_tbl = source_tbl.drop_duplicates(subset=["code"], keep="first")
        key_cols = ["code", "source", "site", "latitude", "longitude", "site_type"]
        first_keys = set(map(tuple, first_tbl[key_cols].itertuples(index=False, name=None)))
        other = source_tbl[
            [tuple(row) not in first_keys for row in source_tbl[key_cols].itertuples(index=False, name=None)]
        ].drop_duplicates()
        alts = [
            f"{r.code} (could also be '{r.site}' from the source: '{r.source}'.)"
            for r in other.itertuples(index=False)
        ]
        warnings.warn(
            "Ambiguous site codes detected. National networks are imported preferentially to "
            "locally managed networks.\n"
            + "\n".join(alts)
            + "\nSpecify `source` to import sites from specific monitoring networks.",
            UserWarning,
            stacklevel=3,
        )
        source_tbl = first_tbl

    return source_tbl["source"].astype(str).tolist()


def _read_site_file(
    url: str,
    file: str,
    source: str,
    data_type: str,
    pollutant: list[str],
    hc: bool,
    to_narrow: bool,
) -> pd.DataFrame | None:
    data_env = _utils.read_remote_file(url)
    obj_name = f"{file}{_OBJECT_SUFFIX[data_type]}"
    if not isinstance(data_env, dict) or obj_name not in data_env:
        return None

    thedata = data_env[obj_name].copy()
    if len(thedata) == 0:
        return None

    for col in ("site", "code"):
        if col in thedata.columns:
            thedata[col] = thedata[col].astype(str)

    gr_obj = f"{file}_daily"
    if data_type == "daily" and gr_obj in data_env:
        gr_df = data_env[gr_obj].copy()
        for col in ("site", "code"):
            if col in gr_df.columns:
                gr_df[col] = gr_df[col].astype(str)
        thedata = thedata.merge(gr_df, on=["date", "site", "code"], how="left")
        thedata = thedata.rename(columns={k: v for k, v in {"GR2.5": "gr_pm2.5", "GR10": "gr_pm10"}.items() if k in thedata.columns})

    thedata.columns = [c.lower() for c in thedata.columns]
    if "noxasno2" in thedata.columns:
        thedata = thedata.rename(columns={"noxasno2": "nox"})
    thedata["code"] = thedata["code"].astype(str)

    if not hc:
        allowed = set(_SITE_FILE_COLUMNS)
        keep_cols = [c for c in thedata.columns if c in allowed or "_qc" in c]
        thedata = thedata[keep_cols].copy()

    if "temp" in thedata.columns:
        thedata = thedata.rename(columns={"temp": "air_temp"})

    if pollutant[0] != "all":
        gr_poll = [f"gr_{p}" for p in pollutant if p in ("pm10", "pm2.5")]
        req_poll = [*pollutant, *gr_poll]
        want = ["date", "site", "code", *[c for c in [*req_poll, "ws", "wd", "air_temp"] if c in thedata.columns]]
        want = list(dict.fromkeys(want))
        thedata = thedata[want].copy()

    thedata["date"] = pd.to_datetime(thedata["date"], utc=True).dt.tz_convert("GMT")

    if to_narrow:
        non_poll = [c for c in ("date", "site", "code", "ws", "wd", "air_temp") if c in thedata.columns]
        thedata = thedata.melt(id_vars=non_poll, var_name="pollutant", value_name="value")
        thedata = thedata[[*non_poll, "pollutant", "value"]]
        thedata = thedata.sort_values(["site", "code", "pollutant", "date"], kind="mergesort").reset_index(drop=True)

    thedata.insert(0, "source", source)
    ordered = [c for c in ("source", "site", "code", "date") if c in thedata.columns]
    rest = [c for c in thedata.columns if c not in ordered]
    return thedata[[*ordered, *rest]]


def _warn_failed_downloads(site_info: pd.DataFrame, imported: list[bool]) -> None:
    df = site_info.copy()
    df["imported"] = imported
    grouped = df.groupby(["source", "code", "year"], as_index=False, sort=False)["imported"].any()
    failed = grouped[~grouped["imported"]]
    if len(failed) == 0:
        return
    n_failed = len(failed)
    lines: list[str] = []
    for (src, code), grp in failed.groupby(["source", "code"], sort=False):
        yrs = ", ".join(str(y) for y in sorted(grp["year"].tolist()))
        lines.append(f"{code} ({src}): {yrs}")
    noun = "combination" if n_failed == 1 else "combinations"
    warnings.warn(
        f"Could not import data for {n_failed} site-year {noun}:\n" + "\n".join(lines),
        UserWarning,
        stacklevel=3,
    )


def _import_site_data(
    site: list[str],
    source: list[str],
    year: list[int],
    data_type: str,
    pollutant: list[str],
    hc: bool,
    to_narrow: bool,
    verbose: bool,
    meta_data: pd.DataFrame | None,
) -> pd.DataFrame:
    site_info = pd.DataFrame({"code": [s.upper() for s in site], "source": source})
    if "local" in source and meta_data is not None:
        pcodes = meta_data.loc[meta_data["source"] == "local", ["source", "code", "pcode"]].drop_duplicates()
        site_info = site_info.merge(pcodes, on=["source", "code"], how="left")
    else:
        site_info["pcode"] = None

    rows: list[dict[str, Any]] = []
    for rec in site_info.itertuples(index=False):
        for y in year:
            fname = f"{rec.code}_{y}"
            base = ukaq_network_info(rec.source, "url")
            sub = f"{rec.pcode}/" if rec.source == "local" and pd.notna(rec.pcode) else ""
            rows.append({
                "code": rec.code,
                "source": rec.source,
                "year": y,
                "file": fname,
                "url": f"{base}{sub}{fname}.RData",
            })
    jobs = pd.DataFrame(rows)

    results: list[pd.DataFrame | None] = []
    for row in jobs.itertuples(index=False):
        try:
            res = _read_site_file(
                url=row.url,
                file=row.file,
                source=row.source,
                data_type=data_type,
                pollutant=pollutant,
                hc=hc,
                to_narrow=to_narrow,
            )
        except Exception:
            res = None
        results.append(res)

    if verbose:
        _warn_failed_downloads(jobs, [r is not None for r in results])

    valid = [r for r in results if r is not None]
    if not valid:
        return pd.DataFrame()
    return pd.concat(valid, ignore_index=True)


def _read_summary_file(
    url: str,
    source: str,
    data_type: str,
    to_narrow: bool,
    hc: bool,
) -> pd.DataFrame | None:
    thedata = _utils.read_remote_file(url)
    if thedata is None:
        return None
    thedata = thedata.copy()

    cols = list(thedata.columns)
    cols = ["nox" if c == "NOXasNO2.mean" else ("nox_capture" if c == "NOXasNO2.capture" else c) for c in cols]
    cols = [c.lower().replace(".mean", "").replace(".capture", "_capture") for c in cols]
    thedata.columns = cols

    if not hc:
        allowed = set(_SUMMARY_FILE_COLUMNS)
        thedata = thedata[[c for c in thedata.columns if c in allowed]].copy()

    if data_type == "monthly":
        thedata["date"] = pd.to_datetime(thedata["date"].astype(str), utc=True)
    elif data_type == "annual":
        thedata = thedata.rename(columns={"year": "date"}).dropna(subset=["date"]).copy()
        thedata["date"] = pd.to_datetime(thedata["date"].astype(int).astype(str) + "-01-01", utc=True)

    if to_narrow:
        id_cols = ["date", "code", "site"]
        val_cols = [c for c in thedata.columns if "capture" not in c and "uka_code" not in c and c not in id_cols]
        cap_cols = [c for c in thedata.columns if "capture" in c and "uka_code" not in c]

        values = thedata[[*id_cols, *val_cols]].melt(
            id_vars=id_cols, var_name="species", value_name="value"
        )
        capture = thedata[[*id_cols, *cap_cols]].melt(
            id_vars=id_cols, var_name="species", value_name="data_capture"
        )
        capture["species"] = capture["species"].str.replace("_capture", "", regex=False)
        thedata = values.merge(capture, on=[*id_cols, "species"], how="outer")

    thedata["site"] = thedata["site"].astype(str)
    thedata["code"] = thedata["code"].astype(str)
    thedata.insert(0, "source", source)
    return thedata


def _read_daqi_file(url: str, source: str) -> pd.DataFrame | None:
    thedata = _utils.read_remote_file(url)
    if thedata is None:
        return None
    thedata = thedata.copy()
    for col in ("code", "site", "pollutant", "measurement_period"):
        if col in thedata.columns:
            thedata[col] = thedata[col].astype(str)
    thedata["date"] = pd.to_datetime(thedata["Date"].astype(str), utc=True).dt.tz_convert("GMT")
    thedata = thedata.drop(columns=["Date"])

    idx = thedata["poll_index"]
    band = np.where(
        idx.isin([1, 2, 3]), "Low",
        np.where(idx.isin([4, 5, 6]), "Moderate",
        np.where(idx.isin([7, 8, 9]), "High",
        np.where(idx == 10, "Very High", None))),
    )
    thedata["band"] = pd.Categorical(
        band, categories=["Low", "Moderate", "High", "Very High"], ordered=False
    )

    thedata.insert(0, "source", source)
    cols = list(thedata.columns)
    # Place date after pollutant, band after poll_index
    cols_no_db = [c for c in cols if c not in ("date", "band")]
    p_idx = cols_no_db.index("pollutant") + 1
    cols_no_db.insert(p_idx, "date")
    pi_idx = cols_no_db.index("poll_index") + 1
    cols_no_db.insert(pi_idx, "band")
    return thedata[cols_no_db]


def _import_network_stats(
    source: list[str],
    year: list[int],
    data_type: str,
    to_narrow: bool,
    hc: bool,
) -> pd.DataFrame:
    uniq_sources = list(dict.fromkeys(source))
    parts: list[pd.DataFrame] = []
    for src in uniq_sources:
        base = ukaq_network_info(src, "url")
        abbr = ukaq_network_info(src, "abbr")
        for y in year:
            if data_type == "daqi":
                url = f"{base}annual_DAQI_{abbr}_{y}.rds"
                df = _read_daqi_file(url, src)
            else:
                url = f"{base}summary_{data_type}_{abbr}_{y}.rds"
                df = _read_summary_file(url, src, data_type, to_narrow=to_narrow, hc=hc)
            if df is not None:
                parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _filter_network_stats(
    aq_data: pd.DataFrame,
    site: list[str],
    pollutant: list[str],
    to_narrow: bool,
    data_type: str,
) -> pd.DataFrame:
    if any(s != "all" for s in site):
        s_set = {s.lower() for s in site}
        aq_data = aq_data[aq_data["code"].astype(str).str.lower().isin(s_set)].copy()

    if any(p != "all" for p in pollutant):
        poll_lower = [p.lower() for p in pollutant]
        poll_set = set(poll_lower)
        prefixes = tuple(f"{p}." for p in poll_lower)

        def _match_one(val: str) -> bool:
            s = re.sub(r"_capture$", "", val.lower())
            s = re.sub(r"^gr_?(pm)?", "pm", s)
            return s in poll_set or s.startswith(prefixes)

        if data_type != "daqi":
            if to_narrow:
                mask = [_match_one(str(v)) for v in aq_data["species"]]
                aq_data = aq_data.loc[mask].copy()
            else:
                id_cols = {"source", "uka_code", "code", "site", "date"}
                keep = [c for c in aq_data.columns if c in id_cols or _match_one(c)]
                aq_data = aq_data[keep].copy()
        else:
            aq_data = aq_data[aq_data["pollutant"].astype(str).str.lower().isin(poll_set)].copy()

    return aq_data


def _add_ratified_flags(
    aq_data: pd.DataFrame,
    meta: pd.DataFrame,
    to_narrow: bool,
) -> pd.DataFrame:
    m = meta.copy()
    if "ratified_to" not in m.columns:
        m["ratified_to"] = pd.Series(pd.NaT, index=m.index, dtype="datetime64[ns, GMT]")
    else:
        m["ratified_to"] = pd.to_datetime(m["ratified_to"], errors="coerce", utc=True).dt.tz_convert("GMT")

    excluded = {"V10", "NV10", "V2.5", "NV2.5", "ws", "wd", "temp"}
    m = m[m["code"].isin(aq_data["code"]) & ~m["variable"].isin(excluded)].copy()
    m = m[["source", "code", "variable", "ratified_to"]].copy()
    m["variable"] = m["variable"].astype(str).str.lower()
    m = m.drop_duplicates(subset=["source", "code", "variable"], keep="first")

    day_floor = aq_data["date"].dt.floor("D")

    def _cmp_ratified(rat_series: pd.Series) -> pd.Series:
        rat_dt = pd.to_datetime(rat_series, errors="coerce", utc=True).dt.tz_convert("GMT")
        valid = rat_dt.notna()
        res = pd.array([pd.NA] * len(rat_dt), dtype="boolean")
        if valid.any():
            cmp_vals = (day_floor[valid] <= rat_dt[valid]).to_numpy()
            res[valid.to_numpy()] = cmp_vals
        return pd.Series(res, index=aq_data.index)

    if to_narrow:
        m = m.rename(columns={"variable": "pollutant", "ratified_to": "qc"})
        m = m[m["pollutant"].isin(aq_data["pollutant"].astype(str).str.lower())].copy()
        out = aq_data.merge(m, on=["source", "code", "pollutant"], how="left")
        day_out = out["date"].dt.floor("D")
        rat_dt = pd.to_datetime(out["qc"], errors="coerce", utc=True).dt.tz_convert("GMT")
        valid = rat_dt.notna()
        res = pd.array([pd.NA] * len(out), dtype="boolean")
        if valid.any():
            res[valid.to_numpy()] = (day_out[valid] <= rat_dt[valid]).to_numpy()
        out["qc"] = res
        return out

    m = m[m["variable"].isin(aq_data.columns)].copy()
    if len(m) == 0:
        return aq_data
    wide_rat = m.pivot(index=["source", "code"], columns="variable", values="ratified_to").reset_index()
    wide_rat.columns.name = None
    qc_cols = [c for c in wide_rat.columns if c not in ("source", "code")]
    wide_rat = wide_rat.rename(columns={c: f"{c}_qc" for c in qc_cols})
    out = aq_data.merge(wide_rat, on=["source", "code"], how="left")
    day_out = out["date"].dt.floor("D")
    for c in [f"{qc}_qc" for qc in qc_cols]:
        rat_dt = pd.to_datetime(out[c], errors="coerce", utc=True).dt.tz_convert("GMT")
        valid = rat_dt.notna()
        res = pd.array([pd.NA] * len(out), dtype="boolean")
        if valid.any():
            res[valid.to_numpy()] = (day_out[valid] <= rat_dt[valid]).to_numpy()
        out[c] = res
    return out


def _add_site_meta(
    aq_data: pd.DataFrame,
    meta_data: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    m = meta_data.drop_duplicates(subset=["source", "code"], keep="first")
    m = m[["source", "code", *columns]]
    return aq_data.merge(m, on=["source", "code"], how="left")


def importUKAQ(
    site: str | Sequence[str] | None = None,
    year: int | Sequence[int] | None = None,
    source: str | Sequence[str] | None = None,
    data_type: str = "hourly",
    pollutant: str | Sequence[str] = "all",
    hc: bool = False,
    meta: bool = False,
    meta_columns: Sequence[str] | str = ("site_type", "latitude", "longitude"),
    meteo: bool = True,
    ratified: bool = False,
    to_narrow: bool = False,
    verbose: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Import air pollution data across UK monitoring networks."""
    poll_list = [str(p).lower() for p in as_list(pollutant)] or ["all"]

    dt_lower = str(data_type).lower()
    arg_match([dt_lower], _ALLOWED_TYPES, arg_name="data_type")

    if ratified and dt_lower != "hourly":
        warnings.warn(
            f"`ratified` is only available for hourly data, and will be ignored for `data_type` '{dt_lower}'.",
            UserWarning,
            stacklevel=2,
        )

    if dt_lower == "15_min":
        dt_lower = "15min"

    is_stats = dt_lower in ("annual", "monthly", "daqi")

    if year is None:
        raise ValueError("`year` must be supplied.")
    years = [int(y) for y in as_list(year)]

    if site is None:
        if not is_stats:
            raise ValueError(
                f"`site` must be supplied when `data_type` is '{dt_lower}'. "
                "`site` can only be omitted when `data_type` is 'annual', 'monthly' or 'daqi'."
            )
        if source is None:
            raise ValueError(f"Please provide a `source` when `data_type` is '{dt_lower}'.")
        sites = ["all"]
    else:
        sites = [str(s) for s in as_list(site)]

    if source is not None:
        sources = arg_match(normalise_source(source), UKAQ_SOURCES, arg_name="source")
    else:
        sources = _guess_site_source(sites)

    if "local" in sources:
        warnings.warn(
            "'local' data is associated with locally managed air quality network sites in England. "
            "These sites are not part of the AURN national network, and therefore may not have the same "
            "level of quality control applied to them.",
            UserWarning,
            stacklevel=2,
        )

    meta_cols_list = [str(c) for c in as_list(meta_columns)]
    if meta:
        meta_opts = [
            "site_type", "latitude", "longitude", "zone", "agglomeration", "local_authority"
        ]
        if "local" in sources:
            meta_opts.append("provider")
        arg_match(meta_cols_list, meta_opts, arg_name="meta_columns")

    if dt_lower == "daqi" and "local" in sources:
        raise ValueError("`data_type` 'daqi' is not available for locally managed networks.")

    if not is_stats:
        if len(sources) == 1:
            sources = sources * len(sites)
        elif len(sources) != len(sites):
            raise ValueError(
                f"Length of `source` ({len(sources)}) not equal to 1 or length of `site` ({len(sites)})."
            )

    add_qc = ratified and dt_lower == "hourly"
    meta_data: pd.DataFrame | None = None
    if meta or add_qc or (not is_stats and "local" in sources):
        meta_data = importMeta(list(dict.fromkeys(sources)), all=True, duplicate=True)

    if is_stats:
        aq_data = _import_network_stats(
            source=sources,
            year=years,
            data_type=dt_lower,
            to_narrow=to_narrow,
            hc=hc,
        )
    else:
        aq_data = _import_site_data(
            site=sites,
            source=sources,
            year=years,
            data_type=dt_lower,
            pollutant=poll_list,
            hc=hc,
            to_narrow=to_narrow,
            verbose=verbose,
            meta_data=meta_data,
        )

    if len(aq_data) == 0:
        raise ValueError("No data returned. Check `site`, `year` and `source`.")

    if add_qc and meta_data is not None:
        if "local" in sources:
            warnings.warn(
                "Ratification information is not available for locally managed networks; "
                "their `qc` values will be NA.",
                UserWarning,
                stacklevel=2,
            )
        aq_data = _add_ratified_flags(aq_data, meta_data, to_narrow=to_narrow)

    if is_stats:
        aq_data = _filter_network_stats(
            aq_data, site=sites, pollutant=poll_list, to_narrow=to_narrow, data_type=dt_lower
        )

    if not meteo:
        aq_data = aq_data.drop(columns=[c for c in ("ws", "wd", "air_temp") if c in aq_data.columns])

    front = [c for c in ("source", "site", "code", "date") if c in aq_data.columns]
    tail_met = [c for c in ("ws", "wd", "air_temp") if c in aq_data.columns]
    middle = [c for c in aq_data.columns if c not in front and c not in tail_met]
    aq_data = aq_data[[*front, *middle, *tail_met]]

    if meta and meta_data is not None:
        aq_data = _add_site_meta(aq_data, meta_data, columns=meta_cols_list)

    aq_data = aq_data.sort_values(["source", "site"], kind="mergesort").reset_index(drop=True)
    return aq_data


def importAURN(
    site: str | Sequence[str] | None = None,
    year: int | Sequence[int] | None = None,
    data_type: str = "hourly",
    pollutant: str | Sequence[str] = "all",
    hc: bool = False,
    meta: bool = False,
    meta_columns: Sequence[str] | str = ("site_type", "latitude", "longitude"),
    meteo: bool = True,
    ratified: bool = False,
    to_narrow: bool = False,
    verbose: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Import data from the UK Automatic Urban and Rural Network (AURN)."""
    return importUKAQ(
        site=site, year=year, data_type=data_type, pollutant=pollutant, hc=hc,
        meta=meta, meta_columns=meta_columns, meteo=meteo, ratified=ratified,
        to_narrow=to_narrow, verbose=verbose, progress=progress, source="aurn",
    )


def importAQE(
    site: str | Sequence[str] | None = None,
    year: int | Sequence[int] | None = None,
    data_type: str = "hourly",
    pollutant: str | Sequence[str] = "all",
    meta: bool = False,
    meta_columns: Sequence[str] | str = ("site_type", "latitude", "longitude"),
    meteo: bool = True,
    ratified: bool = False,
    to_narrow: bool = False,
    verbose: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Import data from the Air Quality England (AQE) network."""
    return importUKAQ(
        site=site, year=year, data_type=data_type, pollutant=pollutant,
        meta=meta, meta_columns=meta_columns, meteo=meteo, ratified=ratified,
        to_narrow=to_narrow, verbose=verbose, progress=progress, source="aqe",
    )


def importSAQN(
    site: str | Sequence[str] | None = None,
    year: int | Sequence[int] | None = None,
    data_type: str = "hourly",
    pollutant: str | Sequence[str] = "all",
    meta: bool = False,
    meta_columns: Sequence[str] | str = ("site_type", "latitude", "longitude"),
    meteo: bool = True,
    ratified: bool = False,
    to_narrow: bool = False,
    verbose: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Import data from the Scottish Air Quality Network (SAQN)."""
    return importUKAQ(
        site=site, year=year, data_type=data_type, pollutant=pollutant,
        meta=meta, meta_columns=meta_columns, meteo=meteo, ratified=ratified,
        to_narrow=to_narrow, verbose=verbose, progress=progress, source="saqn",
    )


def importWAQN(
    site: str | Sequence[str] | None = None,
    year: int | Sequence[int] | None = None,
    data_type: str = "hourly",
    pollutant: str | Sequence[str] = "all",
    meta: bool = False,
    meta_columns: Sequence[str] | str = ("site_type", "latitude", "longitude"),
    meteo: bool = True,
    ratified: bool = False,
    to_narrow: bool = False,
    verbose: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Import data from the Welsh Air Quality Network (WAQN)."""
    return importUKAQ(
        site=site, year=year, data_type=data_type, pollutant=pollutant,
        meta=meta, meta_columns=meta_columns, meteo=meteo, ratified=ratified,
        to_narrow=to_narrow, verbose=verbose, progress=progress, source="waqn",
    )


def importNI(
    site: str | Sequence[str] | None = None,
    year: int | Sequence[int] | None = None,
    data_type: str = "hourly",
    pollutant: str | Sequence[str] = "all",
    meta: bool = False,
    meta_columns: Sequence[str] | str = ("site_type", "latitude", "longitude"),
    meteo: bool = True,
    ratified: bool = False,
    to_narrow: bool = False,
    verbose: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Import data from the Northern Ireland Air Quality Network (NI)."""
    return importUKAQ(
        site=site, year=year, data_type=data_type, pollutant=pollutant,
        meta=meta, meta_columns=meta_columns, meteo=meteo, ratified=ratified,
        to_narrow=to_narrow, verbose=verbose, progress=progress, source="ni",
    )


def importLocal(
    site: str | Sequence[str] | None = None,
    year: int | Sequence[int] | None = None,
    data_type: str = "hourly",
    pollutant: str | Sequence[str] = "all",
    meta: bool = False,
    meta_columns: Sequence[str] | str = ("site_type", "latitude", "longitude"),
    to_narrow: bool = False,
    verbose: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Import data from locally managed air quality monitoring networks in England."""
    return importUKAQ(
        site=site, year=year, data_type=data_type, pollutant=pollutant,
        meta=meta, meta_columns=meta_columns, meteo=True, ratified=False,
        to_narrow=to_narrow, verbose=verbose, progress=progress, source="local",
    )


__all__ = [
    "importUKAQ",
    "importAURN",
    "importAQE",
    "importKCL",
    "importLocal",
    "importNI",
    "importSAQN",
    "importWAQN",
]
