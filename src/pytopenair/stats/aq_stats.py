"""Port of ``openair/R/aqStats.R`` — annual air quality summary statistics."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pytopenair.core.kernels import rolling_average_cpp
from pytopenair.core.utilities import (
    check_duplicate_rows,
    check_numeric,
    check_prep,
    map_type,
    normalise_type,
)
from pytopenair.utils.cut_data import cutData
from pytopenair.utils.date_pad import _find_time_interval, datePad
from pytopenair.utils.select_by_date import selectByDate
from pytopenair.utils.time_average import timeAverage


def _format_pct_col(p: float) -> str:
    return f"percentile.{int(p) if float(p).is_integer() else p}"


def _calc_stats_group(
    grp: pd.DataFrame,
    pol_name: str,
    data_thresh: float,
    pct_list: list[float],
    align: str,
    cut_kwargs: dict[str, Any],
) -> pd.DataFrame:
    df = grp[["date", "value"]].copy()
    tz = df["date"].dt.tz
    min_dt = df["date"].min()
    max_dt = df["date"].max()

    start_dt = pd.Timestamp(year=min_dt.year, month=1, day=1, tz=tz)
    boundary = pd.Timestamp(year=max_dt.year, month=1, day=1, tz=tz)
    ceil_dt = boundary if max_dt == boundary else pd.Timestamp(year=max_dt.year + 1, month=1, day=1, tz=tz)
    end_dt = ceil_dt - pd.Timedelta(seconds=3600)

    interval = str(_find_time_interval(df["date"]))
    if len(df) >= 2 and start_dt <= end_dt:
        padded = datePad(df, start_date=start_dt, end_date=end_dt, interval=interval)
    else:
        padded = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    padded["year"] = padded["date"].dt.year
    vals = padded["value"].to_numpy(dtype=np.float64)
    valid = vals[~np.isnan(vals)]
    n_total = len(vals)
    n_valid = len(valid)

    dat_cap = (float(n_valid) / float(n_total) * 100.0) if n_total > 0 else 0.0
    mean_val = float(np.mean(valid)) if n_valid > 0 else math.nan
    min_val = float(np.min(valid)) if n_valid > 0 else math.nan
    max_val = float(np.max(valid)) if n_valid > 0 else math.nan
    median_val = float(np.median(valid)) if n_valid > 0 else math.nan

    if n_valid > 0:
        probs = [p / 100.0 for p in pct_list]
        pct_vals = [float(v) for v in np.quantile(valid, probs, method="linear")]
    else:
        pct_vals = [math.nan] * len(pct_list)

    pol_lower = pol_name.lower()
    is_no2 = "no2" in pol_lower
    is_pm10 = "pm10" in pol_lower
    is_o3 = "o3" in pol_lower

    align_norm = "centre" if align == "center" else align
    thresh_prop = float(data_thresh) / 100.0

    if n_total >= 8:
        roll8 = np.asarray(
            rolling_average_cpp(vals, width=8, alignment=align_norm, threshold=thresh_prop, statistic="mean")["values"],
            dtype=np.float64,
        )
    else:
        roll8 = np.full(n_total, np.nan, dtype=np.float64)

    if n_total >= 24:
        roll24 = np.asarray(
            rolling_average_cpp(vals, width=24, alignment=align_norm, threshold=thresh_prop, statistic="mean")["values"],
            dtype=np.float64,
        )
    else:
        roll24 = np.full(n_total, np.nan, dtype=np.float64)

    r8_valid = roll8[~np.isnan(roll8)]
    r24_valid = roll24[~np.isnan(roll24)]
    roll_8_max = float(np.max(r8_valid)) if len(r8_valid) > 0 else math.nan
    roll_24_max = float(np.max(r24_valid)) if len(r24_valid) > 0 else math.nan

    daily = timeAverage(
        padded[["date", "value"]],
        avg_time="day",
        statistic="mean",
        data_thresh=data_thresh,
        progress=False,
    )
    dvals = daily["value"].to_numpy(dtype=np.float64)
    dvalid = dvals[~np.isnan(dvals)]
    max_daily = float(np.max(dvalid)) if len(dvalid) > 0 else math.nan

    row: dict[str, Any] = {
        "date": padded["date"].min(),
        "dat.cap": dat_cap,
        "mean": mean_val,
        "min": min_val,
        "max": max_val,
        "median": median_val,
    }
    for p, pv in zip(pct_list, pct_vals):
        row[_format_pct_col(p)] = pv

    if is_no2:
        row["hours"] = int(np.sum(valid > 200.0))

    row["max_daily"] = max_daily
    if is_pm10:
        row["days"] = int(np.sum(dvalid > 50.0))

    row["roll_8_max"] = roll_8_max
    row["roll_24_max"] = roll_24_max

    if is_o3:
        r8_df = pd.DataFrame({"day": padded["date"].dt.floor("D"), "roll8": roll8})
        day_max_r8 = r8_df.groupby("day", sort=False)["roll8"].max().to_numpy(dtype=np.float64)
        day_max_valid = day_max_r8[~np.isnan(day_max_r8)]
        row["roll.8.O3.gt.100"] = int(np.sum(day_max_valid > 100.0))
        row["roll.8.O3.gt.120"] = int(np.sum(day_max_valid > 120.0))

        aot_df = selectByDate(padded[["date", "value"]], month=list(range(4, 10)))
        if len(aot_df) > 0:
            aot_df = cutData(aot_df, type="daylight", **cut_kwargs)
            dl_vals = aot_df.loc[aot_df["daylight"] == "daylight", "value"].to_numpy(dtype=np.float64)
            dl_valid = dl_vals[~np.isnan(dl_vals)]
            row["AOT40"] = float(np.sum(np.maximum(dl_valid - 80.0, 0.0)) * 0.50)

    exempt = {
        "year",
        "date",
        "dat.cap",
        "hours",
        "days",
        "roll.8.O3.gt.100",
        "roll.8.O3.gt.120",
        "AOT40",
    }
    if dat_cap < data_thresh:
        for col in list(row.keys()):
            if col not in exempt:
                row[col] = math.nan

    return pd.DataFrame([row])


def aqStats(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "no2",
    type: str | Sequence[str] | None = None,
    data_thresh: float = 0.0,
    percentile: float | Sequence[float] = (95, 99),
    transpose: bool = False,
    progress: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    """Port of ``openair::aqStats`` — calculate annual summary statistics for air pollution data."""
    del progress  # accepted for 1:1 signature compatibility
    norm_type = normalise_type(type)

    pol_list = [pollutant] if isinstance(pollutant, str) else list(pollutant)
    pct_list = (
        [float(percentile)]
        if isinstance(percentile, (int, float, np.number))
        else [float(p) for p in percentile]
    )

    align = str(kwargs.pop("align", "centre"))
    cut_kwargs = dict(kwargs)

    df = cutData(mydata, type=norm_type, **cut_kwargs)
    check_duplicate_rows(df, norm_type, abort=True)

    vars_req = list(dict.fromkeys(["date", *pol_list, *(norm_type or [])]))
    df = check_prep(df, vars_=vars_req, type_arg=None)
    df = check_numeric(df, vars_=pol_list)

    id_vars = list(dict.fromkeys(["date", *(norm_type or [])]))
    long_df = df.melt(
        id_vars=id_vars,
        value_vars=pol_list,
        var_name="pollutant",
        value_name="value",
    )
    long_df["year"] = long_df["date"].dt.year

    group_vars = [*(norm_type or []), "pollutant", "year"]

    results = map_type(
        long_df,
        type_cols=group_vars,
        fun=lambda grp: _calc_stats_group(
            grp,
            pol_name=str(grp["pollutant"].iloc[0]),
            data_thresh=float(data_thresh),
            pct_list=pct_list,
            align=align,
            cut_kwargs=cut_kwargs,
        ),
    )

    if transpose and len(results) > 0:
        unite_vars = [*(norm_type or []), "pollutant"]
        id_cols = [*group_vars, "date"]
        stat_cols = [c for c in results.columns if c not in id_cols]

        melted = results.melt(
            id_vars=id_cols,
            value_vars=stat_cols,
            var_name="name",
            value_name="value",
        )
        melted["site_pol"] = melted[unite_vars].astype(str).agg("_".join, axis=1)

        site_pol_order = list(dict.fromkeys(melted["site_pol"].tolist()))
        name_order = list(dict.fromkeys(stat_cols))

        wide = (
            melted.pivot_table(
                index=["year", "date", "name"],
                columns="site_pol",
                values="value",
                aggfunc="first",
                sort=False,
            )
            .reindex(columns=site_pol_order)
            .reset_index()
        )
        wide.columns.name = None
        wide["name"] = pd.Categorical(wide["name"], categories=name_order, ordered=True)
        wide = wide.sort_values(["year", "date", "name"], kind="mergesort").reset_index(drop=True)
        wide["name"] = wide["name"].astype(str)
        wide = wide.rename(columns=lambda c: str(c).replace("_", " "))
        return wide

    if norm_type and len(results) > 0:
        for col in norm_type:
            if col in df.columns and isinstance(df[col].dtype, pd.CategoricalDtype):
                results[col] = pd.Categorical(
                    results[col],
                    categories=df[col].cat.categories,
                    ordered=df[col].cat.ordered,
                )

    return results.reset_index(drop=True)
