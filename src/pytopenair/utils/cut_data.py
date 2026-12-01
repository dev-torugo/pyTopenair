"""Port of ``openair/R/cutData.R`` — data conditioning utilities."""

from __future__ import annotations

import math
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd

from pytopenair.core.utilities import date_types, pad_string

_VALID_DROPS = ("default", "empty", "outside", "none")
_MONTH_NAMES_FULL = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_MONTH_NAMES_ABBR = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
_WEEKDAY_NAMES_FULL = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_WEEKDAY_NAMES_ABBR = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_WD_LABELS: dict[int, list[str]] = {
    4: ["E", "S", "W", "N"],
    8: ["NE", "E", "SE", "S", "SW", "W", "NW", "N"],
    16: [
        "NNE",
        "NE",
        "ENE",
        "E",
        "ESE",
        "SE",
        "SSE",
        "S",
        "SSW",
        "SW",
        "WSW",
        "W",
        "WNW",
        "NW",
        "NNW",
        "N",
    ],
    32: [
        "NbE",
        "NNE",
        "NEbN",
        "NE",
        "NEbE",
        "ENE",
        "EbN",
        "E",
        "EbS",
        "ESE",
        "SEbE",
        "SE",
        "SEbS",
        "SSE",
        "SbE",
        "S",
        "SbW",
        "SSW",
        "SWbS",
        "SW",
        "SWbW",
        "WSW",
        "WbS",
        "W",
        "WbN",
        "WNW",
        "NWbW",
        "NW",
        "NWbN",
        "NNW",
        "NbW",
        "N",
    ],
}


def _format_r_breaks(
    brks: np.ndarray,
    include_lowest: bool = True,
    right: bool = True,
    dig_lab: int = 3,
) -> list[str]:
    """Format interval labels identically to R ``base::cut.default``."""
    nb = len(brks)
    ok = False
    ch_br: list[str] = []
    for dig in range(dig_lab, max(12, dig_lab) + 1):
        ch_br = [f"{0.0 + float(b):.{dig}g}" for b in brks]
        if all(ch_br[i] != ch_br[i + 1] for i in range(nb - 1)):
            ok = True
            break

    if not ok:
        return [f"Range_{i + 1}" for i in range(nb - 1)]

    left_ch = "(" if right else "["
    right_ch = "]" if right else ")"
    labels = [f"{left_ch}{ch_br[i]},{ch_br[i + 1]}{right_ch}" for i in range(nb - 1)]
    if include_lowest:
        if right:
            labels[0] = "[" + labels[0][1:]
        else:
            labels[-1] = labels[-1][:-1] + "]"
    return labels


def _r_cut(
    x: Sequence[float] | np.ndarray | pd.Series,
    breaks: int | Sequence[float] | np.ndarray,
    labels: Sequence[str] | None = None,
    include_lowest: bool = False,
    right: bool = True,
    dig_lab: int = 3,
    ordered_result: bool = False,
) -> pd.Categorical:
    """Port of R ``base::cut.default`` preserving R break calculation and labels."""
    arr = np.asarray(x, dtype=np.float64)
    if isinstance(breaks, (int, np.integer)):
        n_bins = int(breaks)
        if n_bins < 2:
            raise ValueError("invalid number of intervals")
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            raise ValueError("Cannot cut an all-NA vector by number of intervals.")
        rx_min = float(np.min(valid))
        rx_max = float(np.max(valid))
        dx = rx_max - rx_min
        if dx == 0.0:
            dx = abs(rx_min) if rx_min != 0.0 else 1.0
        brks = np.linspace(rx_min, rx_max, n_bins + 1, dtype=np.float64)
        brks[0] = rx_min - dx / 1000.0
        brks[-1] = rx_max + dx / 1000.0
    else:
        brks = np.sort(np.asarray(breaks, dtype=np.float64))
        if len(brks) < 2 or len(np.unique(brks)) != len(brks):
            raise ValueError("'breaks' are not unique")

    if labels is None:
        lbls = _format_r_breaks(brks, include_lowest=include_lowest, right=right, dig_lab=dig_lab)
    else:
        lbls = list(labels)
        if len(lbls) != len(brks) - 1:
            raise ValueError("number of intervals and length of 'labels' differ")

    codes = np.full(len(arr), -1, dtype=np.int64)
    not_na = ~np.isnan(arr)
    vals = arr[not_na]
    if len(vals) > 0:
        if right:
            c = np.searchsorted(brks, vals, side="left") - 1
            if include_lowest:
                c[vals == brks[0]] = 0
            else:
                c[vals == brks[0]] = -1
            c[(vals < brks[0]) | (vals > brks[-1])] = -1
        else:
            c = np.searchsorted(brks, vals, side="right") - 1
            if include_lowest:
                c[vals == brks[-1]] = len(brks) - 2
            else:
                c[vals == brks[-1]] = -1
            c[(vals < brks[0]) | (vals > brks[-1])] = -1
        codes[not_na] = c

    return pd.Categorical.from_codes(codes, categories=lbls, ordered=ordered_result)


def _drop_na_by_type(df: pd.DataFrame, col: str) -> pd.DataFrame:
    n_na = int(df[col].isna().sum())
    if n_na > 0:
        warnings.warn(
            f"Removing {n_na} rows due to missing {col} data.",
            UserWarning,
            stacklevel=3,
        )
        df = df[df[col].notna()].copy()
    return df


def _to_datetime_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s)


def _cut_vec_numeric(x: pd.Series, col_name: str, n_levels: int, is_axis: bool) -> pd.Categorical:
    arr = x.to_numpy(dtype=np.float64)
    non_na = arr[~np.isnan(arr)]
    uniq = np.unique(non_na)
    if len(uniq) <= 1:
        if len(uniq) == 0:
            return pd.Categorical([np.nan] * len(arr), categories=[])
        val = float(0.0 + uniq[0])
        lvl = f"{val:.15g}"
        if not is_axis:
            lvl = f"{col_name} {lvl}"
        return pd.Categorical([lvl] * len(arr), categories=[lvl], ordered=False)

    quants = np.unique(np.quantile(non_na, np.linspace(0.0, 1.0, n_levels + 1)))
    cat = _r_cut(arr, breaks=quants, include_lowest=True, right=True, ordered_result=False)
    cleaned = [
        lbl.replace("(", "").replace(")", "").replace("[", "").replace("]", "").replace(",", " to ")
        for lbl in cat.categories
    ]
    if not is_axis:
        cleaned = [f"{col_name} {lbl}" for lbl in cleaned]
    return pd.Categorical.from_codes(cat.codes, categories=cleaned, ordered=False)


def _cut_vec_year(dates: pd.Series, drop: str) -> pd.Categorical:
    yrs = _to_datetime_series(dates).dt.year
    valid = yrs.dropna().astype(int)
    if drop in ("default", "empty"):
        lvls = [str(y) for y in sorted(valid.unique())]
    else:
        lvls = [str(y) for y in range(int(valid.min()), int(valid.max()) + 1)]
    vals = yrs.map(lambda y: str(int(y)) if pd.notna(y) else np.nan)
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_hour(dates: pd.Series, drop: str) -> pd.Categorical:
    hrs = _to_datetime_series(dates).dt.hour
    valid = hrs.dropna().astype(int)
    if drop == "none":
        lvls = [str(h) for h in range(24)]
    elif drop == "outside":
        lvls = [str(h) for h in range(int(valid.min()), int(valid.max()) + 1)]
    else:
        lvls = [str(h) for h in sorted(valid.unique())]
    vals = hrs.map(lambda h: str(int(h)) if pd.notna(h) else np.nan)
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_week(dates: pd.Series, drop: str) -> pd.Categorical:
    dt = _to_datetime_series(dates)
    wk_str = dt.dt.strftime("%W")
    wk_num = pd.to_numeric(wk_str, errors="coerce")
    valid = wk_num.dropna().astype(int)
    if drop == "none":
        lvls = pad_string(range(54), 2)
    elif drop == "outside":
        lvls = pad_string(range(int(valid.min()), int(valid.max()) + 1), 2)
    else:
        lvls = pad_string(sorted(valid.unique()), 2)
    return pd.Categorical(wk_str, categories=lvls, ordered=True)


def _cut_vec_weekend(dates: pd.Series, drop: str) -> pd.Categorical:
    wdays = _to_datetime_series(dates).dt.day_of_week  # Mon=0..Sun=6
    vals = pd.Series(np.where(wdays < 5, "weekday", "weekend"), index=dates.index, dtype=object)
    vals[wdays.isna()] = np.nan
    lvls = ["weekday", "weekend"]
    if drop in ("empty", "outside"):
        present = set(vals.dropna())
        lvls = [lv for lv in lvls if lv in present]
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_weekday(dates: pd.Series, is_axis: bool, start_day: int, drop: str) -> pd.Categorical:
    base_names = _WEEKDAY_NAMES_ABBR if is_axis else _WEEKDAY_NAMES_FULL
    start_idx = 6 if start_day == 0 else (start_day - 1) % 7
    rotated = [base_names[(start_idx + i) % 7] for i in range(7)]

    wdays = _to_datetime_series(dates).dt.day_of_week  # Mon=0..Sun=6
    pos = wdays.map(lambda w: (int(w) - start_idx) % 7 if pd.notna(w) else np.nan)
    vals = pos.map(lambda p: rotated[int(p)] if pd.notna(p) else np.nan)

    present_pos = sorted(pos.dropna().astype(int).unique())
    if drop in ("default", "empty"):
        lvls = [rotated[p] for p in present_pos]
    elif drop == "none":
        lvls = rotated
    else:  # outside
        lvls = rotated[present_pos[0] : present_pos[-1] + 1] if present_pos else []
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_month(dates: pd.Series, is_axis: bool, drop: str) -> pd.Categorical:
    base_names = _MONTH_NAMES_ABBR if is_axis else _MONTH_NAMES_FULL
    m_idx = _to_datetime_series(dates).dt.month  # 1..12
    vals = m_idx.map(lambda m: base_names[int(m) - 1] if pd.notna(m) else np.nan)
    present = sorted((m_idx.dropna().astype(int) - 1).unique())
    if drop in ("default", "empty"):
        lvls = [base_names[i] for i in present]
    elif drop == "none":
        lvls = list(base_names)
    else:  # outside
        lvls = list(base_names[present[0] : present[-1] + 1]) if present else []
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _filter_chronological_levels(all_levels: list[str], vals: Sequence[Any], drop: str) -> list[str]:
    if drop in ("default", "empty"):
        present = set(vals)
        return [lv for lv in all_levels if lv in present]
    if drop == "none":
        return all_levels
    # outside
    present = set(vals)
    indices = [i for i, lv in enumerate(all_levels) if lv in present]
    if not indices:
        return []
    return all_levels[min(indices) : max(indices) + 1]


def _cut_vec_monthyear(dates: pd.Series, is_axis: bool, drop: str) -> pd.Categorical:
    yrs = _cut_vec_year(dates, drop="none")
    mnths = _cut_vec_month(dates, is_axis=is_axis, drop="none")
    all_levels = [f"{m} {y}" for y in yrs.categories for m in mnths.categories]
    vals = [
        f"{m} {y}" if (pd.notna(m) and pd.notna(y)) else np.nan
        for m, y in zip(mnths, yrs)
    ]
    lvls = _filter_chronological_levels(all_levels, vals, drop)
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_quarter(dates: pd.Series, drop: str, is_axis: bool) -> pd.Categorical:
    q = _to_datetime_series(dates).dt.quarter
    valid = q.dropna().astype(int)
    if drop == "none":
        q_lvls = [1, 2, 3, 4]
    elif drop == "outside":
        q_lvls = list(range(int(valid.min()), int(valid.max()) + 1)) if len(valid) else []
    else:
        q_lvls = sorted(valid.unique().tolist())
    prefix = "Q" if is_axis else "Quarter "
    lvls = [f"{prefix}{i}" for i in q_lvls]
    vals = q.map(lambda v: f"{prefix}{int(v)}" if pd.notna(v) else np.nan)
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_quarteryear(dates: pd.Series, drop: str, is_axis: bool) -> pd.Categorical:
    quarters = _cut_vec_quarter(dates, drop="none", is_axis=is_axis)
    years = _cut_vec_year(dates, drop="none")
    all_levels = [f"{q} {y}" for y in years.categories for q in quarters.categories]
    vals = [
        f"{q} {y}" if (pd.notna(q) and pd.notna(y)) else np.nan
        for q, y in zip(quarters, years)
    ]
    lvls = _filter_chronological_levels(all_levels, vals, drop)
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _season_names(hemisphere: str, is_axis: bool) -> dict[str, str]:
    sep = "\n" if is_axis else " "
    letters = [m[0] for m in _MONTH_NAMES_FULL]

    def mk(name: str, ids_1based: tuple[int, int, int]) -> str:
        return f"{name}{sep}({''.join(letters[i - 1] for i in ids_1based)})"

    if hemisphere == "northern":
        return {
            "spring": mk("spring", (3, 4, 5)),
            "summer": mk("summer", (6, 7, 8)),
            "autumn": mk("autumn", (9, 10, 11)),
            "winter": mk("winter", (12, 1, 2)),
        }
    return {
        "spring": mk("spring", (9, 10, 11)),
        "summer": mk("summer", (12, 1, 2)),
        "autumn": mk("autumn", (3, 4, 5)),
        "winter": mk("winter", (6, 7, 8)),
    }


def _cut_vec_season(
    dates: pd.Series,
    hemisphere: str,
    is_axis: bool,
    drop: str,
    start_season: str = "spring",
) -> pd.Categorical:
    if hemisphere not in ("northern", "southern"):
        raise ValueError(f"`hemisphere` must be 'northern' or 'southern', got {hemisphere!r}.")
    valid_seasons = ("spring", "summer", "autumn", "winter")
    if start_season not in valid_seasons:
        raise ValueError(f"`start_season` must be one of {valid_seasons}, got {start_season!r}.")

    smap = _season_names(hemisphere, is_axis)
    months = _to_datetime_series(dates).dt.month

    if hemisphere == "northern":
        month_to_key = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                        6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
    else:
        month_to_key = {12: "summer", 1: "summer", 2: "summer", 3: "autumn", 4: "autumn", 5: "autumn",
                        6: "winter", 7: "winter", 8: "winter", 9: "spring", 10: "spring", 11: "spring"}

    vals = months.map(lambda m: smap[month_to_key[int(m)]] if pd.notna(m) else np.nan)
    start_idx = valid_seasons.index(start_season)
    ordered_keys = [valid_seasons[(start_idx + i) % 4] for i in range(4)]
    lvls = [smap[k] for k in ordered_keys]

    if drop in ("default", "empty"):
        present = set(vals.dropna())
        lvls = [lv for lv in lvls if lv in present]
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_seasonyear(
    dates: pd.Series,
    hemisphere: str,
    is_axis: bool,
    drop: str,
) -> pd.Categorical:
    sep = "\n" if is_axis else "-"
    seasons = _cut_vec_season(dates, hemisphere=hemisphere, is_axis=True, drop="none")
    dt = _to_datetime_series(dates)
    years = dt.dt.year.copy()
    months = dt.dt.month
    years = years.where(months != 12, years + 1)

    smap = _season_names(hemisphere, is_axis=True)
    if hemisphere == "northern":
        season_order = [smap["winter"], smap["spring"], smap["summer"], smap["autumn"]]
    else:
        season_order = [smap["summer"], smap["autumn"], smap["winter"], smap["spring"]]

    valid_yrs = years.dropna().astype(int)
    yr_range = range(int(valid_yrs.min()), int(valid_yrs.max()) + 1)
    all_levels = [f"{s}{sep}{y}" for y in yr_range for s in season_order]
    vals = [
        f"{s}{sep}{int(y)}" if (pd.notna(s) and pd.notna(y)) else np.nan
        for s, y in zip(seasons, years)
    ]
    lvls = _filter_chronological_levels(all_levels, vals, drop)
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_wd(wd: pd.Series, drop: str, bins: int = 8) -> pd.Categorical:
    if bins not in _WD_LABELS:
        raise ValueError(f"`wd_res` must be one of {sorted(_WD_LABELS)}, got {bins!r}.")
    bin_width = 360.0 / bins
    half = bin_width / 2.0
    breaks = np.arange(half, 360.0 + half + 1e-9, bin_width)
    labels = _WD_LABELS[bins]
    lvls = ["N"] + [lbl for lbl in labels if lbl != "N"]

    cat = _r_cut(wd.to_numpy(dtype=np.float64), breaks=breaks, labels=labels, right=True, include_lowest=False)
    vals = pd.Series(cat.astype(object)).fillna("N").tolist()
    if drop == "empty":
        present = set(vals)
        lvls = [lv for lv in lvls if lv in present]
    return pd.Categorical(vals, categories=lvls, ordered=True)


def _cut_vec_dst(dates: pd.Series, local_tz: str | None, drop: str) -> pd.Categorical:
    if local_tz is None:
        warnings.warn("missing time zone, assuming Europe/London", UserWarning, stacklevel=3)
        local_tz = "Europe/London"

    dt = _to_datetime_series(dates)
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("UTC")
    try:
        dt_local = dt.dt.tz_convert(local_tz)
    except Exception as exc:
        raise ValueError(f"Not possible to identify DST for `local_tz` {local_tz!r}.") from exc

    is_dst = dt_local.map(lambda ts: ts.dst().total_seconds() != 0 if pd.notna(ts) and ts.dst() is not None else False)
    vals = np.where(is_dst, "DST", "Non-DST")
    lvls = ["DST", "Non-DST"]
    if drop in ("default", "empty", "outside"):
        present = set(vals)
        lvls = [lv for lv in lvls if lv in present]
    return pd.Categorical(vals, categories=lvls, ordered=False)


def _cut_vec_daylight(
    dates: pd.Series,
    latitude: float,
    longitude: float,
    drop: str,
) -> pd.Categorical:
    """NOAA solar position algorithm matching ``cutData.R::cut_vec_daylight``."""
    dt = _to_datetime_series(dates)
    if len(dt) == 0:
        lvls = [] if drop in ("default", "empty", "outside") else ["daylight", "nighttime"]
        return pd.Categorical([], categories=lvls, ordered=False)

    first = dt.iloc[0]
    if getattr(first, "tzinfo", None) is not None and first.utcoffset() is not None:
        local_hour_offset = first.utcoffset().total_seconds() / 3600.0
    else:
        local_hour_offset = 0.0

    p_day = (dt.dt.hour * 3600.0 + dt.dt.minute * 60.0 + dt.dt.second) / 86400.0
    naive_day = dt.dt.tz_localize(None).dt.normalize() if dt.dt.tz is not None else dt.dt.normalize()
    epoch = pd.Timestamp("1970-01-01")
    days_since_epoch = (naive_day - epoch).dt.total_seconds() / 86400.0

    julian_day = days_since_epoch + 2440587.5 + p_day - (local_hour_offset / 24.0)
    julian_century = (julian_day - 2451545.0) / 36525.0

    deg2rad = math.pi / 180.0
    rad2deg = 180.0 / math.pi

    geom_mean_long = (280.46646 + julian_century * (36000.76983 + julian_century * 0.0003032)) % 360.0
    geom_mean_anom = 357.52911 + julian_century * (35999.05029 - 0.0001537 * julian_century)
    eccent = 0.016708634 - julian_century * (0.000042037 + 0.0001537 * julian_century)

    gma_rad = geom_mean_anom * deg2rad
    sun_eq_ctr = (
        np.sin(gma_rad) * (1.914602 - julian_century * (0.004817 + 0.000014 * julian_century))
        + np.sin(2.0 * gma_rad) * (0.019993 - 0.000101 * julian_century)
        + np.sin(3.0 * gma_rad) * 0.000289
    )
    sun_true_long = sun_eq_ctr + geom_mean_long
    sun_app_long = sun_true_long - 0.00569 - 0.00478 * np.sin((125.04 - 1934.136 * julian_century) * deg2rad)

    mean_obliq = 23.0 + (26.0 + (21.448 - julian_century * (46.815 + julian_century * (0.00059 - julian_century * 0.001813))) / 60.0) / 60.0
    obliq_corr = mean_obliq + 0.00256 * np.cos((125.04 - 1934.136 * julian_century) * deg2rad)
    sun_declin = np.arcsin(np.sin(obliq_corr * deg2rad) * np.sin(sun_app_long * deg2rad)) * rad2deg

    vary = np.tan((obliq_corr / 2.0) * deg2rad) ** 2
    gml_rad = geom_mean_long * deg2rad
    eq_of_time = 4.0 * rad2deg * (
        vary * np.sin(2.0 * gml_rad)
        - 2.0 * eccent * np.sin(gma_rad)
        + 4.0 * eccent * vary * np.sin(gma_rad) * np.cos(2.0 * gml_rad)
        - 0.5 * vary * vary * np.sin(4.0 * gml_rad)
        - 1.25 * eccent * eccent * np.sin(2.0 * gma_rad)
    )

    lat_rad = latitude * deg2rad
    decl_rad = sun_declin * deg2rad
    cos_ha = math.cos(90.833 * deg2rad) / (math.cos(lat_rad) * np.cos(decl_rad)) - math.tan(lat_rad) * np.tan(decl_rad)
    cos_ha = np.clip(cos_ha, -1.0, 1.0)
    ha_sunrise = np.arccos(cos_ha) * rad2deg

    solar_noon = (720.0 - 4.0 * longitude - eq_of_time + local_hour_offset * 60.0) / 1440.0
    sunrise_lst = solar_noon - ha_sunrise * 4.0 / 1440.0
    sunset_lst = solar_noon + ha_sunrise * 4.0 / 1440.0
    sunlight_mins = 8.0 * ha_sunrise

    is_daylight = np.where(
        sunlight_mins == 0.0,
        False,
        np.where(
            sunlight_mins == 1440.0,
            True,
            np.where(
                sunrise_lst < sunset_lst,
                (p_day < sunset_lst) & (p_day > sunrise_lst),
                ~((p_day <= sunrise_lst) & (p_day >= sunset_lst)),
            ),
        ),
    )

    vals = pd.Series(
        np.where(is_daylight, "daylight", "nighttime"),
        index=dt.index,
        dtype=object,
    )
    vals[dt.isna()] = np.nan
    lvls = ["daylight", "nighttime"]
    if drop in ("default", "empty", "outside"):
        present = set(vals.dropna())
        lvls = [lv for lv in lvls if lv in present]
    return pd.Categorical(vals, categories=lvls, ordered=False)


def cutData(
    x: pd.DataFrame,
    type: str | Sequence[str] | None = None,
    names: str | Sequence[str] | None = None,
    suffix: str | None = None,
    hemisphere: str = "northern",
    n_levels: int = 4,
    wd_res: int = 8,
    start_day: int = 1,
    start_season: str = "spring",
    is_axis: bool = False,
    local_tz: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    drop: str = "default",
    **kwargs: Any,
) -> pd.DataFrame:
    """Port of ``openair::cutData`` — split/condition data by date, wind sector, or quantile."""
    if drop not in _VALID_DROPS:
        raise ValueError(f"`drop` must be one of {_VALID_DROPS}, got {drop!r}.")

    df = x.copy()
    if type is None:
        return df

    type_list = [type] if isinstance(type, str) else list(type)
    if not type_list:
        return df

    names_list: list[str] | None = None
    if names is not None:
        names_list = [names] if isinstance(names, str) else list(names)
        if len(names_list) != len(type_list):
            raise ValueError(
                f"Length of `names` ({len(names_list)}) not equal to length of `type` ({len(type_list)})."
            )

    if "daylight" in type_list and (latitude is None or longitude is None):
        lat_val = 51.0 if latitude is None else float(latitude)
        lon_val = -0.5 if longitude is None else float(longitude)
        warnings.warn(
            f"`type` 'daylight' used without setting `latitude` and/or `longitude`. "
            f"Using latitude={lat_val} and longitude={lon_val}.",
            UserWarning,
            stacklevel=2,
        )
    else:
        lat_val = 51.0 if latitude is None else float(latitude)
        lon_val = -0.5 if longitude is None else float(longitude)

    conds = ("default", "wd", *date_types)

    for idx, t in enumerate(type_list):
        if names_list is not None:
            col_name = names_list[idx]
        else:
            col_name = t
            if suffix is not None:
                while col_name in df.columns:
                    col_name = f"{col_name}{suffix}"

        if t in conds and t in df.columns and isinstance(df[t].dtype, pd.CategoricalDtype):
            df[col_name] = df[t].cat.remove_unused_categories()
            continue

        if t not in conds:
            if t not in df.columns:
                raise ValueError(
                    f"`type` {t!r} is neither a built-in option, nor a column in `x`."
                )
            df = _drop_na_by_type(df, t)
            if pd.api.types.is_numeric_dtype(df[t]) and not pd.api.types.is_bool_dtype(df[t]):
                df[col_name] = _cut_vec_numeric(df[t], col_name=t, n_levels=n_levels, is_axis=is_axis)
            elif isinstance(df[t].dtype, pd.CategoricalDtype):
                df[col_name] = df[t].cat.remove_unused_categories()
            else:
                cats = sorted(df[t].dropna().astype(str).unique().tolist())
                df[col_name] = pd.Categorical(df[t].astype(str), categories=cats, ordered=False)
            continue

        if t == "default":
            if "date" in df.columns:
                dt = _to_datetime_series(df["date"])
                lbl = f"{dt.min().strftime('%d %B %Y')} to {dt.max().strftime('%d %B %Y')}"
                df[col_name] = pd.Categorical([lbl] * len(df), categories=[lbl], ordered=False)
                df = df.sort_values("date", kind="mergesort")
            else:
                df[col_name] = pd.Categorical(["all data"] * len(df), categories=["all data"], ordered=False)
        elif t == "year":
            df[col_name] = _cut_vec_year(df["date"], drop=drop)
        elif t == "hour":
            df[col_name] = _cut_vec_hour(df["date"], drop=drop)
        elif t == "month":
            df[col_name] = _cut_vec_month(df["date"], is_axis=is_axis, drop=drop)
        elif t in ("monthyear", "yearmonth"):
            df[col_name] = _cut_vec_monthyear(df["date"], is_axis=is_axis, drop=drop)
        elif t == "week":
            df[col_name] = _cut_vec_week(df["date"], drop=drop)
        elif t == "quarter":
            df[col_name] = _cut_vec_quarter(df["date"], drop=drop, is_axis=is_axis)
        elif t in ("quarteryear", "yearquarter"):
            df[col_name] = _cut_vec_quarteryear(df["date"], drop=drop, is_axis=is_axis)
        elif t == "season":
            df[col_name] = _cut_vec_season(
                df["date"], hemisphere=hemisphere, is_axis=is_axis, drop=drop, start_season=start_season
            )
        elif t in ("seasonyear", "yearseason"):
            df[col_name] = _cut_vec_seasonyear(df["date"], hemisphere=hemisphere, is_axis=is_axis, drop=drop)
        elif t == "weekend":
            df[col_name] = _cut_vec_weekend(df["date"], drop=drop)
        elif t == "weekday":
            df[col_name] = _cut_vec_weekday(df["date"], is_axis=is_axis, start_day=start_day, drop=drop)
        elif t == "wd":
            df = _drop_na_by_type(df, "wd")
            df[col_name] = _cut_vec_wd(df["wd"], drop=drop, bins=wd_res)
        elif t in ("dst", "bstgmt", "gmtbst"):
            df[col_name] = _cut_vec_dst(df["date"], local_tz=local_tz, drop=drop)
        elif t == "daylight":
            df[col_name] = _cut_vec_daylight(df["date"], latitude=lat_val, longitude=lon_val, drop=drop)

    return df.reset_index(drop=True)
