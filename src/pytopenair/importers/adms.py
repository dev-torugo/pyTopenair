"""CERC Atmospheric Dispersion Modelling System (ADMS) data import function."""

from __future__ import annotations

import os
import re
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd

_R_RESERVED = {
    "if", "else", "repeat", "while", "function", "for", "in", "next", "break",
    "TRUE", "FALSE", "NULL", "Inf", "NaN", "NA", "NA_integer_", "NA_real_",
    "NA_complex_", "NA_character_",
}


def _r_make_name(s: str) -> str:
    s = str(s)
    if s == "":
        return "X"
    out = re.sub(r"[^A-Za-z0-9._]", ".", s)
    if out in _R_RESERVED or re.fullmatch(r"\.\.\d+|\.\.\.", out):
        return out + "."
    if re.match(r"^[0-9]|^\.[0-9]", out):
        return "X" + out
    return out


def r_make_names(names: Sequence[str], unique: bool = False) -> list[str]:
    """Replicate R's ``base::make.names(names, unique = unique)``."""
    out = [_r_make_name(n) for n in names]
    if not unique:
        return out
    seen: set[str] = set()
    res: list[str] = []
    for name in out:
        candidate = name
        if candidate in seen:
            idx = 1
            while f"{name}.{idx}" in seen:
                idx += 1
            candidate = f"{name}.{idx}"
        seen.add(candidate)
        res.append(candidate)
    return res


_EXACT_SIMPLIFY_RULES: tuple[tuple[str, str], ...] = (
    ("1/LMO", "RECIP.LMO"),
    ("1/MONIN-OBUKHOV LENGTH", "RECIP.LMO"),
    ("ALBEDO(D)", "ALBEDO.DISP"),
    ("ALBEDO (D)", "ALBEDO.DISP"),
    ("ALBEDO(DISP)", "ALBEDO.DISP"),
    ("ALBEDO (DISP)", "ALBEDO.DISP"),
    ("ALBEDO (DISPERSION AREA)", "ALBEDO.DISP"),
    ("ALBEDO(M)", "ALBEDO.MET"),
    ("ALBEDO (M)", "ALBEDO.MET"),
    ("ALBEDO(MET)", "ALBEDO.MET"),
    ("ALBEDO (MET)", "ALBEDO.MET"),
    ("ALBEDO (MET SITE)", "ALBEDO.MET"),
    ("ALPHA(D)", "ALPHA.DISP"),
    ("ALPHA (D)", "ALPHA.DISP"),
    ("ALPHA(DISP)", "ALPHA.DISP"),
    ("ALPHA (DISP)", "ALPHA.DISP"),
    ("ALPHA(M)", "ALPHA.MET"),
    ("ALPHA (M)", "ALPHA.MET"),
    ("ALPHA(MET)", "ALPHA.MET"),
    ("ALPHA (MET)", "ALPHA.MET"),
    ("BL DEPTH", "H"),
    ("BOUNDARY LAYER DEPTH", "H"),
    ("BUOYANCY FREQUENCY ABOVE BOUNDARY LAYER", "NU"),
    ("CLOUD", "CL"),
    ("CLOUD AMOUNT (OKTAS)", "CL"),
    ("Conc|ppb|NAME|SOURCES|-| RESOLUTION", "NAME.SOURCES.RESOLUTION"),
    ("Conc|ppm|NAME|SOURCES|-| RESOLUTION", "NAME.SOURCES.RESOLUTION"),
    ("Conc|ug/m3|NAME|SOURCES|-| RESOLUTION", "NAME.SOURCES.RESOLUTION"),
    ("NAME.All.sources.1hr", "NAME"),
    ("NAME.All.sources.RESOLUTION", "NAME.RESOLUTION"),
    ("NAME.SOURCE.1hr", "NAME.SOURCE"),
)

_EXACT_SIMPLIFY_RULES_POST: tuple[tuple[str, str], ...] = (
    ("D(RELATIVE HUMIDITY)/DZ ABOVE BOUNDARY LAYER (PERCENT/M)", "DRHDZU"),
    ("DELTAPHI", "DELTA.WD"),
    ("DELTAT", "DELTA.T"),
    ("DELTA T", "DELTA.T"),
    ("DELTATHETA", "DELTA.THETA"),
    ("DELTA THETA", "DELTA.THETA"),
    ("DIRN CHANGE", "DELTA.WD"),
    ("DRH/DZ", "DRHDZU"),
    ("GEOSTROPHIC MINUS SURFACE WIND DIRECTION (DEGREES)", "DELTA.WD"),
    ("HEAT FLUX", "FTHETA0"),
    ("INCOMING SOLAR RADIATION", "K"),
    ("LATENT HEAT FLUX", "LAMBDAE"),
    ("LAT HT FLUX", "LAMBDAE"),
    ("MODIFIED PRIESTLEY-TAYLOR PARAMETER (DISPERSION AREA)", "ALPHA.DISP"),
    ("MODIFIED PRIESTLEY-TAYLOR PARAMETER (MET SITE)", "ALPHA.MET"),
    ("N ABOVE BL", "NU"),
    ("PHI", "WD"),
    ("PHI0", "WD.0"),
    ("PHIG", "WD.G"),
    ("PHISEC", "WD.SEC"),
    ("PRECIP", "P"),
    ("PRECIPITATION RATE (MM/HOUR)", "P"),
    ("R", "ALBEDO.MET"),
    ("RECIPLMO", "RECIP.LMO"),
    ("RELATIVE HUMIDITY ABOVE BOUNDARY LAYER (PERCENT)", "RHU"),
    ("RH ABOVE BL", "RHU"),
    ("RHUM", "RHU"),
    ("ROUGHNESS LENGTH (DISPERSION AREA)", "Z0.DISP"),
    ("ROUGHNESS LENGTH (MET SITE)", "Z0.MET"),
    ("S HUMIDITY", "SHU"),
    ("SEA SURFACE TEMPERATURE (C)", "TSEA"),
    ("SEA TEMP", "TSEA"),
    ("SENSIBLE HEAT FLUX", "FTHETA0"),
    ("SIGMATHETA", "SIGMA.THETA"),
    ("SIGMA THETA", "SIGMA.THETA"),
    ("SIGMA THETA (DEGREES)", "SIGMA.THETA"),
    ("SOLAR RAD", "K"),
    ("SPECIFIC HUMIDITY", "SHU"),
    ("T0C", "TEMP"),
    ("TEMPERATURE", "TEMP"),
    ("TEMPERATURE (C)", "TEMP"),
    ("TEMPERATURE JUMP ACROSS BOUNDARY LAYER TOP", "DELTA.THETA"),
    ("TEMPERATURE OVER LAND MINUS SEA SURFACE TEMPERATURE", "DELTA.T"),
    ("Time(s)", "Time"),
    ("U", "WS"),
    ("UG", "WS.G"),
    ("UGSTAR", "WS.GSTAR"),
    ("USTAR", "WS.STAR"),
    ("WIND DIRN", "WD"),
    ("WIND DIRECTION (DEGREES)", "WD"),
    ("WIND HEIGHT", "WIND.HEIGHT"),
    ("WIND MEASUREMENT HEIGHT", "WIND.HEIGHT"),
    ("WIND SPEED", "WS"),
    ("X(m)", "X"),
    ("Y(m)", "Y"),
    ("Z(m)", "Z"),
    ("Z0(D)", "Z0.DISP"),
    ("Z0 (D)", "Z0.DISP"),
    ("Z0(DISP)", "Z0.DISP"),
    ("Z0 (DISP)", "Z0.DISP"),
    ("Z0(M)", "Z0.MET"),
    ("Z0 (M)", "Z0.MET"),
    ("Z0(MET)", "Z0.MET"),
    ("Z0 (MET)", "Z0.MET"),
)


def simplify_names_adms(names: Sequence[str] | str | None = None) -> list[str] | pd.DataFrame:
    """Simplify ADMS variable names to openair conventions (or return lookup table if ``None``)."""
    if names is None:
        rows = [
            {
                "adms.input": y,
                "r.handling": _r_make_name(y),
                "simplify.names": z,
            }
            for y, z in (*_EXACT_SIMPLIFY_RULES, *_EXACT_SIMPLIFY_RULES_POST)
        ]
        return pd.DataFrame(rows)

    single = isinstance(names, str)
    items = r_make_names([names] if single else list(names))

    def _apply_exact(vals: list[str], rules: tuple[tuple[str, str], ...]) -> list[str]:
        lookup = {_r_make_name(k): v for k, v in rules}
        return [lookup.get(x, x) for x in vals]

    items = _apply_exact(items, _EXACT_SIMPLIFY_RULES)

    partial_patterns = (
        (_r_make_name("Conc|ppb|"), ""),
        (_r_make_name("Conc|ppm|"), ""),
        (_r_make_name("Conc|.g/m.|"), ""),
        (r"\.\.\.\.", "."),
        (r"\.\.\.", "."),
        (r"\.All\.sources", ""),
        (r"\.1hr", ""),
    )
    for pat, repl in partial_patterns:
        items = [re.sub(pat, repl, x) for x in items]

    items = _apply_exact(items, _EXACT_SIMPLIFY_RULES_POST)
    return items[0] if single else items


def _parse_adms_dates(year: pd.Series, day: pd.Series, hour: pd.Series) -> pd.Series:
    def _fmt_part(s: pd.Series) -> pd.Series:
        num = pd.to_numeric(s, errors="coerce")
        return num.map(lambda v: "" if pd.isna(v) else str(int(v)))

    joined = _fmt_part(year) + "-" + _fmt_part(day) + "-" + _fmt_part(hour)
    dt = pd.to_datetime(joined, format="%Y-%j-%H", errors="coerce", utc=True)
    return dt.dt.tz_convert("GMT")


def _drop_bad_dates(df: pd.DataFrame) -> pd.DataFrame:
    bad = df["date"].isna()
    n_bad = int(bad.sum())
    if n_bad > 0:
        if n_bad == len(df):
            raise ValueError("Invalid date (and time) format requested.")
        df = df.loc[~bad].reset_index(drop=True)
        warnings.warn(f"Missing dates detected, removing {n_bad} line(s).", UserWarning, stacklevel=3)
    return df


def _replace_minus_999(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].replace(-999, np.nan).replace(-999.0, np.nan)
    return out


def _read_lines_trimmed(file: str | os.PathLike[str]) -> list[str]:
    with open(file, "r", encoding="utf-8", errors="replace") as fh:
        return [re.sub(r"\s+$", "", line) for line in fh]


def importADMS(
    file: str | os.PathLike[str] | None = None,
    file_type: str = "unknown",
    drop_case: bool = True,
    drop_input_dates: bool = True,
    keep_units: bool = True,
    simplify_names: bool = True,
    test_file_structure: bool = True,
    drop_delim: bool = True,
    add_prefixes: bool | str | Sequence[str] = True,
    names: Sequence[str] | str | None = None,
    all: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Import ADMS ``.bgd``, ``.met``, ``.mop``, or ``.pst`` files into a DataFrame."""
    if file == "simplify.names":
        return simplify_names_adms(names)  # type: ignore[return-value]

    if file is None:
        raise ValueError("`file` must be provided.")

    file_str = os.fspath(file)
    if file_type == "unknown":
        tail = file_str[-4:].lower()
        if tail.startswith("."):
            file_type = tail[1:]
        else:
            raise ValueError(
                "File extension not recognised. Try setting `file_type` to one of "
                "('bgd', 'mop', 'met', 'pst')."
            )
    else:
        file_type = file_type.lower()

    if file_type == "bgd":
        return _import_adms_bgd(
            file_str,
            drop_case=drop_case,
            drop_input_dates=drop_input_dates,
            keep_units=keep_units,
            simplify_names=simplify_names,
            test_file_structure=test_file_structure,
            **kwargs,
        )
    if file_type == "mop":
        return _import_adms_mop(
            file_str,
            drop_case=drop_case,
            drop_input_dates=drop_input_dates,
            simplify_names=simplify_names,
            test_file_structure=test_file_structure,
            drop_delim=drop_delim,
            add_prefixes=add_prefixes,
            all=all,
            **kwargs,
        )
    if file_type == "met":
        return _import_adms_met(
            file_str,
            drop_case=drop_case,
            drop_input_dates=drop_input_dates,
            simplify_names=simplify_names,
            test_file_structure=test_file_structure,
            **kwargs,
        )
    if file_type == "pst":
        return _import_adms_pst(
            file_str,
            drop_case=drop_case,
            drop_input_dates=drop_input_dates,
            keep_units=keep_units,
            simplify_names=simplify_names,
            test_file_structure=test_file_structure,
            **kwargs,
        )

    raise ValueError(
        "File extension not recognised. Try setting `file_type` to one of "
        "('bgd', 'mop', 'met', 'pst')."
    )


def _import_adms_bgd(
    file: str,
    drop_case: bool = True,
    drop_input_dates: bool = True,
    keep_units: bool = True,
    simplify_names: bool = True,
    test_file_structure: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    bgd = _read_lines_trimmed(file)
    loc_starts = [i for i, line in enumerate(bgd) if line.lower() == "backgroundversion2"]
    if test_file_structure and not loc_starts:
        raise ValueError("File not recognised as an ADMS .bgd structure.")
    if len(loc_starts) > 1:
        warnings.warn("Multiple possible variable starts, taking last.", UserWarning, stacklevel=3)
    loc_start = loc_starts[-1]

    try:
        no_var = int(float(bgd[loc_start + 1]))
    except (IndexError, ValueError) as exc:
        if test_file_structure:
            raise ValueError("File not recognised as an ADMS .bgd structure.") from exc
        no_var = 0

    variables = bgd[loc_start + 2 : loc_start + 2 + no_var]
    if simplify_names:
        variables = simplify_names_adms(variables)  # type: ignore[assignment]
    variables = [re.sub(r"^\.", "", v.replace("..", ".")) for v in variables]
    if drop_case:
        variables = [v.lower() for v in variables]

    units_starts = [i for i, line in enumerate(bgd) if line.startswith("UNITS:")]
    if not units_starts:
        warnings.warn("Data units not extracted from ADMS .bgd file.", UserWarning, stacklevel=3)
        units_str = "units: undefined"
    else:
        if len(units_starts) > 1:
            warnings.warn("Multiple possible unit starts, taking last.", UserWarning, stacklevel=3)
        u_start = units_starts[-1]
        units_list = bgd[u_start + 1 : u_start + 1 + no_var]
        units_str = f"units: {', '.join(units_list)}" if units_list else "units: undefined"

    data_starts = [i for i, line in enumerate(bgd) if line.startswith("DATA:")]
    if not data_starts:
        raise ValueError("Data start not located in ADMS .bgd file.")
    if len(data_starts) > 1:
        warnings.warn("Multiple possible data starts, taking last.", UserWarning, stacklevel=3)
    data_start = data_starts[-1]

    ans = pd.read_csv(
        file,
        header=None,
        skiprows=data_start + 1,
        na_values=["", "NA", "-999", "-999.0"],
        **kwargs,
    )
    ans = _replace_minus_999(ans)

    date = _parse_adms_dates(ans.iloc[:, 0], ans.iloc[:, 1], ans.iloc[:, 2])
    ans.insert(0, "date", date)

    if len(variables) != ans.shape[1] - 4:
        warnings.warn("Variable data mismatch, taking shortest.", UserWarning, stacklevel=3)
        n_keep = min(len(variables), ans.shape[1] - 4)
        variables = variables[:n_keep]
        ans = ans.iloc[:, : n_keep + 4]

    ans.columns = ["date", "bgd.year", "bgd.day", "bgd.hour", *variables]
    if drop_input_dates:
        ans = ans.iloc[:, [0, *range(4, ans.shape[1])]]
    if keep_units:
        ans.attrs["comment"] = [*ans.attrs.get("comment", []), units_str]

    return _drop_bad_dates(ans)


def _import_adms_met(
    file: str,
    drop_case: bool = True,
    drop_input_dates: bool = True,
    simplify_names: bool = True,
    test_file_structure: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    met_lines = _read_lines_trimmed(file)
    loc_starts = [i for i, line in enumerate(met_lines) if line == "VARIABLES:"]
    if test_file_structure and not loc_starts:
        raise ValueError("File not recognised as an ADMS .met structure.")
    if len(loc_starts) > 1:
        warnings.warn("Multiple possible variable starts, taking last.", UserWarning, stacklevel=3)
    loc_start = loc_starts[-1]

    try:
        no_var = int(float(met_lines[loc_start + 1]))
    except (IndexError, ValueError) as exc:
        if test_file_structure:
            raise ValueError("File not recognised as an ADMS .met structure.") from exc
        no_var = 0

    variables = met_lines[loc_start + 2 : loc_start + 2 + no_var]

    data_starts = [i for i, line in enumerate(met_lines) if line == "DATA:"]
    if test_file_structure and not data_starts:
        raise ValueError("File not recognised as an ADMS .met structure.")
    if len(data_starts) > 1:
        warnings.warn("Multiple possible data starts, taking last.", UserWarning, stacklevel=3)
    data_start = data_starts[-1]

    met = pd.read_csv(
        file,
        skiprows=data_start + 1,
        header=None,
        na_values=["-999", "-999.0"],
        **kwargs,
    )
    met = _replace_minus_999(met)

    if len(variables) != met.shape[1]:
        warnings.warn("Variable data mismatch, taking shortest.", UserWarning, stacklevel=3)
        n_keep = min(len(variables), met.shape[1])
        variables = variables[:n_keep]
        met = met.iloc[:, :n_keep]

    met.columns = r_make_names(variables, unique=True)

    def _pick_col(candidates: Sequence[str], label: str) -> pd.Series:
        matches = [c for c in candidates if c in met.columns]
        if not matches:
            raise ValueError(f"{label} not extracted.")
        return met[matches[0]]

    year = _pick_col(("YEAR",), "year")
    day = _pick_col(("DAY", "TDAY"), "day")
    hour = _pick_col(("HOUR", "THOUR"), "hour")

    met.insert(0, "date", _parse_adms_dates(year, day, hour))

    if drop_input_dates:
        drop_cols = {"YEAR", "TDAY", "THOUR", "DAY", "HOUR", "MONTH", "DAY.OF.MONTH"}
        met = met.loc[:, [c for c in met.columns if c not in drop_cols]]

    cols = list(met.columns)
    if simplify_names:
        cols = simplify_names_adms(cols)  # type: ignore[assignment]
    cols = [re.sub(r"^\.", "", c.replace("..", ".")) for c in cols]
    if drop_case:
        cols = [c.lower() for c in cols]
    met.columns = cols

    met = _replace_minus_999(met)
    return _drop_bad_dates(met)


def _import_adms_mop(
    file: str,
    drop_case: bool = True,
    drop_input_dates: bool = True,
    simplify_names: bool = True,
    test_file_structure: bool = True,
    drop_delim: bool = True,
    add_prefixes: bool | str | Sequence[str] = True,
    all: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    hdr_df = pd.read_csv(file, header=None, nrows=1, dtype=str, **kwargs)
    raw_names = [str(v) if pd.notna(v) else "" for v in hdr_df.iloc[0].tolist()]
    check_names = r_make_names(raw_names)
    check_names = [n[:-1] if n.endswith(".") else n for n in check_names]
    check_names = [n.replace("X1.LMO", "RECIP.LMO") for n in check_names]

    x1 = [i for i, n in enumerate(check_names) if n == "INPUT_DATA"]
    x2 = [i for i, n in enumerate(check_names) if n == "PROCESSED_DATA"]
    if test_file_structure and (not x1 or not x2):
        raise ValueError("File not recognised as an ADMS .mop structure.")

    ans = pd.read_csv(
        file,
        header=None,
        skiprows=1,
        na_values=["", "NA", "-999", "-999.0"],
        **kwargs,
    )
    ans = _replace_minus_999(ans)

    if ans.shape[1] > 0 and ans.iloc[:, -1].isna().all():
        ans = ans.iloc[:, :-1]

    if ans.shape[1] != len(check_names):
        warnings.warn("Unexpected name/data mismatch, handled pragmatically.", UserWarning, stacklevel=3)

    if simplify_names:
        check_names = simplify_names_adms(check_names)  # type: ignore[assignment]

    if isinstance(add_prefixes, bool):
        if add_prefixes and x2:
            for i in range(x2[0] + 1, len(check_names)):
                check_names[i] = f"PROCESS.{check_names[i]}"
    else:
        prefixes = [add_prefixes] if isinstance(add_prefixes, str) else list(add_prefixes)
        if len(prefixes) == 1 and x2:
            for i in range(x2[0] + 1, len(check_names)):
                check_names[i] = f"{prefixes[0]}.{check_names[i]}"
        elif len(prefixes) > 1 and x1 and x2:
            for i in range(x1[0] + 4, x2[0]):
                check_names[i] = f"{prefixes[0]}.{check_names[i]}"
            for i in range(x2[0] + 1, len(check_names)):
                check_names[i] = f"{prefixes[1]}.{check_names[i]}"
        else:
            warnings.warn("Unexpected `add_prefixes` option, treated as False.", UserWarning, stacklevel=3)

    ans.columns = r_make_names(check_names, unique=True)

    temp = simplify_names_adms("PHI") if simplify_names else "PHI"
    if not isinstance(add_prefixes, (bool, str)) and len(list(add_prefixes)) > 1:
        temp = f"{list(add_prefixes)[0]}.{temp}"
    if temp in ans.columns:
        ans.loc[ans[temp] == 0, temp] = 360

    ans.columns = [re.sub(r"^\.", "", c.replace("..", ".")) for c in ans.columns]

    date = _parse_adms_dates(ans["TYEAR"], ans["TDAY"], ans["THOUR"])
    if drop_input_dates:
        ans = ans.drop(columns=[c for c in ("TYEAR", "TDAY", "THOUR") if c in ans.columns])
    if drop_delim:
        ans = ans.drop(columns=[c for c in ("PROCESSED_DATA", "INPUT_DATA") if c in ans.columns])

    ans.insert(0, "date", date)
    if drop_case:
        ans.columns = [c.lower() for c in ans.columns]

    ans = _drop_bad_dates(ans)

    if "process.recip.lmo" in ans.columns and "process.h" in ans.columns:
        h_lmo = ans["process.recip.lmo"] * ans["process.h"]
        ans["H_LMO"] = h_lmo
        stab = np.where(
            h_lmo.isna(),
            None,
            np.where(h_lmo > 2, "Stable", np.where(h_lmo < -0.6, "Unstable", "Neutral")),
        )
        ans["stability"] = pd.Categorical(
            stab, categories=["Stable", "Neutral", "Unstable"], ordered=False
        )
    rename_map = {
        k: v
        for k, v in {
            "temp": "air_temp",
            "process.recip.lmo": "recip_lmo",
            "process.h": "H",
        }.items()
        if k in ans.columns
    }
    if rename_map:
        ans = ans.rename(columns=rename_map)

    if all:
        return ans

    keep = [
        c
        for c in ("date", "ws", "wd", "air_temp", "rhu", "cl", "H", "recip_lmo", "H_LMO", "stability")
        if c in ans.columns
    ]
    return ans[keep].reset_index(drop=True)


def _import_adms_pst(
    file: str,
    drop_case: bool = True,
    drop_input_dates: bool = True,
    keep_units: bool = True,
    simplify_names: bool = True,
    test_file_structure: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    hdr_df = pd.read_csv(file, header=None, nrows=1, dtype=str, **kwargs)
    raw_names = [
        str(v).strip() if pd.notna(v) else "" for v in hdr_df.iloc[0].tolist()
    ]
    check_names = r_make_names(raw_names)

    if test_file_structure:
        required = ["Hour", "Day", "Year", "Receptor.name"]
        found = [t for t in required if t in check_names]
        if found != required:
            raise ValueError("File not recognised as an ADMS .pst structure.")

    ans = pd.read_csv(
        file,
        header=None,
        skiprows=1,
        na_values=["", "NA", "-999", "-999.0"],
        **kwargs,
    )
    ans = _replace_minus_999(ans)

    if ans.shape[1] != len(check_names):
        warnings.warn("Unexpected name/data mismatch, handled pragmatically.", UserWarning, stacklevel=3)

    ans.columns = r_make_names(check_names, unique=True)

    date = _parse_adms_dates(ans["Year"], ans["Day"], ans["Hour"])
    if drop_input_dates:
        ans = ans.drop(columns=[c for c in ("Year", "Day", "Hour") if c in ans.columns])

    if "Time.s." in ans.columns and ans["Time.s."].isna().all():
        ans = ans.drop(columns=["Time.s."])

    # Recover units from column names before simplifying
    units: list[str | None] = [None] * ans.shape[1]
    for i, cname in enumerate(ans.columns):
        if re.search(r"\.s\.", cname):
            units[i] = "s"
        if re.search(r"^.\.m", cname):
            units[i] = "m"
        if re.search(r"\.ug\.m.", cname):
            units[i] = "ug/m3"
        if re.search(r"\.ppb", cname):
            units[i] = "ppb"
        if re.search(r"\.ppm", cname):
            units[i] = "ppm"

    if all(u is None for u in units):
        units_str = "units: unknown"
    else:
        units_str = f"units: {', '.join('NA' if u is None else u for u in units)}"

    if simplify_names:
        ans.columns = simplify_names_adms(list(ans.columns))  # type: ignore[assignment]

    ans.insert(0, "date", date)
    if drop_case:
        ans.columns = [c.lower() for c in ans.columns]

    if keep_units:
        ans.attrs["comment"] = [*ans.attrs.get("comment", []), units_str]

    ans = _drop_bad_dates(ans)
    ans.columns = [c.replace("..", "") for c in ans.columns]
    return ans
