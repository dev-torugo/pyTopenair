"""Import pre-calculated HYSPLIT 96-hour back trajectories."""

from __future__ import annotations

import os
from typing import Any, Sequence
import warnings

import pandas as pd

from pytopenair.importers import _utils
from pytopenair.importers._r_io import read_rdata_bytes
from pytopenair.importers._utils import as_list


def _extract_traj(obj: Any) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        if "traj" in obj:
            return obj["traj"]
        return next(iter(obj.values()))
    raise ValueError("Unexpected trajectory payload.")


def importTraj(
    site: str | Sequence[str] = "london",
    year: int | Sequence[int] = 2009,
    local: str | os.PathLike[str] | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Import pre-calculated NOAA HYSPLIT 96-hour back trajectories."""
    sites = as_list(site)
    if len(sites) != 1:
        raise ValueError("Only one site can be imported at a time.")
    site_code = str(sites[0]).lower()
    years = [int(y) for y in as_list(year)]
    files = [f"{site_code}{y}" for y in years]

    local_str = None if local is None or (isinstance(local, float) and pd.isna(local)) else os.fspath(local)

    parts: list[pd.DataFrame] = []
    for fname in files:
        try:
            if local_str is None:
                url = f"https://aq-data.ricardo-aea.com/trajectories/{fname}.RData"
                raw_obj = _utils.read_remote_file(url)
                if raw_obj is None:
                    raise FileNotFoundError(url)
                df = _extract_traj(raw_obj)
            else:
                path = (
                    f"{local_str}{fname}.RData"
                    if local_str.endswith(("/", "\\"))
                    else os.path.join(local_str, f"{fname}.RData")
                )
                with open(path, "rb") as fh:
                    env = read_rdata_bytes(fh.read())
                df = _extract_traj(env)
            parts.append(df.copy())
        except Exception:
            warnings.warn(f"{fname} does not exist - ignoring that one.", UserWarning, stacklevel=2)

    if not parts:
        return pd.DataFrame()

    thedata = pd.concat(parts, ignore_index=True)
    thedata.columns = [c.lower() for c in thedata.columns]
    return thedata
