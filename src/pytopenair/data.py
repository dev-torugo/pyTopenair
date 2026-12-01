"""Built-in example air quality dataset matching openair::mydata."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

_MYDATA_PATH = Path(__file__).resolve().parent / "_mydata.csv"


@lru_cache(maxsize=1)
def _load_mydata_cached() -> pd.DataFrame:
    df = pd.read_csv(_MYDATA_PATH, na_values=["NA", ""])
    df["date"] = pd.to_datetime(df["date"], format="mixed", utc=True).dt.tz_convert("GMT")
    for col in ["ws", "wd", "nox", "no2", "o3", "pm10", "so2", "co", "pm25"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def load_mydata() -> pd.DataFrame:
    """Return a fresh copy of the built-in ``mydata`` DataFrame (1998-2005 London Marylebone Road)."""
    return _load_mydata_cached().copy(deep=True)


class _LazyMyData:
    """Proxy exposing ``mydata`` as a DataFrame-like attribute while returning copies safely."""

    def __getattr__(self, name: str):
        return getattr(_load_mydata_cached(), name)

    def __getitem__(self, key):
        return _load_mydata_cached()[key]

    def __len__(self) -> int:
        return len(_load_mydata_cached())

    def __repr__(self) -> str:
        return repr(_load_mydata_cached())

    def copy(self, deep: bool = True) -> pd.DataFrame:
        return _load_mydata_cached().copy(deep=deep)


mydata = _load_mydata_cached()
