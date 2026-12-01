"""Port of ``openair/R/calcPercentile.R`` — time-aggregated pollutant percentiles."""

from __future__ import annotations

from functools import reduce
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pytopenair.core.utilities import check_numeric, normalise_type
from pytopenair.utils.time_average import timeAverage


def _format_percentile_name(prefix: str, p: float) -> str:
    p_str = str(int(p)) if float(p).is_integer() else str(p)
    return f"{prefix}{p_str}"


def calcPercentile(
    mydata: pd.DataFrame,
    pollutant: str = "o3",
    avg_time: str = "month",
    percentile: float | Sequence[float] = 50,
    type: str | Sequence[str] | None = None,
    data_thresh: float = 0.0,
    start_date: Any = None,
    end_date: Any = None,
    prefix: str = "percentile.",
    **kwargs: Any,
) -> pd.DataFrame:
    """Port of ``openair::calcPercentile`` — calculate multiple percentile time series."""
    norm_type = normalise_type(type)
    df = check_numeric(mydata, vars_=[pollutant])
    keep_cols = list(dict.fromkeys(["date", pollutant, *[t for t in (norm_type or []) if t in df.columns]]))
    df_sub = df[keep_cols]

    pct_list = (
        [float(percentile)]
        if isinstance(percentile, (int, float, np.number))
        else [float(p) for p in percentile]
    )

    frames: list[pd.DataFrame] = []
    for p in pct_list:
        agg = timeAverage(
            df_sub,
            avg_time=avg_time,
            statistic="percentile",
            percentile=p,
            type=norm_type,
            data_thresh=data_thresh,
            start_date=start_date,
            end_date=end_date,
            progress=False,
            **kwargs,
        )
        new_name = _format_percentile_name(prefix, p)
        agg = agg.rename(columns={pollutant: new_name})
        cols = ["date", *(norm_type or []), new_name]
        frames.append(agg[cols])

    by_cols = ["date", *(norm_type or [])]
    if len(frames) == 1:
        return frames[0].reset_index(drop=True)

    out = reduce(
        lambda left, right: pd.merge(left, right, on=by_cols, how="outer", sort=False),
        frames,
    )
    return out.reset_index(drop=True)
