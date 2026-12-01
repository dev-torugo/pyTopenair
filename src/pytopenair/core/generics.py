"""Core ``OpenairResult`` container and S3-equivalent generic helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
import warnings

import matplotlib.figure
import pandas as pd


@dataclass
class OpenairResult:
    """Container mirroring R's ``openair`` S3 object (``plot``, ``data``, ``call``)."""

    plot: Any
    data: Any
    call: str = ""
    main_plot: Any = None
    clust: Any = None
    clust_stats: Any = None
    fit: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        if key == "plot":
            return self.plot
        if key == "data":
            return self.data
        if key == "call":
            return self.call
        if key == "main.plot":
            return self.main_plot
        if key == "clust":
            return self.clust
        if key == "clust_stats":
            return self.clust_stats
        if key == "fit":
            return self.fit
        if key in self.extra:
            return self.extra[key]
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return key in {"plot", "data", "call", "main.plot", "clust", "clust_stats", "fit"} or key in self.extra

    @property
    def subsets(self) -> list[str] | None:
        if isinstance(self.data, dict) and "subsets" in self.data:
            return list(self.data["subsets"])
        return None

    def _apply(self, fn: Callable[[pd.DataFrame], Any], subset: str | list[str] | None = "all") -> Any:
        sub_names = self.subsets
        if sub_names is None:
            if isinstance(self.data, pd.DataFrame):
                return fn(self.data)
            return self.data

        if subset is None or subset == "all" or (isinstance(subset, (list, tuple)) and "all" in subset):
            chosen = sub_names
        else:
            req = [subset] if isinstance(subset, str) else list(subset)
            chosen = [s for s in req if s in sub_names]
            if not chosen:
                raise ValueError(f"Requested subset(s) not found. Available: {sub_names}")
            missing = [s for s in req if s not in chosen]
            if missing:
                warnings.warn(f"Some requested subsets not found and ignored: {missing}", UserWarning, stacklevel=2)

        return {s: fn(self.data[s]) for s in chosen}

    def summary(self, subset: str | list[str] | None = "all") -> Any:
        return self._apply(lambda df: df.describe(include="all"), subset=subset)

    def head(self, n: int = 6, subset: str | list[str] | None = "all") -> Any:
        return self._apply(lambda df: df.head(n), subset=subset)

    def tail(self, n: int = 6, subset: str | list[str] | None = "all") -> Any:
        return self._apply(lambda df: df.tail(n), subset=subset)

    def as_dataframe(self, subset: str | None = None) -> pd.DataFrame:
        sub_names = self.subsets
        if sub_names is None:
            if subset is not None:
                warnings.warn("subset option ignored; object has no data subsets.", UserWarning, stacklevel=2)
            return self.data
        if subset is None or subset not in sub_names:
            raise ValueError(f"This object contains multiple subsets. Choose one of: {sub_names}")
        return self.data[subset]

    def get_plot(self, subset: str | None = "all") -> Any:
        if isinstance(self.plot, dict) and "subsets" in self.plot:
            sub_names = self.plot["subsets"]
            if subset is None or subset == "all":
                return self.main_plot if self.main_plot is not None else self.plot
            if subset not in sub_names:
                raise ValueError(f"Requested subset {subset!r} not found. Available: {sub_names}")
            return self.plot[subset]
        return self.plot

    def save(self, filename: str, subset: str | None = "all", **kwargs: Any) -> str:
        fig = self.get_plot(subset=subset)
        if isinstance(fig, matplotlib.figure.Figure):
            fig.savefig(filename, **kwargs)
            return filename
        raise TypeError("Underlying plot object is not a Matplotlib Figure.")

    def show(self, subset: str | None = "all") -> None:
        import matplotlib.pyplot as plt

        fig = self.get_plot(subset=subset)
        if isinstance(fig, matplotlib.figure.Figure):
            fig.show()
        else:
            plt.show()

    def close(self) -> None:
        import matplotlib.pyplot as plt

        if isinstance(self.plot, matplotlib.figure.Figure):
            plt.close(self.plot)
        elif isinstance(self.plot, dict):
            for v in self.plot.values():
                if isinstance(v, matplotlib.figure.Figure):
                    plt.close(v)
        if isinstance(self.main_plot, matplotlib.figure.Figure):
            plt.close(self.main_plot)

    @property
    def plot_kind(self) -> str:
        """Infer the originating openair function name from ``call``."""
        raw = (self.call or "").strip()
        return raw.split("(")[0].strip() if raw else ""

    def to_plotly(self, **kwargs: Any) -> Any:
        """Convert this result into an interactive Plotly Figure."""
        from pytopenair.interactive.plotly_backend import to_plotly

        return to_plotly(self, **kwargs)

    def to_map(self, **kwargs: Any) -> Any:
        """Convert trajectory/spatial results into an interactive Folium/PyDeck map."""
        from pytopenair.interactive.geo_maps import to_map

        return to_map(self, **kwargs)

    def to_html(self, filename: str | None = None, **kwargs: Any) -> str:
        """Render an interactive HTML representation (Plotly) and optionally save to disk."""
        fig = self.to_plotly(**kwargs)
        html = fig.to_html(full_html=True, include_plotlyjs="cdn")
        if filename is not None:
            from pathlib import Path

            Path(filename).write_text(html, encoding="utf-8")
        return html

    def explore(self, **kwargs: Any) -> Any:
        """Launch or return an interactive explorer for the underlying data."""
        from pytopenair.interactive.explorer import explore

        data = self.as_dataframe(subset=self.subsets[0]) if self.subsets else self.data
        return explore(data, **kwargs)

    def __repr__(self) -> str:
        sub_names = self.subsets
        if sub_names is None:
            shape = getattr(self.data, "shape", None)
            data_desc = f"DataFrame{shape}" if shape is not None else type(self.data).__name__
        else:
            data_desc = f"subsets={sub_names}"
        return f"OpenairResult(call={self.call!r}, data={data_desc})"


def is_openair(x: Any, full_test: bool = True) -> bool:
    if not isinstance(x, OpenairResult):
        return False
    if full_test:
        return hasattr(x, "plot") and hasattr(x, "data") and hasattr(x, "call")
    return True


def results(obj: Any, subset: str | list[str] | None = "all", silent: bool = False) -> Any:
    """Extract the underlying DataFrame(s) from an ``OpenairResult`` object."""
    if not is_openair(obj):
        return obj

    sub_names = obj.subsets
    if sub_names is None:
        if subset is not None and subset != "all":
            warnings.warn("subset option ignored; object has no data subsets.", UserWarning, stacklevel=2)
        return obj.data

    if subset is None or subset == "all" or (isinstance(subset, (list, tuple)) and "all" in subset):
        return {k: v for k, v in obj.data.items() if k != "subsets"}

    req = [subset] if isinstance(subset, str) else list(subset)
    chosen = [s for s in req if s in sub_names]
    if not chosen:
        raise ValueError(f"Requested subset not found. Available: {sub_names}")
    missing = [s for s in req if s not in chosen]
    if not silent and missing:
        warnings.warn(f"Some requested subsets not found and ignored: {missing}", UserWarning, stacklevel=2)

    if len(chosen) == 1:
        return obj.data[chosen[0]]
    return {k: obj.data[k] for k in chosen}
