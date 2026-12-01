"""1:1 Python port of ``openair/R/variationPlot.R`` and ``openair/R/timeVariation.R``."""

from __future__ import annotations

import math
from typing import Any, Sequence
import warnings

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

from pytopenair.core.generics import OpenairResult
from pytopenair.core.opts import quickText, resolve_colour_opts, resolve_windflow_opts
from pytopenair.core.themes import (
    ThemeConfig,
    _r_color_to_mpl,
    _style_strip_title,
    add_openair_legend,
    add_ref_lines,
    apply_openair_style,
    create_facet_figure,
    get_theme_cols,
    labs_openair,
    resolve_linetype,
    theme_openair,
    wind_facet_layout,
)
from pytopenair.core.utilities import (
    check_has_data,
    check_key_position,
    check_numeric,
    check_prep,
    check_type,
    date_types,
    normalise_type,
)
from pytopenair.utils.bin_data import bootMeanDF
from pytopenair.utils.cut_data import cutData

__all__ = ["variationPlot", "timeVariation"]


_LEGEND_LOC_MAP: dict[str, str] = {
    "right": "outside center right",
    "left": "outside center left",
    "top": "outside upper center",
    "bottom": "outside lower center",
}


class _Missing:
    def __init__(self, default: Any) -> None:
        self.default = default

    def __repr__(self) -> str:
        return repr(self.default)


def _is_missing(val: Any) -> bool:
    return isinstance(val, _Missing)


def _unwrap(val: Any) -> Any:
    return val.default if isinstance(val, _Missing) else val


def _as_str_list(val: str | Sequence[str]) -> list[str]:
    return [val] if isinstance(val, str) else list(val)


def _normalise_extra_keys(extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(extra)
    dot_map = {
        "wd.res": "wd_res",
        "n.levels": "n_levels",
        "local.tz": "local_tz",
        "start.day": "start_day",
        "start.season": "start_season",
        "strip.position": "strip_position",
        "month.last": "month_last",
    }
    for k_dot, k_under in dot_map.items():
        if k_dot in out and k_under not in out:
            out[k_under] = out.pop(k_dot)
    return out


def _extract_cut_kwargs(extra: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "hemisphere",
        "n_levels",
        "wd_res",
        "start_day",
        "start_season",
        "latitude",
        "longitude",
    )
    return {k: extra[k] for k in keys if k in extra}


def _r_shape_to_mpl(shape: Any) -> str:
    if isinstance(shape, str):
        return shape
    mapping = {
        0: "s",
        1: "o",
        2: "^",
        3: "+",
        4: "x",
        5: "D",
        6: "v",
        15: "s",
        16: "o",
        17: "^",
        18: "D",
        19: "o",
        20: ".",
    }
    return mapping.get(int(shape), "o")


def _recycle(val: Any, n: int, default: Any) -> list[Any]:
    v = default if val is None else val
    seq = [v] if isinstance(v, (str, bytes)) or not isinstance(v, Sequence) else list(v)
    if not seq:
        seq = [default]
    return [seq[i % len(seq)] for i in range(n)]


def _fmt_num(x: float) -> str:
    val = float(x)
    if math.isclose(val, round(val), abs_tol=1e-9):
        return str(int(round(val)))
    return f"{val:g}"


def _create_varplot_sub_text(statistic: str, conf_int: Sequence[float], ci: bool) -> str | None:
    if not ci:
        return None
    if statistic == "mean":
        ci_str = " and ".join(f"{_fmt_num(100.0 * q)}%" for q in conf_int)
        return f"mean and {ci_str} confidence interval in mean"
    if statistic == "median":
        pairs = " and ".join(f"{_fmt_num(100.0 * (1.0 - q))}/{_fmt_num(100.0 * q)}" for q in conf_int)
        return f"median and {pairs}th percentiles"
    return None


def _validate_varplot_inputs(
    group: str | None,
    pollutants: list[str],
    type_list: list[str] | None,
    statistic: str,
    difference: bool,
) -> None:
    check_type(type_list, max_types=2)

    if difference and "wd" in pollutants:
        raise ValueError("`difference` can't be used when `pollutant` includes 'wd'.")

    if group is not None and len(pollutants) > 1:
        raise ValueError(
            "Can only have one `pollutant` and one `group`, or several `pollutant`s and no `group`."
        )

    if type_list:
        dup_t = [t for t in type_list if t in pollutants]
        if dup_t:
            raise ValueError(f"`type` cannot be in `pollutant`. Problem variable: {dup_t}.")

    if group is not None and group in pollutants:
        raise ValueError(f"`group` cannot be in `pollutant`. Problem variable: {group!r}.")

    if statistic not in ("mean", "median"):
        raise ValueError(f"`statistic` must be 'mean' or 'median', got {statistic!r}.")


def _boot_mean_diff(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    x_name: str,
    y_name: str,
    conf_int: float = 0.95,
    B: int = 100,
    rng: np.random.Generator | None = None,
) -> list[dict[str, Any]]:
    """Bootstrap mean and CI for ``x``, ``y``, and ``y - x``."""
    x = x_vals[~np.isnan(x_vals)]
    y = y_vals[~np.isnan(y_vals)]
    mean_x = float(np.mean(x)) if len(x) > 0 else math.nan
    mean_y = float(np.mean(y)) if len(y) > 0 else math.nan
    mean_diff = mean_y - mean_x if (len(x) > 0 and len(y) > 0) else math.nan
    diff_name = f"{y_name} - {x_name}"

    if len(x) < 2 or len(y) < 2 or math.isnan(mean_diff):
        return [
            {"variable": x_name, "mid": mean_x, "min": math.nan, "max": math.nan},
            {"variable": y_name, "mid": mean_y, "min": math.nan, "max": math.nan},
            {"variable": diff_name, "mid": mean_diff, "min": math.nan, "max": math.nan},
        ]

    gen = rng if rng is not None else np.random.default_rng()
    b_int = max(1, int(B))
    boot_x = np.mean(gen.choice(x, size=(len(x), b_int), replace=True), axis=0)
    boot_y = np.mean(gen.choice(y, size=(len(y), b_int), replace=True), axis=0)
    probs = [(1.0 - conf_int) / 2.0, (1.0 + conf_int) / 2.0]
    q1 = np.quantile(boot_x, probs)
    q2 = np.quantile(boot_y, probs)
    qd = np.quantile(boot_y - boot_x, probs)

    return [
        {"variable": x_name, "mid": mean_x, "min": float(q1[0]), "max": float(q1[1])},
        {"variable": y_name, "mid": mean_y, "min": float(q2[0]), "max": float(q2[1])},
        {"variable": diff_name, "mid": mean_diff, "min": float(qd[0]), "max": float(qd[1])},
    ]


def _draw_windflow_arrows_var(
    ax: Axes,
    df: pd.DataFrame,
    x_positions: np.ndarray,
    y_vals: np.ndarray,
    windflow: dict[str, Any],
) -> None:
    if "ws" not in df.columns or "wd" not in df.columns:
        return
    ws = df["ws"].to_numpy(dtype=np.float64)
    wd = df["wd"].to_numpy(dtype=np.float64)
    mask = (~np.isnan(x_positions)) & (~np.isnan(y_vals)) & (~np.isnan(ws)) & (~np.isnan(wd)) & (ws > 0)
    lims = windflow.get("limits") or [None, None]
    if lims[0] is not None:
        mask &= ws >= float(lims[0])
    if lims[1] is not None:
        mask &= ws <= float(lims[1])
    if not mask.any():
        return

    xv = x_positions[mask]
    yv = y_vals[mask]
    wsv = ws[mask]
    wdv = wd[mask]

    max_ws = float(np.nanmax(wsv)) or 1.0
    xr = ax.get_xlim()
    yr = ax.get_ylim()
    dx_scale = (xr[1] - xr[0]) * 0.045
    dy_scale = (yr[1] - yr[0]) * 0.045
    rng = windflow.get("range") or [0.1, 1.0]
    r_lo, r_hi = float(rng[0]), float(rng[1])
    lens = r_lo + (wsv / max_ws) * (r_hi - r_lo)
    ang = np.deg2rad(-wdv - 90.0)

    col = _r_color_to_mpl(windflow.get("colour", "black"))
    lw = float(windflow.get("linewidth", 0.5))
    alpha = float(windflow.get("alpha", 1.0))

    for x0, y0, lval, a in zip(xv, yv, lens, ang):
        dx = lval * dx_scale * math.cos(a)
        dy = lval * dy_scale * math.sin(a)
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x0 + dx, y0 + dy),
                arrowstyle="-|>,head_length=3,head_width=2",
                color=col,
                linewidth=lw,
                alpha=alpha,
                zorder=6,
            )
        )


def _compute_variation_data(
    mydata: pd.DataFrame,
    pollutants: list[str],
    x: str,
    statistic: str,
    type_list: list[str] | None,
    group: str | None,
    normalise: bool,
    difference: bool,
    conf_int: list[float],
    B: int,
    local_tz: str | None,
    windflow: dict[str, Any],
    drop: str,
    cut_kwargs: dict[str, Any],
) -> tuple[pd.DataFrame, list[str], bool]:
    """Compute summarised variation data table matching ``variationPlot.R``."""
    vars_needed = list(dict.fromkeys([*pollutants, "date"]))
    if x not in date_types and x not in vars_needed:
        vars_needed.append(x)
    if type_list:
        for t in type_list:
            if t not in date_types and t not in vars_needed:
                vars_needed.append(t)
    if group is not None and group not in date_types and group not in vars_needed:
        vars_needed.append(group)
    if windflow["windflow"]:
        for mv in ("ws", "wd"):
            if mv not in vars_needed:
                vars_needed.append(mv)

    n_types = len(type_list) if type_list else 0
    if n_types == 0:
        type_cols: list[str] = []
    elif n_types == 1:
        type_cols = ["type"]
    else:
        type_cols = ["type_y", "type_x"]

    cut_req = [t for t in (*(type_list or []), *([group] if group is not None else [])) if t]
    df = check_prep(mydata, vars_needed, cut_req or None, require_data=True)
    num_vars = list(dict.fromkeys([*pollutants] + (["ws", "wd"] if windflow["windflow"] else [])))
    df = check_numeric(df, vars_=num_vars)

    df = cutData(df, type=x, names="x", local_tz=local_tz, is_axis=True, drop=drop, **cut_kwargs)
    if type_list:
        df = cutData(df, type=type_list, names=type_cols, local_tz=local_tz, drop=drop, **cut_kwargs)
    if group is not None:
        df = cutData(df, type=group, names="group", local_tz=local_tz, drop=drop, **cut_kwargs)

    if x in ("hour", "week"):
        df["x"] = pd.to_numeric(df["x"].astype(str), errors="coerce")

    wind_data: pd.DataFrame | None = None
    if windflow["windflow"]:
        wind_by = ["x", *type_cols] + (["group"] if group is not None else [])
        df["_wu_"] = -df["ws"] * np.sin(np.deg2rad(df["wd"]))
        df["_wv_"] = -df["ws"] * np.cos(np.deg2rad(df["wd"]))
        wind_data = (
            df.groupby(wind_by, observed=True, sort=False)[["_wu_", "_wv_"]]
            .mean()
            .reset_index()
        )
        wind_data["ws"] = np.sqrt(wind_data["_wu_"] ** 2 + wind_data["_wv_"] ** 2)
        wind_data["wd"] = np.mod(np.degrees(np.arctan2(-wind_data["_wu_"], -wind_data["_wv_"])), 360.0)
        wind_data = wind_data.drop(columns=["_wu_", "_wv_"])
        drop_met = [c for c in ("ws", "wd", "_wu_", "_wv_") if c in df.columns and c not in pollutants]
        if drop_met:
            df = df.drop(columns=drop_met)

    # Reshape into long format with `group` and `value`
    if group is None:
        if "group" in df.columns:
            df = df.drop(columns=["group"])
        id_vars = [c for c in df.columns if c not in pollutants]
        df = df.melt(id_vars=id_vars, value_vars=pollutants, var_name="group", value_name="value")
        df["group"] = pd.Categorical(df["group"], categories=pollutants, ordered=False)
    else:
        if pollutants[0] != "value":
            df = df.rename(columns={pollutants[0]: "value"})
        if not isinstance(df["group"].dtype, pd.CategoricalDtype):
            cats = list(dict.fromkeys(df["group"].dropna().astype(str).tolist()))
            df["group"] = pd.Categorical(df["group"], categories=cats, ordered=False)

    wd_grouped = (group is not None) and (pollutants == ["wd"])
    stat_by = ["x", *type_cols, "group"]
    if wd_grouped:
        df_u = df.copy()
        df_u["value"] = np.sin(np.deg2rad(df_u["value"]))
        df_u["wd_component"] = "u"
        df_v = df.copy()
        df_v["value"] = np.cos(np.deg2rad(df_v["value"]))
        df_v["wd_component"] = "v"
        df = pd.concat([df_u, df_v], ignore_index=True)
        stat_by.append("wd_component")

    wd_present = (group is None) and ("wd" in list(df["group"].cat.categories))
    if wd_present:
        non_wd = df[df["group"] != "wd"].copy()
        non_wd["group"] = non_wd["group"].astype(str)
        only_wd = df[df["group"] == "wd"].copy()
        wd_u = only_wd.copy()
        wd_u["value"] = np.sin(np.deg2rad(wd_u["value"]))
        wd_u["group"] = "wd_u"
        wd_v = only_wd.copy()
        wd_v["value"] = np.cos(np.deg2rad(wd_v["value"]))
        wd_v["group"] = "wd_v"
        wd_idx = pollutants.index("wd")
        new_levels = [p for p in pollutants if p != "wd"]
        new_levels = new_levels[:wd_idx] + ["wd_u", "wd_v"] + new_levels[wd_idx:]
        df = pd.concat([non_wd, wd_u, wd_v], ignore_index=True)
        df["group"] = pd.Categorical(df["group"], categories=new_levels, ordered=False)

    # Summary statistics & confidence intervals
    if difference:
        the_levels = list(df["group"].cat.categories)
        if len(the_levels) != 2:
            raise ValueError("`group` must have exactly 2 levels to calculate a difference.")
        poll1, poll2 = str(the_levels[0]), str(the_levels[1])
        diff_label = f"{poll2} - {poll1}"
        group_levels_out = [poll1, poll2, diff_label]
        by_cols = ["x", *type_cols]

        if statistic == "mean":
            rows_out: list[dict[str, Any]] = []
            for q in conf_int:
                for keys, grp in df.groupby(by_cols, observed=True, sort=False):
                    if not isinstance(keys, tuple):
                        keys = (keys,)
                    key_dict = dict(zip(by_cols, keys))
                    x_arr = grp.loc[grp["group"].astype(str) == poll1, "value"].to_numpy(dtype=np.float64)
                    y_arr = grp.loc[grp["group"].astype(str) == poll2, "value"].to_numpy(dtype=np.float64)
                    for item in _boot_mean_diff(x_arr, y_arr, poll1, poll2, conf_int=q, B=B):
                        rows_out.append({**key_dict, "group": item["variable"], "ci": q, "mid": item["mid"], "min": item["min"], "max": item["max"]})
            summary_df = pd.DataFrame(rows_out)
        else:
            # Median difference: align rows on (date, x, *type_cols)
            idx_cols = [c for c in df.columns if c not in ("group", "value")]
            work = df.copy()
            if work.duplicated(subset=[*idx_cols, "group"]).any():
                work["_dup_"] = work.groupby([*idx_cols, "group"], observed=True).cumcount()
                idx_cols.append("_dup_")
            wide = work.pivot(index=idx_cols, columns="group", values="value").reset_index()
            for col in (poll1, poll2):
                if col not in wide.columns:
                    wide[col] = np.nan
            wide[diff_label] = wide[poll2] - wide[poll1]
            long_diff = wide.melt(
                id_vars=[c for c in idx_cols if c != "_dup_"],
                value_vars=group_levels_out,
                var_name="group",
                value_name="value",
            )
            frames: list[pd.DataFrame] = []
            for q in conf_int:
                qs = sorted([q, 1.0 - q])
                s_df = (
                    long_diff.groupby(["x", *type_cols, "group"], observed=True, sort=False)["value"]
                    .agg(
                        mid=lambda s: float(np.nanquantile(s.dropna(), 0.5)) if s.notna().any() else math.nan,
                        min=lambda s: float(np.nanquantile(s.dropna(), qs[0])) if s.notna().any() else math.nan,
                        max=lambda s: float(np.nanquantile(s.dropna(), qs[1])) if s.notna().any() else math.nan,
                    )
                    .reset_index()
                )
                s_df["ci"] = q
                frames.append(s_df)
            summary_df = pd.concat(frames, ignore_index=True)

        summary_df["group"] = pd.Categorical(summary_df["group"], categories=group_levels_out, ordered=False)
    else:
        frames = []
        if statistic == "mean":
            for q in conf_int:
                rows_q: list[dict[str, Any]] = []
                for keys, grp in df.groupby(stat_by, observed=True, sort=False):
                    if not isinstance(keys, tuple):
                        keys = (keys,)
                    b_df = bootMeanDF(grp["value"], conf_int=q, B=B)
                    row = dict(zip(stat_by, keys))
                    row["mid"] = float(b_df["mean"].iloc[0])
                    row["min"] = float(b_df["min"].iloc[0])
                    row["max"] = float(b_df["max"].iloc[0])
                    row["ci"] = q
                    rows_q.append(row)
                frames.append(pd.DataFrame(rows_q))
        else:
            for q in conf_int:
                qs = sorted([q, 1.0 - q])
                s_df = (
                    df.groupby(stat_by, observed=True, sort=False)["value"]
                    .agg(
                        mid=lambda s: float(np.nanquantile(s.dropna(), 0.5)) if s.notna().any() else math.nan,
                        min=lambda s: float(np.nanquantile(s.dropna(), qs[0])) if s.notna().any() else math.nan,
                        max=lambda s: float(np.nanquantile(s.dropna(), qs[1])) if s.notna().any() else math.nan,
                    )
                    .reset_index()
                )
                s_df["ci"] = q
                frames.append(s_df)
        summary_df = pd.concat(frames, ignore_index=True)

    # Restore Categorical dtypes on x and type_cols if present in original df
    if isinstance(df["x"].dtype, pd.CategoricalDtype):
        summary_df["x"] = pd.Categorical(
            summary_df["x"], categories=df["x"].cat.categories, ordered=df["x"].cat.ordered
        )
    for tc in type_cols:
        if isinstance(df[tc].dtype, pd.CategoricalDtype):
            summary_df[tc] = pd.Categorical(
                summary_df[tc], categories=df[tc].cat.categories, ordered=df[tc].cat.ordered
            )
    if not difference and isinstance(df["group"].dtype, pd.CategoricalDtype):
        summary_df["group"] = pd.Categorical(
            summary_df["group"], categories=df["group"].cat.categories, ordered=False
        )

    # Reconstruct wd from u/v components
    if wd_grouped:
        id_c = [c for c in summary_df.columns if c not in ("wd_component", "mid", "min", "max")]
        wide_wd = summary_df.pivot(index=id_c, columns="wd_component", values=["mid", "min", "max"])
        wide_wd.columns = [f"{a}_{b}" for a, b in wide_wd.columns]
        wide_wd = wide_wd.reset_index()
        for stat_k in ("mid", "min", "max"):
            u_col, v_col = f"{stat_k}_u", f"{stat_k}_v"
            u_vals = wide_wd[u_col].to_numpy(dtype=np.float64) if u_col in wide_wd else np.nan
            v_vals = wide_wd[v_col].to_numpy(dtype=np.float64) if v_col in wide_wd else np.nan
            wide_wd[stat_k] = np.mod(np.degrees(np.arctan2(u_vals, v_vals)), 360.0)
        drop_uv = [c for c in wide_wd.columns if c.endswith(("_u", "_v"))]
        summary_df = wide_wd.drop(columns=drop_uv)
        if isinstance(df["group"].dtype, pd.CategoricalDtype):
            summary_df["group"] = pd.Categorical(
                summary_df["group"], categories=df["group"].cat.categories, ordered=False
            )

    if wd_present:
        wd_rows = summary_df[summary_df["group"].isin(["wd_u", "wd_v"])].copy()
        non_wd_rows = summary_df[~summary_df["group"].isin(["wd_u", "wd_v"])].copy()
        non_wd_rows["group"] = non_wd_rows["group"].astype(str)
        id_c = [c for c in wd_rows.columns if c not in ("group", "mid", "min", "max")]
        wide_wd = wd_rows.pivot(index=id_c, columns="group", values=["mid", "min", "max"])
        wide_wd.columns = [f"{a}_{b}" for a, b in wide_wd.columns]
        wide_wd = wide_wd.reset_index()
        for stat_k in ("mid", "min", "max"):
            u_col, v_col = f"{stat_k}_wd_u", f"{stat_k}_wd_v"
            u_vals = wide_wd[u_col].to_numpy(dtype=np.float64) if u_col in wide_wd else np.nan
            v_vals = wide_wd[v_col].to_numpy(dtype=np.float64) if v_col in wide_wd else np.nan
            wide_wd[stat_k] = np.mod(np.degrees(np.arctan2(u_vals, v_vals)), 360.0)
        wide_wd["group"] = "wd"
        drop_uv = [c for c in wide_wd.columns if c.endswith(("_wd_u", "_wd_v"))]
        wide_wd = wide_wd.drop(columns=drop_uv)
        summary_df = pd.concat([non_wd_rows, wide_wd], ignore_index=True)
        summary_df["group"] = pd.Categorical(summary_df["group"], categories=pollutants, ordered=False)

    # Normalise by group
    if normalise:
        grp_means = summary_df.groupby("group", observed=False)["mid"].transform("mean")
        for col in ("mid", "min", "max"):
            summary_df[col] = summary_df[col] / grp_means

    # Complete missing x values with NaN gaps
    gap_cols = [c for c in [*type_cols, "group", "ci"] if c in summary_df.columns]
    if pd.api.types.is_numeric_dtype(summary_df["x"]):
        if x == "hour":
            full_x = list(range(24))
        elif x == "week":
            existing_vals = summary_df["x"].dropna().astype(int).tolist()
            base_wks = list(range(1, 54))
            full_x = sorted(set(base_wks) | (set(existing_vals) & {0}))
        else:
            xmin = int(summary_df["x"].min())
            xmax = int(summary_df["x"].max())
            full_x = list(range(xmin, xmax + 1))

        combos = summary_df[gap_cols].drop_duplicates().reset_index(drop=True)
        grid = pd.merge(
            pd.DataFrame({"x": full_x}),
            combos,
            how="cross",
        )
        summary_df = pd.merge(grid, summary_df, on=["x", *gap_cols], how="left")
    elif isinstance(summary_df["x"].dtype, pd.CategoricalDtype):
        x_cats = list(summary_df["x"].cat.categories)
        x_ord = bool(summary_df["x"].cat.ordered)
        combos = summary_df[gap_cols].drop_duplicates().reset_index(drop=True)
        grid = pd.merge(
            pd.DataFrame({"x": pd.Categorical(x_cats, categories=x_cats, ordered=x_ord)}),
            combos,
            how="cross",
        )
        summary_df = pd.merge(grid, summary_df, on=["x", *gap_cols], how="left")
        summary_df["x"] = pd.Categorical(summary_df["x"], categories=x_cats, ordered=x_ord)

    # Bind on vector-averaged ws/wd for windflow
    if windflow["windflow"] and wind_data is not None:
        join_cols = [c for c in wind_data.columns if c not in ("ws", "wd")]
        if "group" in join_cols:
            wind_data = wind_data.copy()
            wind_data["group"] = wind_data["group"].astype(str)
            grp_cats = list(summary_df["group"].cat.categories)
            summary_df["group"] = summary_df["group"].astype(str)
            summary_df = summary_df.merge(wind_data, on=join_cols, how="left")
            summary_df["group"] = pd.Categorical(summary_df["group"], categories=grp_cats, ordered=False)
        else:
            summary_df = summary_df.merge(wind_data, on=join_cols, how="left")

    is_ordered_cat = isinstance(summary_df["x"].dtype, pd.CategoricalDtype) and bool(summary_df["x"].cat.ordered)
    if not pd.api.types.is_numeric_dtype(summary_df["x"]) and not is_ordered_cat:
        summary_df = summary_df[summary_df["mid"].notna()].copy()

    # Consistent sorting
    sort_keys = [c for c in [*type_cols, "group", "ci", "x"] if c in summary_df.columns]
    summary_df = summary_df.sort_values(sort_keys, kind="mergesort").reset_index(drop=True)
    summary_df["statistic"] = statistic

    # Canonical column order matching R
    front = [c for c in ["x", *type_cols, "group", "ci", "mid", "min", "max"] if c in summary_df.columns]
    rest = [c for c in summary_df.columns if c not in front]
    summary_df = summary_df[front + rest]

    return summary_df, type_cols, is_ordered_cat


def _render_variation_axes(
    axes_list: list[tuple[str | None, pd.DataFrame, Axes]],
    x: str,
    group: str | None,
    group_levels: list[str],
    palette: list[str],
    linetypes: list[Any],
    linewidths: list[float],
    shapes: list[str],
    ci: bool,
    alpha: float,
    difference: bool,
    windflow: dict[str, Any],
    ref_y: Any,
    ylim: Any,
    border_col: str,
    auto_text: bool,
    cfg: ThemeConfig,
    show_strip: bool = False,
) -> None:
    """Plot variation data onto pre-allocated Matplotlib Axes."""
    is_numeric_x = False
    first_df = axes_list[0][1] if axes_list else pd.DataFrame()
    if not first_df.empty:
        is_numeric_x = bool(
            pd.api.types.is_numeric_dtype(first_df["x"]) and not (x == "hour" and group == "daylight")
        )

    all_cats: list[str] = []
    if not is_numeric_x and not first_df.empty:
        if isinstance(first_df["x"].dtype, pd.CategoricalDtype):
            all_cats = list(first_df["x"].cat.categories)
        else:
            all_cats = list(dict.fromkeys(first_df["x"].dropna().astype(str).tolist()))

    for lbl, sub, ax in axes_list:
        if show_strip and lbl is not None:
            _style_strip_title(ax, lbl, cfg, auto_text=auto_text)

        if difference:
            ax.axhline(0.0, linestyle="--", color="#333333", linewidth=0.8, zorder=2)

        if not sub.empty:
            n_ci = max(1, sub["ci"].nunique())
            ci_vals = sorted(sub["ci"].dropna().unique().tolist())

            if is_numeric_x:
                for g_idx, g_val in enumerate(group_levels):
                    col = _r_color_to_mpl(palette[g_idx % len(palette)])
                    ls = linetypes[g_idx]
                    lw = linewidths[g_idx]
                    gsub = sub[sub["group"].astype(str) == str(g_val)]
                    if gsub.empty:
                        continue
                    if ci:
                        for c_val in ci_vals:
                            csub = gsub[gsub["ci"] == c_val].sort_values("x", kind="mergesort")
                            ax.fill_between(
                                csub["x"].to_numpy(dtype=np.float64),
                                csub["min"].to_numpy(dtype=np.float64),
                                csub["max"].to_numpy(dtype=np.float64),
                                facecolor=col,
                                edgecolor=border_col,
                                alpha=alpha / n_ci,
                                linewidth=0.3 if border_col != "none" else 0.0,
                                zorder=2,
                            )
                    # Mean/median line (single ci slice)
                    lsub = gsub[gsub["ci"] == ci_vals[0]].sort_values("x", kind="mergesort")
                    ax.plot(
                        lsub["x"].to_numpy(dtype=np.float64),
                        lsub["mid"].to_numpy(dtype=np.float64),
                        color=col,
                        linestyle=ls,
                        linewidth=lw,
                        zorder=4,
                    )

                if x == "hour":
                    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
                    ax.set_xlim(0, 23)
                elif x == "week":
                    ax.set_xticks(list(range(0, 55, 6)))
                    ax.set_xlim(float(sub["x"].min()), float(sub["x"].max()))

                if windflow["windflow"]:
                    wf_sub = sub[sub["ci"] == min(ci_vals)]
                    _draw_windflow_arrows_var(
                        ax,
                        wf_sub,
                        wf_sub["x"].to_numpy(dtype=np.float64),
                        wf_sub["mid"].to_numpy(dtype=np.float64),
                        windflow,
                    )
            else:
                cat_to_pos = {c: idx for idx, c in enumerate(all_cats)}
                widths = list(reversed(np.linspace(0.4, 0.8, len(ci_vals)).tolist()))
                is_ordered = isinstance(sub["x"].dtype, pd.CategoricalDtype) and bool(sub["x"].cat.ordered)
                n_distinct_x = int(sub.dropna(subset=["mid"])["x"].nunique())
                use_point = (
                    (not is_ordered)
                    or (x == "month" and group == "season")
                    or (x == "weekday" and group == "weekend")
                    or (n_distinct_x == 1)
                )

                for g_idx, g_val in enumerate(group_levels):
                    col = _r_color_to_mpl(palette[g_idx % len(palette)])
                    ls = linetypes[g_idx]
                    lw = linewidths[g_idx]
                    shp = shapes[g_idx]
                    gsub = sub[sub["group"].astype(str) == str(g_val)]
                    if gsub.empty:
                        continue

                    if ci:
                        for c_idx, c_val in enumerate(ci_vals):
                            w = widths[c_idx]
                            csub = gsub[gsub["ci"] == c_val]
                            for _, row in csub.iterrows():
                                xv_str = str(row["x"])
                                if xv_str not in cat_to_pos:
                                    continue
                                xp = float(cat_to_pos[xv_str])
                                ymin_v, ymax_v, ymid_v = float(row["min"]), float(row["max"]), float(row["mid"])
                                if math.isnan(ymin_v) or math.isnan(ymax_v):
                                    continue
                                rect = Rectangle(
                                    (xp - w / 2.0, ymin_v),
                                    w,
                                    ymax_v - ymin_v,
                                    facecolor=col,
                                    edgecolor=border_col,
                                    alpha=alpha / n_ci,
                                    linewidth=0.3 if border_col != "none" else 0.0,
                                    zorder=2,
                                )
                                ax.add_patch(rect)
                                if not math.isnan(ymid_v):
                                    ax.plot(
                                        [xp - w / 2.0, xp + w / 2.0],
                                        [ymid_v, ymid_v],
                                        color=col,
                                        linewidth=max(1.0, lw),
                                        zorder=3,
                                    )

                    lsub = gsub[gsub["ci"] == ci_vals[0]].copy()
                    lsub["_xpos_"] = lsub["x"].astype(str).map(cat_to_pos)
                    lsub = lsub.dropna(subset=["_xpos_"]).sort_values("_xpos_", kind="mergesort")
                    x_pos = lsub["_xpos_"].to_numpy(dtype=np.float64)
                    y_mid = lsub["mid"].to_numpy(dtype=np.float64)
                    if use_point:
                        ax.scatter(x_pos, y_mid, color=col, marker=shp, s=24, zorder=5)
                    else:
                        ax.plot(x_pos, y_mid, color=col, linestyle=ls, linewidth=lw, zorder=4)

                ax.set_xticks(list(range(len(all_cats))))
                ax.set_xticklabels([quickText(c, auto_text=auto_text) for c in all_cats])
                ax.set_xlim(-0.6, max(0.6, len(all_cats) - 0.4))

                if windflow["windflow"]:
                    wf_sub = sub[sub["ci"] == min(ci_vals)].copy()
                    wf_pos = wf_sub["x"].astype(str).map(cat_to_pos).to_numpy(dtype=np.float64)
                    _draw_windflow_arrows_var(
                        ax,
                        wf_sub,
                        wf_pos,
                        wf_sub["mid"].to_numpy(dtype=np.float64),
                        windflow,
                    )

        if ref_y is not None:
            add_ref_lines(ax, ref_y, which="y", axis_type="numeric")

        if ylim is not None:
            if isinstance(ylim, (list, tuple, np.ndarray)) and len(ylim) == 2:
                lo, hi = ylim[0], ylim[1]
                lo_v = None if (lo is None or (isinstance(lo, float) and math.isnan(lo))) else float(lo)
                hi_v = None if (hi is None or (isinstance(hi, float) and math.isnan(hi))) else float(hi)
                if lo_v is not None or hi_v is not None:
                    ax.set_ylim(bottom=lo_v, top=hi_v)


def _layout_panel_axes(
    summary_df: pd.DataFrame,
    type_cols: list[str],
    type_list: list[str] | None,
    fig: Figure,
    parent_spec: Any | None,
    theme: str | ThemeConfig | None,
    key_position: str,
    nrow: int | None,
    ncol: int | None,
    wd_res: int,
    sharex: bool,
    sharey: bool,
    extra_args: dict[str, Any],
    auto_text: bool,
) -> tuple[list[tuple[str | None, pd.DataFrame, Axes]], ThemeConfig]:
    """Create either standalone ``create_facet_figure`` axes or sub-axes inside ``parent_spec``."""
    if not type_cols:
        if parent_spec is None:
            _, axes_map, cfg = create_facet_figure(
                panels=None,
                theme=theme,
                key_position=key_position,
                extra_args=extra_args,
                auto_text=auto_text,
            )
            return [(None, summary_df, axes_map["default"])], cfg
        cfg = theme_openair(theme=theme, coord="cartesian", key_position=key_position, extra_args=extra_args)
        ax = fig.add_subplot(parent_spec)
        return [(None, summary_df, ax)], cfg

    if len(type_cols) == 1:
        tc = type_cols[0]
        panel_cats = (
            list(summary_df[tc].cat.categories)
            if isinstance(summary_df[tc].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(summary_df[tc].dropna().tolist()))
        )
        wd_layout = bool(type_list == ["wd"])
        if parent_spec is None:
            _, axes_map, cfg = create_facet_figure(
                panels=panel_cats,
                nrow=nrow,
                ncol=ncol,
                wd_layout=wd_layout,
                wd_res=wd_res,
                theme=theme,
                key_position=key_position,
                sharex=sharex,
                sharey=sharey,
                extra_args=extra_args,
                auto_text=auto_text,
            )
            return [(str(p), summary_df[summary_df[tc] == p], axes_map[p]) for p in panel_cats], cfg

        cfg = theme_openair(theme=theme, coord="cartesian", key_position=key_position, extra_args=extra_args)
        n_p = len(panel_cats)
        if wd_layout and n_p > 1:
            r_cnt, c_cnt, pos_map = wind_facet_layout(panel_cats, resolution=wd_res)
        else:
            if nrow is not None and ncol is None:
                r_cnt = int(nrow)
                c_cnt = math.ceil(n_p / r_cnt)
            elif ncol is not None and nrow is None:
                c_cnt = int(ncol)
                r_cnt = math.ceil(n_p / c_cnt)
            elif nrow is not None and ncol is not None:
                r_cnt, c_cnt = int(nrow), int(ncol)
            else:
                c_cnt = 1 if n_p == 1 else math.ceil(math.sqrt(n_p))
                r_cnt = math.ceil(n_p / c_cnt)
            pos_map = {str(p): (idx // c_cnt, idx % c_cnt) for idx, p in enumerate(panel_cats)}

        sub_gs = GridSpecFromSubplotSpec(r_cnt, c_cnt, subplot_spec=parent_spec, wspace=0.12, hspace=0.28)
        out: list[tuple[str | None, pd.DataFrame, Axes]] = []
        first_ax: Axes | None = None
        for p in panel_cats:
            r_i, c_i = pos_map[str(p)]
            kw: dict[str, Any] = {}
            if first_ax is not None:
                if sharex:
                    kw["sharex"] = first_ax
                if sharey:
                    kw["sharey"] = first_ax
            ax = fig.add_subplot(sub_gs[r_i, c_i], **kw)
            if first_ax is None:
                first_ax = ax
            out.append((str(p), summary_df[summary_df[tc] == p], ax))
        return out, cfg

    # Two types: 2D grid (type_y rows x type_x cols)
    ty, tx = type_cols[0], type_cols[1]
    cy = (
        list(summary_df[ty].cat.categories)
        if isinstance(summary_df[ty].dtype, pd.CategoricalDtype)
        else list(dict.fromkeys(summary_df[ty].dropna().tolist()))
    )
    cx = (
        list(summary_df[tx].cat.categories)
        if isinstance(summary_df[tx].dtype, pd.CategoricalDtype)
        else list(dict.fromkeys(summary_df[tx].dropna().tolist()))
    )
    combos = [(vx, vy) for vy in cy for vx in cx]
    labels = [f"{vx} | {vy}" for vx, vy in combos]

    if parent_spec is None:
        _, axes_map, cfg = create_facet_figure(
            panels=labels,
            nrow=len(cy),
            ncol=len(cx),
            theme=theme,
            key_position=key_position,
            sharex=sharex,
            sharey=sharey,
            extra_args=extra_args,
            auto_text=auto_text,
        )
        return [
            (lbl, summary_df[(summary_df[tx] == vx) & (summary_df[ty] == vy)], axes_map[lbl])
            for lbl, (vx, vy) in zip(labels, combos)
        ], cfg

    cfg = theme_openair(theme=theme, coord="cartesian", key_position=key_position, extra_args=extra_args)
    sub_gs = GridSpecFromSubplotSpec(len(cy), len(cx), subplot_spec=parent_spec, wspace=0.12, hspace=0.28)
    out = []
    first_ax = None
    for idx, (lbl, (vx, vy)) in enumerate(zip(labels, combos)):
        r_i, c_i = idx // len(cx), idx % len(cx)
        kw = {}
        if first_ax is not None:
            if sharex:
                kw["sharex"] = first_ax
            if sharey:
                kw["sharey"] = first_ax
        ax = fig.add_subplot(sub_gs[r_i, c_i], **kw)
        if first_ax is None:
            first_ax = ax
        out.append((lbl, summary_df[(summary_df[tx] == vx) & (summary_df[ty] == vy)], ax))
    return out, cfg


def variationPlot(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    x: str = "hour",
    statistic: str = "mean",
    type: str | Sequence[str] | None = None,
    group: str | None = None,
    normalise: bool = False,
    difference: bool = False,
    conf_int: float | Sequence[float] | None = None,
    B: int = 100,
    local_tz: str | None = None,
    ci: bool = True,
    cols: Any = _Missing("hue"),  # type: ignore[assignment]
    theme: str | ThemeConfig | None = "default",
    alpha: float = 0.4,
    ref_y: Any = None,
    key_position: str = "top",
    key_columns: int | None = None,
    key_rows: int | None = None,
    name_pol: str | Sequence[str] | None = None,
    auto_text: bool = True,
    windflow: bool | dict[str, Any] | None = None,
    plot: bool = True,
    **kwargs: Any,
) -> OpenairResult:
    """Plot temporal or categorical variation with bootstrap or quantile uncertainty intervals.

    Port of ``openair::variationPlot``.
    """
    del key_rows
    extra_args = _normalise_extra_keys(kwargs)
    type_list = normalise_type(type)
    group_list = normalise_type(group)
    group_val = group_list[0] if group_list else None
    key_position = check_key_position(key_position, key=None)
    wf_opts = resolve_windflow_opts(windflow)

    if conf_int is None:
        ci_list = [0.75, 0.95] if statistic == "median" else [0.95]
    elif isinstance(conf_int, (int, float, np.number)):
        ci_list = [float(conf_int)]
    else:
        ci_list = [float(q) for q in conf_int]

    cols_missing = _is_missing(cols)
    cols_val: Any = _unwrap(cols)
    if cols_missing:
        cols_val = get_theme_cols(cols_val, theme, "qual")

    pollutants = _as_str_list(pollutant)
    _validate_varplot_inputs(group_val, pollutants, type_list, statistic, difference)

    drop = extra_args.pop("drop", "none")
    cut_kwargs = _extract_cut_kwargs(extra_args)

    summary_df, type_cols, _ = _compute_variation_data(
        mydata=mydata,
        pollutants=pollutants,
        x=x,
        statistic=statistic,
        type_list=type_list,
        group=group_val,
        normalise=normalise,
        difference=difference,
        conf_int=ci_list,
        B=B,
        local_tz=local_tz,
        windflow=wf_opts,
        drop=drop,
        cut_kwargs=cut_kwargs,
    )

    group_levels = list(summary_df["group"].cat.categories)
    n_groups = max(1, len(group_levels))
    poll_labels = _as_str_list(name_pol) if name_pol is not None else group_levels

    palette = resolve_colour_opts(cols_val, n=n_groups)
    linetypes = [resolve_linetype(lt) for lt in _recycle(extra_args.get("linetype", extra_args.get("lty")), n_groups, 1)]
    linewidths = [float(lw) for lw in _recycle(extra_args.get("linewidth", extra_args.get("lwd")), n_groups, 1.2)]
    shapes = [_r_shape_to_mpl(s) for s in _recycle(extra_args.get("shape", extra_args.get("pch")), n_groups, 16)]
    border_col = _r_color_to_mpl(extra_args.get("border", "none"))

    scales_arg = extra_args.get("scales", "fixed")
    sharey = scales_arg not in ("free", "free_y")
    sharex = scales_arg not in ("free", "free_x")

    # Build figure via create_facet_figure on first call
    if not type_cols:
        fig, axes_map, cfg = create_facet_figure(
            panels=None,
            theme=theme,
            key_position=key_position,
            extra_args=extra_args,
            auto_text=auto_text,
        )
        axes_list: list[tuple[str | None, pd.DataFrame, Axes]] = [(None, summary_df, axes_map["default"])]
    elif len(type_cols) == 1:
        tc = type_cols[0]
        panel_cats = (
            list(summary_df[tc].cat.categories)
            if isinstance(summary_df[tc].dtype, pd.CategoricalDtype)
            else list(dict.fromkeys(summary_df[tc].dropna().tolist()))
        )
        fig, axes_map, cfg = create_facet_figure(
            panels=panel_cats,
            nrow=extra_args.get("nrow"),
            ncol=extra_args.get("ncol"),
            wd_layout=bool(type_list == ["wd"]),
            wd_res=int(extra_args.get("wd_res", 8)),
            theme=theme,
            key_position=key_position,
            sharex=sharex,
            sharey=sharey,
            extra_args=extra_args,
            auto_text=auto_text,
        )
        axes_list = [(str(p), summary_df[summary_df[tc] == p], axes_map[p]) for p in panel_cats]
    else:
        ty, tx = type_cols[0], type_cols[1]
        cy = list(summary_df[ty].cat.categories) if isinstance(summary_df[ty].dtype, pd.CategoricalDtype) else list(dict.fromkeys(summary_df[ty].dropna().tolist()))
        cx = list(summary_df[tx].cat.categories) if isinstance(summary_df[tx].dtype, pd.CategoricalDtype) else list(dict.fromkeys(summary_df[tx].dropna().tolist()))
        combos = [(vx, vy) for vy in cy for vx in cx]
        labels = [f"{vx} | {vy}" for vx, vy in combos]
        fig, axes_map, cfg = create_facet_figure(
            panels=labels,
            nrow=len(cy),
            ncol=len(cx),
            theme=theme,
            key_position=key_position,
            sharex=sharex,
            sharey=sharey,
            extra_args=extra_args,
            auto_text=auto_text,
        )
        axes_list = [
            (lbl, summary_df[(summary_df[tx] == vx) & (summary_df[ty] == vy)], axes_map[lbl])
            for lbl, (vx, vy) in zip(labels, combos)
        ]

    _render_variation_axes(
        axes_list=axes_list,
        x=x,
        group=group_val,
        group_levels=group_levels,
        palette=palette,
        linetypes=linetypes,
        linewidths=linewidths,
        shapes=shapes,
        ci=ci,
        alpha=alpha,
        difference=difference,
        windflow=wf_opts,
        ref_y=ref_y,
        ylim=extra_args.get("ylim"),
        border_col=border_col,
        auto_text=auto_text,
        cfg=cfg,
        show_strip=False,  # create_facet_figure already styled strip titles
    )

    default_ylab = "normalised level" if normalise else ", ".join(pollutants)
    default_caption = _create_varplot_sub_text(statistic, ci_list, ci)
    apply_openair_style(
        fig,
        [ax for _, _, ax in axes_list],
        theme=theme,
        coord="cartesian",
        key_position=key_position,
        extra_args=extra_args,
        xlab=extra_args.get("xlab", x),
        ylab=extra_args.get("ylab", default_ylab),
        caption=extra_args.get("caption", default_caption),
        auto_text=auto_text,
    )

    if key_position != "none":
        handles = [
            Line2D(
                [0],
                [0],
                color=_r_color_to_mpl(palette[i % len(palette)]),
                linestyle=linetypes[i],
                linewidth=max(1.2, linewidths[i]),
                marker=shapes[i],
                markersize=4,
            )
            for i in range(n_groups)
        ]
        add_openair_legend(
            fig,
            handles,
            [str(lbl) for lbl in poll_labels],
            key_position=key_position,
            title=None,
            ncol=key_columns,
            theme=theme,
            auto_text=auto_text,
            loc=_LEGEND_LOC_MAP.get(key_position, "outside upper center"),
        )

    if plot:
        fig.canvas.draw()

    return OpenairResult(
        plot=fig,
        data=summary_df,
        call=f"variationPlot(pollutant={pollutant!r}, x={x!r})",
    )


def timeVariation(
    mydata: pd.DataFrame,
    pollutant: str | Sequence[str] = "nox",
    panels: Sequence[str] = ("hour.weekday", "hour", "month", "weekday"),
    local_tz: str | None = None,
    normalise: bool = False,
    xlab: Sequence[str] | None = None,
    name_pol: str | Sequence[str] | None = None,
    type: str | None = None,
    group: str | None = None,
    difference: bool = False,
    statistic: str = "mean",
    conf_int: float | Sequence[float] | None = None,
    B: int = 100,
    ci: bool = True,
    cols: Any = _Missing("hue"),  # type: ignore[assignment]
    theme: str | ThemeConfig | None = "default",
    ref_y: Any = None,
    key: bool | None = None,
    key_columns: int | None = None,
    key_rows: int | None = None,
    key_position: str = "top",
    panel_gap: float = 1.5,
    auto_text: bool = True,
    alpha: float = 0.4,
    windflow: bool | dict[str, Any] | None = None,
    plot: bool = True,
    **kwargs: Any,
) -> OpenairResult:
    """Temporal variation plots with flexible panel assembly.

    Port of ``openair::timeVariation``.
    """
    extra_args = _normalise_extra_keys(kwargs)
    type_list = normalise_type(type)
    check_type(type_list, max_types=1)

    cols_missing = _is_missing(cols)
    cols_val: Any = _unwrap(cols)
    if cols_missing:
        cols_val = get_theme_cols(cols_val, theme, "qual")

    panel_list = [panels] if isinstance(panels, str) else list(panels)
    if len(panel_list) == 1:
        warnings.warn(
            f"Instead of setting `panels` to a single variable, use `variationPlot(..., x={panel_list[0]!r})`.",
            UserWarning,
            stacklevel=2,
        )

    pollutants = _as_str_list(pollutant)
    mydata = check_numeric(mydata, vars_=pollutants)
    check_has_data(mydata, pollutants)

    if "month_last" in extra_args:
        if extra_args.pop("month_last"):
            warnings.warn(
                "`month.last` has been deprecated. Use `panels` for flexible control over panels.",
                UserWarning,
                stacklevel=2,
            )
            panel_list = ["hour.weekday", "hour", "weekday", "month"]

    raw_ylim = extra_args.pop("ylim", None)
    if raw_ylim is not None:
        if isinstance(raw_ylim, (list, tuple)) and len(raw_ylim) > 0 and isinstance(raw_ylim[0], (list, tuple, np.ndarray)):
            if len(raw_ylim) != len(panel_list):
                raise ValueError(f"`ylim` should be equal in length to `panels` ({len(panel_list)}).")
            ylim_list: list[Any] = list(raw_ylim)
        else:
            ylim_list = [raw_ylim] * len(panel_list)
    else:
        ylim_list = [None] * len(panel_list)

    if xlab is None:
        panels_xlabs: list[str | None] = [None] * len(panel_list)
    else:
        xlab_list = [xlab] if isinstance(xlab, str) else list(xlab)
        if len(xlab_list) != len(panel_list):
            raise ValueError(f"`xlab` should be equal in length to `panels` ({len(panel_list)}).")
        panels_xlabs = xlab_list

    if conf_int is None:
        ci_list = [0.75, 0.95] if statistic == "median" else [0.95]
    elif isinstance(conf_int, (int, float, np.number)):
        ci_list = [float(conf_int)]
    else:
        ci_list = [float(q) for q in conf_int]

    overall_title = extra_args.pop("title", None)
    overall_subtitle = extra_args.pop("subtitle", None)
    overall_caption = extra_args.pop("caption", _create_varplot_sub_text(statistic, ci_list, ci))

    panels_x: list[str] = []
    panels_facet: list[str | None] = []
    for p in panel_list:
        if "." in p:
            px, pf = p.split(".", 1)
            panels_x.append(px)
            panels_facet.append(pf)
        else:
            panels_x.append(p)
            panels_facet.append(None)

    plots: dict[str, Any] = {}
    datum: dict[str, pd.DataFrame] = {}
    panel_configs: list[tuple[str, str | None, list[str] | None, Any]] = []

    for i, p_name in enumerate(panel_list):
        t_arg = [t for t in (panels_facet[i], *(type_list or [])) if t is not None] or None
        vp_kw = dict(extra_args)
        if panels_xlabs[i] is not None:
            vp_kw["xlab"] = panels_xlabs[i]
        if ylim_list[i] is not None:
            vp_kw["ylim"] = ylim_list[i]
        if i == 0:
            vp_kw["nrow"] = 1
            vp_kw.pop("ncol", None)
        res = variationPlot(
            mydata=mydata,
            pollutant=pollutants,
            x=panels_x[i],
            statistic=statistic,
            type=t_arg,
            group=group,
            normalise=normalise,
            difference=difference,
            conf_int=ci_list,
            B=B,
            local_tz=local_tz,
            ci=ci,
            cols=cols_val,
            theme=theme,
            alpha=alpha,
            ref_y=ref_y,
            key_position=key_position,
            key_columns=key_columns,
            key_rows=key_rows,
            name_pol=name_pol,
            auto_text=auto_text,
            windflow=windflow,
            plot=False,
            **vp_kw,
        )
        plots[p_name] = res.plot
        datum[p_name] = res.data
        panel_configs.append((panels_x[i], panels_facet[i], t_arg, ylim_list[i]))

    # Check groups are consistent across all panels
    first_groups = list(datum[panel_list[0]]["group"].cat.categories)
    if not all(list(datum[p]["group"].cat.categories) == first_groups for p in panel_list):
        raise ValueError("Groups are inconsistent between panels.")

    # Build combined main_plot Figure
    group_levels = first_groups
    n_groups = max(1, len(group_levels))
    poll_labels = _as_str_list(name_pol) if name_pol is not None else group_levels
    palette = resolve_colour_opts(cols_val, n=n_groups)
    linetypes = [resolve_linetype(lt) for lt in _recycle(extra_args.get("linetype", extra_args.get("lty")), n_groups, 1)]
    linewidths = [float(lw) for lw in _recycle(extra_args.get("linewidth", extra_args.get("lwd")), n_groups, 1.2)]
    shapes = [_r_shape_to_mpl(s) for s in _recycle(extra_args.get("shape", extra_args.get("pch")), n_groups, 16)]
    border_col = _r_color_to_mpl(extra_args.get("border", "none"))
    scales_arg = extra_args.get("scales", "fixed")
    sharey = scales_arg not in ("free", "free_y")
    sharex = scales_arg not in ("free", "free_x")
    effective_key_pos = "none" if (key is False or key_position == "none") else key_position
    group_val_norm = (normalise_type(group) or [None])[0]
    wf_opts = resolve_windflow_opts(windflow)
    default_ylab = "normalised level" if normalise else ", ".join(pollutants)

    if len(panel_list) == 1:
        main_fig = plots[panel_list[0]]
        if overall_title is not None or overall_subtitle is not None or overall_caption is not None:
            apply_openair_style(
                main_fig,
                main_fig.axes,
                theme=theme,
                coord="cartesian",
                key_position=effective_key_pos,
                title=overall_title,
                subtitle=overall_subtitle,
                caption=overall_caption,
                auto_text=auto_text,
            )
    else:
        n_lower = len(panel_list) - 1
        fig_w = max(9.0, 3.6 * n_lower)
        fig_h = 7.4
        main_fig = Figure(figsize=(fig_w, fig_h), dpi=120, layout="constrained")
        FigureCanvasAgg(main_fig)
        outer_gs = GridSpec(
            2,
            n_lower,
            figure=main_fig,
            height_ratios=[0.42, 0.58],
            hspace=max(0.25, 0.18 * panel_gap),
            wspace=max(0.18, 0.14 * panel_gap),
        )

        all_axes: list[Axes] = []
        cfg = theme_openair(theme=theme, coord="cartesian", key_position=effective_key_pos, extra_args=extra_args)

        for i, p_name in enumerate(panel_list):
            px, _, t_arg, p_ylim = panel_configs[i]
            df_p = datum[p_name]
            t_cols = [c for c in ("type", "type_y", "type_x") if c in df_p.columns]
            spec = outer_gs[0, :] if i == 0 else outer_gs[1, i - 1]
            p_nrow = 1 if i == 0 else extra_args.get("nrow")
            p_ncol = None if i == 0 else extra_args.get("ncol")

            ax_entries, _ = _layout_panel_axes(
                summary_df=df_p,
                type_cols=t_cols,
                type_list=t_arg,
                fig=main_fig,
                parent_spec=spec,
                theme=theme,
                key_position=effective_key_pos,
                nrow=p_nrow,
                ncol=p_ncol,
                wd_res=int(extra_args.get("wd_res", 8)),
                sharex=sharex,
                sharey=sharey,
                extra_args=extra_args,
                auto_text=auto_text,
            )
            _render_variation_axes(
                axes_list=ax_entries,
                x=px,
                group=group_val_norm,
                group_levels=group_levels,
                palette=palette,
                linetypes=linetypes,
                linewidths=linewidths,
                shapes=shapes,
                ci=ci,
                alpha=alpha,
                difference=difference,
                windflow=wf_opts,
                ref_y=ref_y,
                ylim=p_ylim,
                border_col=border_col,
                auto_text=auto_text,
                cfg=cfg,
                show_strip=bool(t_cols),
            )
            p_axes = [ax for _, _, ax in ax_entries]
            all_axes.extend(p_axes)

            # Panel-level x-label and y-label (y-label on leftmost panel of each row)
            x_lbl = quickText(panels_xlabs[i] if panels_xlabs[i] is not None else px, auto_text=auto_text)
            if len(p_axes) == 1:
                p_axes[0].set_xlabel(x_lbl, color=cfg.axis_title_x_color, fontsize=cfg.base_size * 0.95)
            else:
                mid_ax = p_axes[len(p_axes) // 2]
                mid_ax.set_xlabel(x_lbl, color=cfg.axis_title_x_color, fontsize=cfg.base_size * 0.95)
                for idx_ax, ax_sub in enumerate(p_axes):
                    if idx_ax > 0 and sharey:
                        ax_sub.tick_params(labelleft=False)
            if i in (0, 1):
                y_lbl = quickText(extra_args.get("ylab", default_ylab), auto_text=auto_text)
                p_axes[0].set_ylabel(y_lbl, color=cfg.axis_title_y_color, fontsize=cfg.base_size * 0.95)

        style_extra = {k: v for k, v in extra_args.items() if k not in ("xlab", "ylab")}
        apply_openair_style(
            main_fig,
            all_axes,
            theme=theme,
            coord="cartesian",
            key_position=effective_key_pos,
            extra_args=style_extra,
            title=overall_title,
            subtitle=overall_subtitle,
            caption=overall_caption,
            xlab=None,
            ylab=None,
            auto_text=auto_text,
        )

        if effective_key_pos != "none":
            handles = [
                Line2D(
                    [0],
                    [0],
                    color=_r_color_to_mpl(palette[i % len(palette)]),
                    linestyle=linetypes[i],
                    linewidth=max(1.2, linewidths[i]),
                    marker=shapes[i],
                    markersize=4,
                )
                for i in range(n_groups)
            ]
            add_openair_legend(
                main_fig,
                handles,
                [str(lbl) for lbl in poll_labels],
                key_position=effective_key_pos,
                title=None,
                ncol=key_columns,
                theme=theme,
                auto_text=auto_text,
                loc=_LEGEND_LOC_MAP.get(effective_key_pos, "outside upper center"),
            )

    if plot:
        main_fig.canvas.draw()

    return OpenairResult(
        plot={**plots, "subsets": list(panel_list)},
        data={**datum, "subsets": list(panel_list)},
        call=f"timeVariation(pollutant={pollutant!r})",
        main_plot=main_fig,
    )
