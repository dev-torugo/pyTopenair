"""Shared Matplotlib themes, faceting layouts, reference lines, and legend/colorbar builders.

1:1 Python port of R ``openair``'s ``themes.R``, ``ggplot2-utils.R``, and ``facet_wd.R``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.dates as mdates
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from pytopenair.core.colors import _col2rgba
from pytopenair.core.opts import colourOpts, quickText, refOpts
from pytopenair.core.utilities import check_key_position


def _r_color_to_mpl(col: Any) -> Any:
    """Convert an R colour name (e.g. ``'grey85'``) or hex string to Matplotlib-safe hex."""
    if col is None or col == "none" or col == "transparent":
        return "none"
    if isinstance(col, str):
        rgba = _col2rgba(col)
        if rgba is not None:
            r, g, b, a = rgba
            if a == 255:
                return f"#{r:02X}{g:02X}{b:02X}"
            return f"#{r:02X}{g:02X}{b:02X}{a:02X}"
    return col


def resolve_linetype(lty: int | str | None) -> str | tuple[int, tuple[int, ...]]:
    """Map R linetype codes/names to Matplotlib line styles."""
    if lty is None:
        return "-"
    if isinstance(lty, (int, np.integer)):
        mapping = {
            0: "none",
            1: "-",
            2: "--",
            3: ":",
            4: "-.",
            5: (0, (5, 2)),
            6: (0, (6, 2, 2, 2)),
        }
        return mapping.get(int(lty), "-")
    s = str(lty).lower()
    str_map: dict[str, Any] = {
        "blank": "none",
        "solid": "-",
        "dashed": "--",
        "dotted": ":",
        "dotdash": "-.",
        "longdash": (0, (5, 2)),
        "twodash": (0, (6, 2, 2, 2)),
    }
    return str_map.get(s, lty)


@dataclass
class ThemeConfig:
    """Resolved styling configuration returned by ``theme_openair``."""

    name: str
    coord: str
    key_position: str
    base_size: float
    plot_bg: str
    panel_bg: str
    panel_border_color: str | None
    panel_border_lw: float
    grid_major_x: bool
    grid_major_y: bool
    grid_color: str
    grid_lw: float
    grid_ls: str
    grid_x_color: str | None = None
    grid_x_lw: float | None = None
    grid_x_ls: str | None = None
    grid_y_color: str | None = None
    grid_y_lw: float | None = None
    grid_y_ls: str | None = None
    axis_line_x: bool = False
    axis_line_y: bool = False
    axis_line_color: str = "#000000"
    axis_line_lw: float = 0.4
    axis_ticks_x: bool = True
    axis_ticks_y: bool = True
    axis_tick_color: str = "#000000"
    axis_tick_lw: float = 0.3
    axis_tick_len: float = 3.0
    text_color: str = "#000000"
    axis_text_x_color: str = "#000000"
    axis_text_y_color: str = "#000000"
    axis_title_x_color: str = "#000000"
    axis_title_y_color: str = "#000000"
    axis_title_x_weight: str = "normal"
    axis_title_y_weight: str = "normal"
    strip_bg: str | None = "#FFFFFF"
    strip_border_color: str | None = "#000000"
    strip_border_lw: float = 0.4
    strip_text_color: str = "#000000"
    title_align: str = "center"
    title_size_rel: float = 1.2
    subtitle_color: str = "#4D4D4D"
    subtitle_size_rel: float = 0.95
    caption_align: str = "center"
    caption_color: str = "#4D4D4D"
    caption_size_rel: float = 0.8
    legend_bg: str = "none"
    legend_frame_color: str | None = "#000000"
    legend_frame_lw: float = 0.25
    legend_text_color: str = "#000000"
    legend_title_weight: str = "normal"
    legend_tick_color: str = "#000000"
    panel_ontop: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


_VALID_THEMES = ("default", "dark", "modern", "soft", "print")
_VALID_COORDS = ("cartesian", "radial", "sf")


def theme_openair(
    theme: str | ThemeConfig | None = "default",
    coord: str = "cartesian",
    key_position: str = "right",
    extra_args: dict[str, Any] | None = None,
    panel_ontop: bool = False,
    grid_col: str | None = None,
) -> ThemeConfig:
    """Resolve an ``openair`` theme configuration for Cartesian, radial, or map plots."""
    if isinstance(theme, ThemeConfig):
        return theme
    theme_name = "default" if theme is None else str(theme)
    if theme_name not in _VALID_THEMES:
        raise ValueError(f"`theme` must be one of {_VALID_THEMES}, got {theme_name!r}.")
    if coord not in _VALID_COORDS:
        raise ValueError(f"`coord` must be one of {_VALID_COORDS}, got {coord!r}.")

    key_position = check_key_position(key_position)
    extra = extra_args or {}

    if theme_name == "default":
        cfg = ThemeConfig(
            name="default",
            coord=coord,
            key_position=key_position,
            base_size=11.0,
            plot_bg="white",
            panel_bg="white",
            panel_border_color="#000000",
            panel_border_lw=0.5,
            grid_major_x=True,
            grid_major_y=True,
            grid_color="#D9D9D9",
            grid_lw=0.3,
            grid_ls="-",
        )
        if coord == "radial":
            cfg.panel_border_color = None
            cfg.panel_bg = "none" if panel_ontop else "white"
            cfg.panel_ontop = panel_ontop
            cfg.grid_x_color = "#333333"
            cfg.grid_x_lw = 0.4
            cfg.grid_x_ls = "-"
            cfg.grid_y_color = "#BFBFBF"
            cfg.grid_y_lw = 0.25
            cfg.grid_y_ls = "--"
            cfg.axis_line_x = True
            cfg.axis_line_color = "#BFBFBF"
            cfg.axis_line_lw = 0.4
            cfg.axis_ticks_x = False
        elif coord == "sf":
            gc = _r_color_to_mpl(grid_col or "deepskyblue")
            cfg.panel_bg = "none"
            cfg.panel_ontop = True
            cfg.grid_color = gc
            cfg.grid_lw = 0.25
            cfg.grid_ls = "--"
            cfg.axis_ticks_x = False
            cfg.axis_ticks_y = False
            cfg.axis_text_x_color = gc
            cfg.axis_text_y_color = gc

    elif theme_name == "dark":
        bg, panel_bg, gc, tc, ac = "#1E1E1E", "#252526", "#3C3F41", "#E6E6E6", "#94A3B8"
        cfg = ThemeConfig(
            name="dark",
            coord=coord,
            key_position=key_position,
            base_size=11.0,
            plot_bg=bg,
            panel_bg=panel_bg,
            panel_border_color=None,
            panel_border_lw=0.0,
            grid_major_x=True,
            grid_major_y=True,
            grid_color=gc,
            grid_lw=0.35,
            grid_ls="-",
            axis_line_x=True,
            axis_line_y=True,
            axis_line_color=ac,
            axis_line_lw=0.4,
            axis_tick_color=ac,
            axis_tick_lw=0.3,
            text_color=tc,
            axis_text_x_color=tc,
            axis_text_y_color=tc,
            axis_title_x_color=tc,
            axis_title_y_color=tc,
            strip_bg=panel_bg,
            strip_border_color=gc,
            strip_border_lw=0.4,
            strip_text_color=tc,
            subtitle_color=ac,
            caption_color=ac,
            legend_bg=panel_bg,
            legend_frame_color=ac,
            legend_frame_lw=0.3,
            legend_text_color=tc,
            legend_title_weight="bold",
            legend_tick_color=tc,
        )
        if coord == "radial":
            cfg.panel_bg = "none" if panel_ontop else panel_bg
            cfg.panel_ontop = panel_ontop
            cfg.axis_line_y = False
            cfg.axis_ticks_x = False
            cfg.axis_ticks_y = False
            cfg.grid_y_ls = "--"
            cfg.grid_x_ls = "-"
            cfg.axis_text_y_color = ac
        elif coord == "sf":
            gc_sf = _r_color_to_mpl(grid_col or "#2D3561")
            cfg.panel_bg = "none"
            cfg.panel_ontop = True
            cfg.grid_color = gc_sf
            cfg.grid_lw = 0.25
            cfg.grid_ls = "--"
            cfg.axis_line_x = False
            cfg.axis_line_y = False
            cfg.axis_ticks_x = False
            cfg.axis_ticks_y = False
            cfg.axis_text_x_color = ac
            cfg.axis_text_y_color = ac

    elif theme_name == "modern":
        gc, ac, xcol, tc = "#E5E7EB", "#767B85", "#1F2937", "#111827"
        cfg = ThemeConfig(
            name="modern",
            coord=coord,
            key_position=key_position,
            base_size=11.0,
            plot_bg="white",
            panel_bg="white",
            panel_border_color=None,
            panel_border_lw=0.0,
            grid_major_x=False,
            grid_major_y=True,
            grid_color=gc,
            grid_lw=0.5,
            grid_ls="-",
            axis_line_x=True,
            axis_line_y=False,
            axis_line_color=xcol,
            axis_line_lw=0.7,
            axis_ticks_x=True,
            axis_ticks_y=False,
            axis_tick_color=ac,
            axis_tick_lw=0.4,
            text_color=tc,
            axis_text_x_color=tc,
            axis_text_y_color=ac,
            axis_title_x_color=tc,
            axis_title_y_color=ac,
            axis_title_x_weight="bold",
            strip_bg=None,
            strip_border_color=None,
            strip_border_lw=0.0,
            strip_text_color=tc,
            title_align="left",
            title_size_rel=1.4,
            subtitle_color="#4B5563",
            caption_align="right",
            caption_color="#6B7280",
            legend_bg="none",
            legend_frame_color=None,
            legend_frame_lw=0.0,
            legend_text_color=tc,
            legend_title_weight="bold",
            legend_tick_color=ac,
        )
        if coord == "radial":
            cfg.panel_bg = "none" if panel_ontop else "white"
            cfg.panel_ontop = panel_ontop
            cfg.grid_major_x = True
            cfg.grid_lw = 0.4
            cfg.grid_y_ls = "--"
            cfg.grid_x_ls = "-"
            cfg.axis_line_color = gc
            cfg.axis_line_lw = 0.4
            cfg.axis_ticks_x = False
            cfg.axis_text_y_color = "#9CA3AF"
        elif coord == "sf":
            gc_sf = _r_color_to_mpl(grid_col or "#E5E7EB")
            cfg.panel_bg = "none"
            cfg.panel_ontop = True
            cfg.grid_major_x = True
            cfg.grid_color = gc_sf
            cfg.grid_lw = 0.25
            cfg.grid_ls = "--"
            cfg.axis_line_x = False
            cfg.axis_ticks_x = False
            cfg.axis_text_x_color = "#9CA3AF"
            cfg.axis_text_y_color = "#9CA3AF"

    elif theme_name == "soft":
        bg, panel_bg, gc, tc, ac = "#F7F4EF", "#EDEAE3", "#D6D3CB", "#1F2937", "#6B7280"
        cfg = ThemeConfig(
            name="soft",
            coord=coord,
            key_position=key_position,
            base_size=12.0,
            plot_bg=bg,
            panel_bg=panel_bg,
            panel_border_color=None,
            panel_border_lw=0.0,
            grid_major_x=True,
            grid_major_y=True,
            grid_color=gc,
            grid_lw=0.4,
            grid_ls="-",
            axis_line_x=False,
            axis_line_y=False,
            axis_ticks_x=False,
            axis_ticks_y=False,
            text_color=tc,
            axis_text_x_color=ac,
            axis_text_y_color=ac,
            axis_title_x_color=tc,
            axis_title_y_color=tc,
            strip_bg=None,
            strip_border_color=None,
            strip_border_lw=0.0,
            strip_text_color=tc,
            title_align="left",
            title_size_rel=1.3,
            subtitle_color=ac,
            caption_align="right",
            caption_color=ac,
            legend_bg=panel_bg,
            legend_frame_color=gc,
            legend_frame_lw=0.4,
            legend_text_color=tc,
            legend_tick_color=ac,
        )
        if coord == "radial":
            cfg.panel_bg = "none" if panel_ontop else panel_bg
            cfg.panel_ontop = panel_ontop
            cfg.grid_y_ls = "--"
            cfg.grid_x_ls = "-"
            cfg.grid_x_lw = 0.35
            cfg.axis_text_x_color = tc
        elif coord == "sf":
            gc_sf = _r_color_to_mpl(grid_col or "#D6D3CB")
            cfg.panel_bg = "none"
            cfg.panel_ontop = True
            cfg.grid_color = gc_sf
            cfg.grid_lw = 0.25
            cfg.grid_ls = "--"

    else:  # print
        gc, ac, tc, strip_col = "#CCCCCC", "#000000", "#000000", "#E0E0E0"
        cfg = ThemeConfig(
            name="print",
            coord=coord,
            key_position=key_position,
            base_size=11.0,
            plot_bg="white",
            panel_bg="white",
            panel_border_color="#000000",
            panel_border_lw=0.6,
            grid_major_x=False,
            grid_major_y=True,
            grid_color=gc,
            grid_lw=0.4,
            grid_ls="--",
            axis_tick_color=ac,
            axis_tick_lw=0.4,
            text_color=tc,
            axis_text_x_color=tc,
            axis_text_y_color=tc,
            axis_title_x_color=tc,
            axis_title_y_color=tc,
            axis_title_x_weight="bold",
            axis_title_y_weight="bold",
            strip_bg=strip_col,
            strip_border_color="#000000",
            strip_border_lw=0.5,
            strip_text_color=tc,
            title_align="left",
            title_size_rel=1.2,
            subtitle_color="#333333",
            caption_align="right",
            caption_color="#333333",
            legend_bg="white",
            legend_frame_color="#000000",
            legend_frame_lw=0.4,
            legend_text_color=tc,
            legend_title_weight="bold",
            legend_tick_color=tc,
        )
        if coord == "radial":
            cfg.panel_border_color = None
            cfg.panel_bg = "none"
            cfg.panel_ontop = panel_ontop
            cfg.grid_major_x = True
            cfg.grid_x_ls = "-"
            cfg.grid_y_ls = "--"
            cfg.axis_line_x = True
            cfg.axis_line_color = ac
            cfg.axis_line_lw = 0.4
            cfg.axis_ticks_x = False
            cfg.axis_ticks_y = False
            cfg.axis_text_y_color = "#555555"
        elif coord == "sf":
            gc_sf = _r_color_to_mpl(grid_col or "#BBBBBB")
            cfg.panel_bg = "none"
            cfg.panel_ontop = True
            cfg.grid_major_x = True
            cfg.grid_color = gc_sf
            cfg.grid_lw = 0.25
            cfg.grid_ls = "--"
            cfg.panel_border_lw = 0.5
            cfg.axis_ticks_x = False
            cfg.axis_ticks_y = False
            cfg.axis_text_x_color = "#555555"
            cfg.axis_text_y_color = "#555555"

    if "fontsize" in extra and extra["fontsize"] is not None:
        cfg.base_size = float(extra["fontsize"])

    return cfg


def get_theme_cols(cols: Any, theme: str | ThemeConfig | None = "default", type_: str = "seq") -> Any:
    """Return theme-default palette when ``theme != 'default'`` (matching ``get_theme_cols`` in R)."""
    tname = theme.name if isinstance(theme, ThemeConfig) else (theme or "default")
    if tname == "default":
        return cols
    palettes: dict[str, dict[str, Any]] = {
        "modern": {"qual": "observable", "seq": "viridis"},
        "dark": {"qual": "okabeito", "seq": colourOpts("batlow", begin=0.15, end=1.0)},
        "soft": {"qual": "tol.muted", "seq": "lipari"},
        "print": {"qual": colourOpts("grayC", begin=0.1, end=0.9), "seq": colourOpts("grayC", begin=0.1, end=0.9)},
    }
    return palettes[tname][type_]


def get_theme_col_na(col_na: str, theme: str | ThemeConfig | None = "default") -> str:
    tname = theme.name if isinstance(theme, ThemeConfig) else (theme or "default")
    return "black" if tname == "dark" else col_na


def get_theme_map(theme: str | ThemeConfig | None = "default") -> dict[str, Any]:
    tname = theme.name if isinstance(theme, ThemeConfig) else (theme or "default")
    maps = {
        "default": {"fill": "#D9D9D9", "border": "#666666", "grid": "deepskyblue", "lwd": 1.0, "lty": 1, "alpha": 0.5},
        "dark": {"fill": "#2F2F2F", "border": "#555555", "grid": "#3C82F6", "lwd": 0.5, "lty": 1, "alpha": 0.6},
        "modern": {"fill": "#E5E7EB", "border": "#D1D5DB", "grid": "#D1D5DB", "lwd": 0.4, "lty": 1, "alpha": 0.8},
        "soft": {"fill": "#E3DFD7", "border": "#D6D3D1", "grid": "#D6D3D1", "lwd": 0.4, "lty": 1, "alpha": 0.8},
        "print": {"fill": "#F2F2F2", "border": "#000000", "grid": "#999999", "lwd": 1.0, "lty": 1, "alpha": 1.0},
    }
    return maps[tname]


def format_quick_text(text: Any, auto_text: bool = True) -> Any:
    """Format label(s) via ``quickText``."""
    return quickText(text, auto_text=auto_text)


def labs_openair(
    extra_args: dict[str, Any] | None = None,
    auto_text: bool = True,
    x: str | None = None,
    y: str | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    caption: str | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """Resolve plot labels with ``extra_args`` overrides (``xlab``, ``ylab``, etc.) + ``quickText``."""
    extra = extra_args or {}
    defaults = {"x": x, "y": y, "title": title, "subtitle": subtitle, "caption": caption, "tag": tag}
    user_keys = {"x": "xlab", "y": "ylab", "title": "title", "subtitle": "subtitle", "caption": "caption", "tag": "tag"}
    out: dict[str, Any] = {}
    for part, default_val in defaults.items():
        uk = user_keys[part]
        val = extra[uk] if uk in extra else default_val
        out[part] = quickText(val, auto_text=bool(auto_text)) if val is not None else None
    return out


def apply_openair_style(
    fig: Figure,
    axes: mpl.axes.Axes | Sequence[mpl.axes.Axes] | np.ndarray,
    theme: str | ThemeConfig | None = "default",
    coord: str = "cartesian",
    key_position: str = "right",
    extra_args: dict[str, Any] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    caption: str | None = None,
    xlab: str | None = None,
    ylab: str | None = None,
    auto_text: bool = True,
) -> ThemeConfig:
    """Apply ``theme_openair`` styling to a Matplotlib ``Figure`` and its ``Axes``."""
    cfg = theme_openair(theme=theme, coord=coord, key_position=key_position, extra_args=extra_args)
    fig.set_facecolor(cfg.plot_bg)

    if isinstance(axes, mpl.axes.Axes):
        ax_list = [axes]
    elif isinstance(axes, np.ndarray):
        ax_list = [a for a in axes.ravel() if isinstance(a, mpl.axes.Axes)]
    else:
        ax_list = [a for a in axes if isinstance(a, mpl.axes.Axes)]

    for ax in ax_list:
        ax.set_facecolor(cfg.panel_bg)
        ax.set_axisbelow(not cfg.panel_ontop)

        if coord == "radial":
            ax.grid(False)
            if cfg.grid_major_x:
                ax.xaxis.grid(
                    True,
                    color=cfg.grid_x_color or cfg.grid_color,
                    linewidth=cfg.grid_x_lw or cfg.grid_lw,
                    linestyle=cfg.grid_x_ls or cfg.grid_ls,
                )
            if cfg.grid_major_y:
                ax.yaxis.grid(
                    True,
                    color=cfg.grid_y_color or cfg.grid_color,
                    linewidth=cfg.grid_y_lw or cfg.grid_lw,
                    linestyle=cfg.grid_y_ls or cfg.grid_ls,
                )
            if "polar" in ax.spines:
                if cfg.axis_line_x:
                    ax.spines["polar"].set_visible(True)
                    ax.spines["polar"].set_color(cfg.axis_line_color)
                    ax.spines["polar"].set_linewidth(cfg.axis_line_lw)
                else:
                    ax.spines["polar"].set_visible(False)
        else:
            ax.grid(False)
            if cfg.grid_major_x:
                ax.xaxis.grid(
                    True,
                    color=cfg.grid_x_color or cfg.grid_color,
                    linewidth=cfg.grid_x_lw or cfg.grid_lw,
                    linestyle=cfg.grid_x_ls or cfg.grid_ls,
                )
            if cfg.grid_major_y:
                ax.yaxis.grid(
                    True,
                    color=cfg.grid_y_color or cfg.grid_color,
                    linewidth=cfg.grid_y_lw or cfg.grid_lw,
                    linestyle=cfg.grid_y_ls or cfg.grid_ls,
                )

            if cfg.panel_border_color is not None:
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(cfg.panel_border_color)
                    sp.set_linewidth(cfg.panel_border_lw)
            else:
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["bottom"].set_visible(cfg.axis_line_x)
                ax.spines["left"].set_visible(cfg.axis_line_y)
                if cfg.axis_line_x:
                    ax.spines["bottom"].set_color(cfg.axis_line_color)
                    ax.spines["bottom"].set_linewidth(cfg.axis_line_lw)
                if cfg.axis_line_y:
                    ax.spines["left"].set_color(cfg.axis_line_color)
                    ax.spines["left"].set_linewidth(cfg.axis_line_lw)

        ax.tick_params(
            axis="x",
            which="major",
            length=cfg.axis_tick_len if cfg.axis_ticks_x else 0,
            width=cfg.axis_tick_lw,
            color=cfg.axis_tick_color,
            labelcolor=cfg.axis_text_x_color,
            labelsize=cfg.base_size * 0.9,
        )
        ax.tick_params(
            axis="y",
            which="major",
            length=cfg.axis_tick_len if cfg.axis_ticks_y else 0,
            width=cfg.axis_tick_lw,
            color=cfg.axis_tick_color,
            labelcolor=cfg.axis_text_y_color,
            labelsize=cfg.base_size * 0.9,
        )

    labels = labs_openair(
        extra_args=extra_args,
        auto_text=auto_text,
        x=xlab,
        y=ylab,
        title=title,
        subtitle=subtitle,
        caption=caption,
    )

    if ax_list:
        if labels["x"] is not None:
            if len(ax_list) == 1:
                ax_list[0].set_xlabel(
                    labels["x"],
                    color=cfg.axis_title_x_color,
                    fontsize=cfg.base_size,
                    fontweight=cfg.axis_title_x_weight,
                )
            else:
                fig.supxlabel(
                    labels["x"],
                    color=cfg.axis_title_x_color,
                    fontsize=cfg.base_size,
                    fontweight=cfg.axis_title_x_weight,
                )
        if labels["y"] is not None:
            if len(ax_list) == 1:
                ax_list[0].set_ylabel(
                    labels["y"],
                    color=cfg.axis_title_y_color,
                    fontsize=cfg.base_size,
                    fontweight=cfg.axis_title_y_weight,
                )
            else:
                fig.supylabel(
                    labels["y"],
                    color=cfg.axis_title_y_color,
                    fontsize=cfg.base_size,
                    fontweight=cfg.axis_title_y_weight,
                )

    title_x = 0.04 if cfg.title_align == "left" else 0.5
    if labels["title"] is not None:
        y_pos = 0.975 if labels["subtitle"] is not None else 0.965
        fig.suptitle(
            labels["title"],
            x=title_x,
            y=y_pos,
            ha=cfg.title_align,
            color=cfg.text_color,
            fontsize=cfg.base_size * cfg.title_size_rel,
            fontweight="bold",
        )
    if labels["subtitle"] is not None:
        fig.text(
            title_x,
            0.925,
            labels["subtitle"],
            ha=cfg.title_align,
            va="top",
            color=cfg.subtitle_color,
            fontsize=cfg.base_size * cfg.subtitle_size_rel,
        )
    if labels["caption"] is not None:
        cap_x = 0.96 if cfg.caption_align == "right" else 0.5
        fig.text(
            cap_x,
            0.015,
            labels["caption"],
            ha=cfg.caption_align,
            va="bottom",
            color=cfg.caption_color,
            fontsize=cfg.base_size * cfg.caption_size_rel,
        )

    return cfg


_WD_FACET_LAYOUTS: dict[int, tuple[int, int, dict[str, tuple[int, int]]]] = {
    4: (3, 3, {"N": (0, 1), "E": (1, 2), "S": (2, 1), "W": (1, 0)}),
    8: (
        3,
        3,
        {"NW": (0, 0), "N": (0, 1), "NE": (0, 2), "E": (1, 2), "W": (1, 0), "SW": (2, 0), "S": (2, 1), "SE": (2, 2)},
    ),
    16: (
        5,
        5,
        {
            "N": (0, 2), "NNE": (0, 3), "NE": (1, 3), "ENE": (1, 4),
            "E": (2, 4), "ESE": (3, 4), "SE": (3, 3), "SSE": (4, 3),
            "S": (4, 2), "SSW": (4, 1), "SW": (3, 1), "WSW": (3, 0),
            "W": (2, 0), "WNW": (1, 0), "NW": (1, 1), "NNW": (0, 1),
        },
    ),
}


def wind_facet_layout(
    panels: Sequence[str] | None = None,
    resolution: int = 8,
) -> tuple[int, int, dict[str, tuple[int, int]]]:
    """Return ``(nrow, ncol, {wd_label: (row, col)})`` matching ``R/facet_wd.R``."""
    res = int(resolution)
    if res not in _WD_FACET_LAYOUTS:
        raise ValueError(f"`resolution` must be 4, 8, or 16, got {resolution!r}.")
    nrow, ncol, full_map = _WD_FACET_LAYOUTS[res]
    if panels is None:
        return nrow, ncol, dict(full_map)
    for p in panels:
        if p is None or (isinstance(p, float) and math.isnan(p)):
            raise ValueError("Missing wind directions not allowed.")
        if str(p) not in full_map:
            raise ValueError(f"Wind direction not recognised: {p!r}.")
    return nrow, ncol, {str(p): full_map[str(p)] for p in panels}


facet_wd = wind_facet_layout


def _style_strip_title(ax: mpl.axes.Axes, text: str, cfg: ThemeConfig, auto_text: bool = True) -> None:
    label = quickText(text, auto_text=auto_text)
    if cfg.strip_bg is not None or cfg.strip_border_color is not None:
        bbox = {
            "boxstyle": "square,pad=0.28",
            "facecolor": cfg.strip_bg or "none",
            "edgecolor": cfg.strip_border_color or "none",
            "linewidth": cfg.strip_border_lw,
        }
        ax.set_title(
            label,
            color=cfg.strip_text_color,
            fontsize=cfg.base_size * 0.95,
            fontweight="bold",
            pad=8,
            bbox=bbox,
        )
    else:
        ax.set_title(
            label,
            color=cfg.strip_text_color,
            fontsize=cfg.base_size * 0.95,
            fontweight="bold",
            pad=6,
        )


def create_facet_figure(
    panels: Sequence[Any] | None = None,
    nrow: int | None = None,
    ncol: int | None = None,
    wd_layout: bool = False,
    wd_res: int = 8,
    coord: str = "cartesian",
    theme: str | ThemeConfig | None = "default",
    key_position: str = "right",
    figsize: tuple[float, float] | None = None,
    sharex: bool = True,
    sharey: bool = True,
    extra_args: dict[str, Any] | None = None,
    auto_text: bool = True,
) -> tuple[Figure, dict[Any, mpl.axes.Axes], ThemeConfig]:
    """Create a non-interactive Matplotlib ``Figure`` and panel mapping for openair plots."""
    panel_list = ["default"] if panels is None or len(panels) == 0 else list(panels)
    n_panels = len(panel_list)
    subplot_kw: dict[str, Any] = {"projection": "polar"} if coord == "radial" else {}

    if wd_layout and n_panels > 1:
        r_count, c_count, pos_map = wind_facet_layout(panel_list, resolution=wd_res)
    else:
        if nrow is None and ncol is None:
            c_count = 1 if n_panels == 1 else math.ceil(math.sqrt(n_panels))
            r_count = math.ceil(n_panels / c_count)
        elif ncol is not None and nrow is None:
            c_count = int(ncol)
            r_count = math.ceil(n_panels / c_count)
        elif nrow is not None and ncol is None:
            r_count = int(nrow)
            c_count = math.ceil(n_panels / r_count)
        else:
            r_count, c_count = int(nrow), int(ncol)  # type: ignore[arg-type]
        pos_map = {p: (idx // c_count, idx % c_count) for idx, p in enumerate(panel_list)}

    if figsize is None:
        if n_panels == 1:
            figsize = (6.5, 5.5)
        else:
            figsize = (max(4.0, c_count * 3.1), max(3.6, r_count * 2.9))

    fig = Figure(figsize=figsize, dpi=120, layout="constrained")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(r_count, c_count)

    axes_map: dict[Any, mpl.axes.Axes] = {}
    first_ax: mpl.axes.Axes | None = None
    for p in panel_list:
        r_idx, c_idx = pos_map[p]
        kw = dict(subplot_kw)
        if first_ax is not None and coord != "radial":
            if sharex:
                kw["sharex"] = first_ax
            if sharey:
                kw["sharey"] = first_ax
        ax = fig.add_subplot(gs[r_idx, c_idx], **kw)
        if first_ax is None:
            first_ax = ax
        if coord == "radial":
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
        axes_map[p] = ax

    cfg = apply_openair_style(
        fig,
        list(axes_map.values()),
        theme=theme,
        coord=coord,
        key_position=key_position,
        extra_args=extra_args,
        auto_text=auto_text,
    )

    if n_panels > 1 or (n_panels == 1 and panels is not None and panel_list[0] != "default"):
        for p, ax in axes_map.items():
            _style_strip_title(ax, str(p), cfg, auto_text=auto_text)

    return fig, axes_map, cfg


def _coerce_ref_intercepts(intercept: Any, axis_type: str, tz: str | None = None) -> list[Any]:
    vals = list(intercept) if isinstance(intercept, (list, tuple, np.ndarray, pd.Series)) else [intercept]
    if axis_type == "numeric":
        return [float(v) for v in vals]
    if axis_type in ("datetime", "date"):
        out = []
        for v in vals:
            ts = pd.Timestamp(v)
            if axis_type == "datetime" and ts.tzinfo is None and tz is not None:
                ts = ts.tz_localize(tz)
            out.append(mdates.date2num(ts.to_pydatetime()))
        return out
    return vals


def add_ref_lines(
    ax: mpl.axes.Axes,
    ref: Any,
    which: str = "y",
    axis_type: str = "numeric",
    tz: str | None = None,
) -> list[Any]:
    """Port of ``layer_ref`` from ``refOpts.R`` onto a Matplotlib ``Axes``."""
    if ref is None:
        return []
    if which not in ("x", "y"):
        raise ValueError(f"`which` must be 'x' or 'y', got {which!r}.")

    opts = dict(ref) if isinstance(ref, dict) else refOpts(intercept=ref)
    method = opts.get("method") or "line"
    raw_intercept = opts.get("intercept")
    if raw_intercept is None:
        raw_intercept = opts.get("h") if which == "y" else opts.get("v")
    if raw_intercept is None:
        return []

    intercepts = _coerce_ref_intercepts(raw_intercept, axis_type=axis_type, tz=tz)
    n = len(intercepts)
    if method == "band" and n % 2 != 0:
        raise ValueError("`refOpts` requires an even number of `intercept` values when `method='band'`.")

    n_needed = n // 2 if method == "band" else n

    def _recycle(val: Any, default: Any) -> list[Any]:
        v = default if val is None else val
        seq = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
        return [seq[i % len(seq)] for i in range(n_needed)]

    alphas = _recycle(opts.get("alpha"), 0.1 if method == "band" else 1.0)
    colours = [_r_color_to_mpl(c) for c in _recycle(opts.get("colour") or opts.get("col"), "black")]
    linetypes = [resolve_linetype(lt) for lt in _recycle(opts.get("linetype") or opts.get("lty"), 1)]
    linewidths = _recycle(opts.get("linewidth") or opts.get("lwd"), 0.0 if method == "band" else 0.6)
    label_sizes = _recycle(opts.get("label_size"), 10.0)
    label_colours = [
        _r_color_to_mpl(c)
        for c in _recycle(opts.get("label_colour") or opts.get("colour") or opts.get("col"), "black")
    ]

    raw_label = opts.get("label")
    labels: list[str] | None = None
    if raw_label is not None:
        labels = [raw_label] if isinstance(raw_label, str) else list(raw_label)
        if len(labels) != n_needed:
            raise ValueError("One `label` needed per reference line or band pair.")

    artists: list[Any] = []
    label_positions: list[float] = []
    if method == "band":
        for i in range(n_needed):
            lo, hi = intercepts[2 * i], intercepts[2 * i + 1]
            fn = ax.axvspan if which == "x" else ax.axhspan
            art = fn(
                lo,
                hi,
                alpha=float(alphas[i]),
                facecolor=colours[i],
                edgecolor=colours[i] if float(linewidths[i]) > 0 else "none",
                linestyle=linetypes[i],
                linewidth=float(linewidths[i]),
                zorder=1,
            )
            artists.append(art)
            label_positions.append(lo + (hi - lo) / 2.0)
    else:
        for i in range(n_needed):
            val = intercepts[i]
            fn = ax.axvline if which == "x" else ax.axhline
            art = fn(
                val,
                alpha=float(alphas[i]),
                color=colours[i],
                linestyle=linetypes[i],
                linewidth=float(linewidths[i]),
                zorder=2,
            )
            artists.append(art)
            label_positions.append(val)

    if labels is not None:
        for i, txt in enumerate(labels):
            if which == "y":
                t = ax.annotate(
                    txt,
                    xy=(1.0, label_positions[i]),
                    xycoords=("axes fraction", "data"),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    fontsize=float(label_sizes[i]),
                    color=label_colours[i],
                )
            else:
                t = ax.annotate(
                    txt,
                    xy=(label_positions[i], 1.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, 4),
                    textcoords="offset points",
                    va="bottom",
                    ha="center",
                    fontsize=float(label_sizes[i]),
                    color=label_colours[i],
                )
            artists.append(t)

    return artists


def add_openair_colorbar(
    fig: Figure,
    mappable: mpl.cm.ScalarMappable,
    axes: Any = None,
    key_position: str = "right",
    title: str | None = None,
    breaks: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    theme: str | ThemeConfig | None = "default",
    auto_text: bool = True,
    **kwargs: Any,
) -> mpl.colorbar.Colorbar | None:
    """Create a styled Matplotlib colorbar positioned according to ``key_position``."""
    pos = check_key_position(key_position)
    if pos == "none":
        return None
    cfg = theme_openair(theme=theme, key_position=pos)
    orientation = "horizontal" if pos in ("top", "bottom") else "vertical"

    cb = fig.colorbar(
        mappable,
        ax=axes,
        location=pos,
        orientation=orientation,
        fraction=kwargs.pop("fraction", 0.045),
        pad=kwargs.pop("pad", 0.04),
        aspect=kwargs.pop("aspect", 24),
        **kwargs,
    )
    if breaks is not None:
        cb.set_ticks(list(breaks))
    if labels is not None:
        cb.set_ticklabels(list(labels))

    cb.ax.tick_params(
        colors=cfg.legend_text_color,
        color=cfg.legend_tick_color,
        labelsize=cfg.base_size * 0.85,
    )
    if cfg.legend_frame_color is not None:
        cb.outline.set_visible(True)
        cb.outline.set_edgecolor(cfg.legend_frame_color)
        cb.outline.set_linewidth(cfg.legend_frame_lw)
    else:
        cb.outline.set_visible(False)

    if title is not None:
        cb.set_label(
            quickText(title, auto_text=auto_text),
            color=cfg.legend_text_color,
            fontsize=cfg.base_size * 0.95,
            fontweight=cfg.legend_title_weight,
        )
    return cb


def add_openair_legend(
    fig: Figure,
    handles: Sequence[Any],
    labels: Sequence[str],
    ax: mpl.axes.Axes | None = None,
    key_position: str = "right",
    title: str | None = None,
    reverse: bool = False,
    ncol: int | None = None,
    theme: str | ThemeConfig | None = "default",
    auto_text: bool = True,
    **kwargs: Any,
) -> mpl.legend.Legend | None:
    """Create a styled categorical legend matching ``guide_openair``."""
    pos = check_key_position(key_position)
    if pos == "none":
        return None
    cfg = theme_openair(theme=theme, key_position=pos)
    is_side = pos in ("left", "right")

    h_list = list(handles)
    l_list = [quickText(lbl, auto_text=auto_text) for lbl in labels]
    if reverse and is_side:
        h_list = h_list[::-1]
        l_list = l_list[::-1]

    if ncol is None:
        ncol = 1 if is_side else max(1, min(len(h_list), 6))

    loc_map = {
        "right": ("center left", (1.02, 0.5)),
        "left": ("center right", (-0.08, 0.5)),
        "top": ("lower center", (0.5, 1.04)),
        "bottom": ("upper center", (0.5, -0.14)),
    }
    loc, anchor = loc_map[pos]
    target = ax if ax is not None else fig

    leg_kw: dict[str, Any] = {
        "loc": loc,
        "ncol": ncol,
        "title": quickText(title, auto_text=auto_text) if title is not None else None,
        "frameon": cfg.legend_frame_color is not None,
        "fontsize": cfg.base_size * 0.85,
        "title_fontsize": cfg.base_size * 0.95,
    }
    if ax is not None:
        leg_kw["bbox_to_anchor"] = kwargs.pop("bbox_to_anchor", anchor)
    else:
        leg_kw["loc"] = f"outside {pos}"
    leg_kw.update(kwargs)

    leg = target.legend(h_list, l_list, **leg_kw)
    if cfg.legend_frame_color is not None:
        frame = leg.get_frame()
        frame.set_facecolor(cfg.legend_bg if cfg.legend_bg != "none" else "white")
        frame.set_edgecolor(cfg.legend_frame_color)
        frame.set_linewidth(cfg.legend_frame_lw)
    for txt in leg.get_texts():
        txt.set_color(cfg.legend_text_color)
    if leg.get_title() is not None:
        leg.get_title().set_color(cfg.legend_text_color)
        leg.get_title().set_fontweight(cfg.legend_title_weight)
    return leg


def resolve_compass_points(points: int | None = None) -> int:
    """Validate compass point resolution (``0``, ``4``, ``8``, or ``16``)."""
    pts = 4 if points is None else int(points)
    if pts not in (0, 4, 8, 16):
        raise ValueError(f"`compass_points` must be one of (0, 4, 8, 16), got {points!r}.")
    return pts


def annotate_compass_points(
    ax: mpl.axes.Axes,
    size: float = 10.0,
    theme: str | ThemeConfig | None = "default",
    labels: Sequence[str] = ("N", "E", "S", "W"),
    points: int | None = None,
) -> None:
    """Configure polar theta ticks and labels for compass bearings."""
    pts = resolve_compass_points(points)
    if pts == 0:
        ax.set_xticks([])
        return

    all_16 = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]
    step = 360.0 / pts
    angles_deg = [i * step for i in range(pts)]
    thetas = [math.radians(a) for a in angles_deg]
    if pts == 4:
        tick_labels = list(labels[:4])
    else:
        lbl_map = {0: labels[0], 90: labels[1], 180: labels[2], 270: labels[3]}
        tick_labels = [lbl_map.get(int(round(a)), all_16[int(round(a / 22.5))]) for a in angles_deg]

    tname = theme.name if isinstance(theme, ThemeConfig) else (theme or "default")
    colour = "white" if tname == "dark" else "black"
    ax.set_xticks(thetas)
    ax.set_xticklabels(tick_labels, fontsize=size, fontweight="bold", color=colour)


__all__ = [
    "ThemeConfig",
    "theme_openair",
    "apply_openair_style",
    "create_facet_figure",
    "add_ref_lines",
    "format_quick_text",
    "wind_facet_layout",
    "facet_wd",
    "add_openair_colorbar",
    "add_openair_legend",
    "get_theme_cols",
    "get_theme_col_na",
    "get_theme_map",
    "labs_openair",
    "resolve_compass_points",
    "annotate_compass_points",
    "resolve_linetype",
]
