"""Plotting functions."""

from __future__ import annotations

from pytopenair.plots.calendar_plot import calendarPlot
from pytopenair.plots.conditional_eval import conditionalEval
from pytopenair.plots.dist_cor import corPlot, distPlot
from pytopenair.plots.eval_plots import TaylorDiagram, conditionalQuantile
from pytopenair.plots.polar_extras import (
    percentileRose,
    polarAnnulus,
    polarCluster,
    polarDiff,
    polarFreq,
)
from pytopenair.plots.polar_plot import polarPlot
from pytopenair.plots.scatter_plot import scatterPlot
from pytopenair.plots.time_plot import timePlot, timeProp
from pytopenair.plots.time_variation import timeVariation, variationPlot
from pytopenair.plots.traj_plots import trajCluster, trajLevel, trajPlot
from pytopenair.plots.trend import TheilSen, smoothTrend, trendLevel
from pytopenair.plots.wind_rose import pollutionRose, windRose

__all__ = [
    "TaylorDiagram",
    "TheilSen",
    "calendarPlot",
    "conditionalEval",
    "conditionalQuantile",
    "corPlot",
    "distPlot",
    "percentileRose",
    "polarAnnulus",
    "polarCluster",
    "polarDiff",
    "polarFreq",
    "polarPlot",
    "pollutionRose",
    "scatterPlot",
    "smoothTrend",
    "timePlot",
    "timeProp",
    "timeVariation",
    "trajCluster",
    "trajLevel",
    "trajPlot",
    "trendLevel",
    "variationPlot",
    "windRose",
]
