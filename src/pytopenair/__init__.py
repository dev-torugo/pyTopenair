"""pytopenair: 1:1 Python port of the R openair package."""

from __future__ import annotations

from pytopenair.core.colors import openColors, openColours, openSchemes
from pytopenair.core.generics import OpenairResult, is_openair, results
from pytopenair.core.kernels import distAngle, distEuclid
from pytopenair.core.opts import (
    breakOpts,
    colorOpts,
    colourOpts,
    quickText,
    refOpts,
    windflowOpts,
)
from pytopenair.data import load_mydata, mydata
from pytopenair.importers import (
    importADMS,
    importAQE,
    importAURN,
    importEurope,
    importImperial,
    importKCL,
    importLocal,
    importMeta,
    importNI,
    importSAQN,
    importTraj,
    importUKAQ,
    importWAQN,
)
from pytopenair.plots import (
    TaylorDiagram,
    TheilSen,
    calendarPlot,
    conditionalEval,
    conditionalQuantile,
    corPlot,
    distPlot,
    percentileRose,
    polarAnnulus,
    polarCluster,
    polarDiff,
    polarFreq,
    polarPlot,
    pollutionRose,
    scatterPlot,
    smoothTrend,
    timePlot,
    timeProp,
    timeVariation,
    trajCluster,
    trajLevel,
    trajPlot,
    trendLevel,
    variationPlot,
    windRose,
)
from pytopenair.stats import (
    aqStats,
    bootMeanDF,
    calcPercentile,
    modStats,
    runRegression,
)
from pytopenair.utils import (
    GaussianSmooth,
    WhittakerSmooth,
    binData,
    cutData,
    datePad,
    kzFilter,
    kzaFilter,
    rollingMean,
    rollingQuantile,
    selectByDate,
    selectRunning,
    splitByDate,
    timeAverage,
)

__all__ = [
    "GaussianSmooth",
    "OpenairResult",
    "TaylorDiagram",
    "TheilSen",
    "WhittakerSmooth",
    "aqStats",
    "binData",
    "bootMeanDF",
    "breakOpts",
    "calcPercentile",
    "calendarPlot",
    "colorOpts",
    "colourOpts",
    "conditionalEval",
    "conditionalQuantile",
    "corPlot",
    "cutData",
    "datePad",
    "distAngle",
    "distEuclid",
    "distPlot",
    "importADMS",
    "importAQE",
    "importAURN",
    "importEurope",
    "importImperial",
    "importKCL",
    "importLocal",
    "importMeta",
    "importNI",
    "importSAQN",
    "importTraj",
    "importUKAQ",
    "importWAQN",
    "is_openair",
    "kzFilter",
    "kzaFilter",
    "load_mydata",
    "modStats",
    "mydata",
    "openColors",
    "openColours",
    "openSchemes",
    "percentileRose",
    "polarAnnulus",
    "polarCluster",
    "polarDiff",
    "polarFreq",
    "polarPlot",
    "pollutionRose",
    "quickText",
    "refOpts",
    "results",
    "rollingMean",
    "rollingQuantile",
    "runRegression",
    "scatterPlot",
    "selectByDate",
    "selectRunning",
    "smoothTrend",
    "splitByDate",
    "timeAverage",
    "timePlot",
    "timeProp",
    "timeVariation",
    "trajCluster",
    "trajLevel",
    "trajPlot",
    "trendLevel",
    "variationPlot",
    "OpenairExplorer",
    "explore",
    "generate_marimo_app",
    "metaMap",
    "polarMap",
    "polarPlot3D",
    "rasterScatter",
    "to_map",
    "to_plotly",
    "trajMap",
    "trajPlot3D",
    "windRose",
    "windflowOpts",
]

_INTERACTIVE_EXPORTS = {
    "OpenairExplorer": "pytopenair.interactive.explorer",
    "explore": "pytopenair.interactive.explorer",
    "generate_marimo_app": "pytopenair.interactive.explorer",
    "metaMap": "pytopenair.interactive.geo_maps",
    "polarMap": "pytopenair.interactive.geo_maps",
    "polarPlot3D": "pytopenair.interactive.plotly_backend",
    "rasterScatter": "pytopenair.interactive.density_3d",
    "to_map": "pytopenair.interactive.geo_maps",
    "to_plotly": "pytopenair.interactive.plotly_backend",
    "trajMap": "pytopenair.interactive.geo_maps",
    "trajPlot3D": "pytopenair.interactive.density_3d",
}


def __getattr__(name: str):
    mod_path = _INTERACTIVE_EXPORTS.get(name)
    if mod_path is not None:
        import importlib

        mod = importlib.import_module(mod_path)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__version__ = "3.2.0"
