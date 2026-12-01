"""Verify 1:1 public API parity against R openair::getNamespaceExports."""

from __future__ import annotations

import pytopenair
from tests.conftest import r_json

_EXPECTED_67_EXPORTS = [
    "GaussianSmooth", "TaylorDiagram", "TheilSen", "WhittakerSmooth", "aqStats",
    "binData", "bootMeanDF", "breakOpts", "calcPercentile", "calendarPlot",
    "colorOpts", "colourOpts", "conditionalEval", "conditionalQuantile", "corPlot",
    "cutData", "datePad", "distAngle", "distEuclid", "distPlot",
    "importADMS", "importAQE", "importAURN", "importEurope", "importImperial",
    "importKCL", "importLocal", "importMeta", "importNI", "importSAQN",
    "importTraj", "importUKAQ", "importWAQN", "kzFilter", "kzaFilter",
    "modStats", "openColors", "openColours", "openSchemes", "percentileRose",
    "polarAnnulus", "polarCluster", "polarDiff", "polarFreq", "polarPlot",
    "pollutionRose", "quickText", "refOpts", "rollingMean", "rollingQuantile",
    "runRegression", "scatterPlot", "selectByDate", "selectRunning", "smoothTrend",
    "splitByDate", "timeAverage", "timePlot", "timeProp", "timeVariation",
    "trajCluster", "trajLevel", "trajPlot", "trendLevel", "variationPlot",
    "windRose", "windflowOpts",
]


def test_expected_67_exports_exist():
    assert len(_EXPECTED_67_EXPORTS) == 67
    missing = [name for name in _EXPECTED_67_EXPORTS if not hasattr(pytopenair, name)]
    assert missing == [], f"Missing exports in pytopenair: {missing}"
    non_callable = [name for name in _EXPECTED_67_EXPORTS if not callable(getattr(pytopenair, name))]
    assert non_callable == [], f"Non-callable exports: {non_callable}"


def test_all_r_namespace_exports_exist():
    r_exports = r_json('cat(.pyoa_to_json(sort(getNamespaceExports("openair"))))')
    assert sorted(r_exports) == sorted(_EXPECTED_67_EXPORTS)


def test_package_data_and_generics_exported():
    assert hasattr(pytopenair, "mydata")
    assert hasattr(pytopenair, "load_mydata")
    assert hasattr(pytopenair, "OpenairResult")
    assert hasattr(pytopenair, "results")
    assert pytopenair.mydata.shape == (65533, 10)


def test_interactive_exports_available():
    for name in [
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
    ]:
        assert hasattr(pytopenair, name), f"Missing interactive export: {name}"
