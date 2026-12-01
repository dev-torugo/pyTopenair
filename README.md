# pyTopenair

1:1 Python port of the R [`openair`](https://github.com/openair-project/openair) (`3.2.0`) package for air pollution, meteorological, and dispersion model data analysis.

- **Package / Repository**: `pyTopenair`
- **Python import**: `import pytopenair as oa`
- **Coverage**: All **67 exported functions** from R `openair`, the built-in `mydata` dataset (`65533 × 10`), and pure-Python ports of all 9 C++ `Rcpp` computational kernels.

## Installation

```bash
pip install git+https://github.com/dev-torugo/pyTopenair.git
```

For local development with `uv`:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,interactive]"
.venv/bin/pytest
```

Or install with interactive/3D/geospatial extras (`plotly`, `folium`, `pydeck`):

```bash
pip install "pyTopenair[interactive] @ git+https://github.com/dev-torugo/pyTopenair.git"
```

## Quick Start

```python
import pytopenair as oa

# Built-in Marylebone Road dataset (1998-2005)
df = oa.selectByDate(oa.mydata, year=2003)

# Time averaging and data conditioning
daily = oa.timeAverage(df, avg_time="day")
seasonal = oa.cutData(daily, type="season")

# Air quality statistics and plotting
stats = oa.aqStats(df, pollutant="no2")
res = oa.windRose(df)
res.save("wind_rose.png", dpi=150)
```

> **Parameter convention**: R parameter names containing dots use underscores in Python (e.g. `avg.time` → `avg_time`, `data.thresh` → `data_thresh`, `key.position` → `key_position`).

## Implemented Modules (`pytopenair`)

- **Core & Palettes**: `OpenairResult`, `results`, `is_openair`, `openColours`, `openColors`, `openSchemes` (104 schemes), `colourOpts`, `colorOpts`, `breakOpts`, `refOpts`, `windflowOpts`, `quickText`
- **Data & Smoothing Utilities**: `cutData`, `datePad`, `selectByDate`, `splitByDate`, `selectRunning`, `timeAverage`, `binData`, `bootMeanDF`, `rollingMean`, `rollingQuantile`, `GaussianSmooth`, `WhittakerSmooth`, `kzFilter`, `kzaFilter`
- **Statistics & Regression**: `aqStats`, `modStats`, `calcPercentile`, `runRegression`
- **Importers (13)**: `importADMS`, `importMeta`, `importUKAQ`, `importAURN`, `importAQE`, `importKCL`, `importLocal`, `importNI`, `importSAQN`, `importWAQN`, `importImperial`, `importEurope`, `importTraj` (with pure-Python `.rds`/`.RData` XDR parser)
- **Visualizations (22)**: `windRose`, `pollutionRose`, `polarPlot`, `polarFreq`, `polarAnnulus`, `polarCluster`, `polarDiff`, `percentileRose`, `timePlot`, `timeProp`, `timeVariation`, `variationPlot`, `TheilSen`, `smoothTrend`, `trendLevel`, `calendarPlot`, `scatterPlot`, `distPlot`, `corPlot`, `TaylorDiagram`, `conditionalQuantile`, `conditionalEval`, `trajPlot`, `trajLevel`, `trajCluster`
- **Python-Native Interactive, 3D & Geospatial Extensions**:
  - `res.to_plotly(view_3d=...)` / `oa.to_plotly(...)` & `oa.polarPlot3D(...)` (interactive Plotly 2D/3D charts across all 22+ plot types)
  - `res.to_map(animate=..., backend="folium"|"pydeck")`, `oa.trajMap(...)`, `oa.metaMap(...)`, `oa.polarMap(...)` (Leaflet/Folium animated maps, Deck.gl 3D layers, georeferenced station polar/wind roses)
  - `oa.rasterScatter(...)` & `oa.trajPlot3D(...)` (high-density vectorized 2D scatter binning for large datasets + 3D altitude/pressure trajectories)
  - `oa.explore(...)` & `oa.generate_marimo_app(...)` (self-contained HTML/JS reactive explorer dashboard & Marimo notebook generator)
- **Trajectory Distance Helpers**: `distEuclid`, `distAngle`

## License

MIT — inspired by and ported from [`openair`](https://github.com/openair-project/openair) by David Carslaw, Jack Davison, and Karl Ropkins.
