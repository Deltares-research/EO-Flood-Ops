# EO-Flood-Ops

EO-Flood-Ops is a Python package for data-driven flood inundation modelling,
combining Earth observation (EO) imagery and water levels to estimate flood
extent and, depending on the model, water depth.

## Models

The package supports three complementary approaches:

- **Thresholding:** Computes flood inundation **extent**.
- **Manifold:** Computes both inundation **extent** and **depth**, providing
  an alternative to hydraulic flood modelling.
- **FIER:** Reconstructs inundation **extent** from satellite-derived flood
  patterns and gauge water levels using REOF analysis.

### Thresholding

The thresholding model predicts wet/dry flood extent from water levels. Use
the [`ThresholdingModel`](src/eo_flood_ops/thresholding_model.py) class to
train and save a model.

### Manifold

The manifold model estimates both flood extent and water depth. Use the
[`ManifoldModel`](src/eo_flood_ops/manifold_model.py) class to train and save
a model.

The thresholding and manifold approaches were originally developed by Google; see
[Nevo et al. (2022)](https://hess.copernicus.org/articles/26/4013/2022/).
Their original code is licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

### FIER

**Forecasting Inundation Extents using REOF** (FIER) is a data-driven method
that uses rotated empirical orthogonal function (REOF) analysis to identify
recurring inundation patterns. This repository provides a Python implementation
based on [Chang et al. (2020)](https://doi.org/10.1016/j.rse.2020.111732) and
[Markert et al. (2026)](https://doi.org/10.5194/hess-30-459-2026).

The implementation extracts spatial patterns from historical flood maps,
matches retained modes to gauge water levels, and fits a polynomial for each
mode. For new water levels, it reconstructs a continuous inundation score and
classifies it using a calibrated threshold. Observed levels can be used for
reconstruction; forecast levels can be used to predict future extents. FIER
produces **extent, not water depth**.

The threshold maximizes pooled water-class F1 over the training images, with
an optional mask to exclude areas such as the ocean. This is an in-sample
calibration score, not independent validation. See the
[Hoi An notebook](notebooks/06_test_fier.ipynb) for data preparation, training,
calibration, and export of the model, threshold, and ocean mask to NetCDF.

## Features

- **Data preparation:** Process, clip and mask geospatial imagery and prepare
  water-level time series.
- **Model training:** Train flood models using historical water levels and
  satellite-derived flood maps.
- **Model persistence and inference:** Save trained models and generate
  time series of flood maps from water-level inputs.
- **Executable generation:** Build a standalone Windows executable for
  running trained models.

## Installation

### Development installation

1. **Clone the repository:**

```bash
git clone https://github.com/Deltares-research/EO-Flood-Ops.git
cd EO-Flood-Ops
```

2. **Create the environment**, using uv (recommended):

```bash
uv sync
```

   Or use Python:

   ```bash
   python -m venv .venv
   ```

   Activate it with `.venv\Scripts\activate` on Windows or
   `source .venv/bin/activate` on Linux/macOS.

3. **Install the package in editable mode:**

   ```bash
   uv pip install -e .
   ```

   Or, in the activated Python virtual environment:

   ```bash
   pip install -e .
   ```

See [pyproject.toml](pyproject.toml) for the Python requirement and dependencies.

## Running a model

From the repository root, run [scripts/run_model.py](scripts/run_model.py):

```bash
python scripts/run_model.py --input water_levels.csv --model trained_model.nc --output results
```

- `--input`: Delft-FEWS water-level CSV.
- `--model`: FIER NetCDF (`.nc`) or a **trusted** thresholding/manifold pickle
  (`.pkl` or `.pickle`).
- `--output`: output directory. The runner writes one NetCDF containing a map
  per timestamp.
- `--threshold`: optional FIER wet/dry threshold override; required if the
  model does not contain `best_threshold`.

The FEWS CSV has two header rows, followed by water-level observations:

| GMT+7 | ID1 | ID6 |
|---|---|---|
| | H.obs | H.obs |
| 2023-11-14 01:00:00 | 1.12 | 1.03 |
| 2023-11-14 02:00:00 | 1.15 | 1.05 |

The first row contains the GMT offset and station IDs; the second contains
measurement labels. Times are converted to UTC and `-999` is treated as
missing.

- **FIER:** The runner selects all stations required by the model by ID and
  ignores extra columns. Each required reading must be finite; the runner does
  not interpolate missing values.
- **Thresholding and manifold:** Supply exactly one gauge, matching the
  station used for training. Missing readings are skipped. The runner currently
  uses a hard-coded Hoi An grid for these models.

FIER output is `wet_dry` (`0` = dry, `1` = wet, `NaN` = NoData) on the
trained grid. A saved ocean mask excludes its `True` cells. The model's CRS
and transform are preserved when present; a missing transform is derived
from regular spatial coordinates. Output remains in the native projection.

## Windows executable

From the repository root, build with the project environment active:

```powershell
python -m PyInstaller --clean eo_flood_ops_model.spec
```

Run the resulting executable with the same arguments:

```powershell
.\dist\eo_flood_ops_model.exe --input water_levels.csv --model trained_model.nc --output results
```

The input CSV and model are supplied separately and are not bundled. Before
deployment, compare the executable's output against the Python runner using a
small input, and test it on a machine without the project environment.

## Project structure

```text
EO-Flood-Ops/
├── src/eo_flood_ops/     # Model implementations and geospatial utilities
├── notebooks/            # Training and validation examples
├── scripts/run_model.py  # Model runner
├── eo_flood_ops_model.spec
└── pyproject.toml
```
