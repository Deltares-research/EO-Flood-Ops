# EO-Flood-Ops
A Python package for **flood modeling** that uses Earth Observation (EO) imagery and gauge water levels to map inundation.

EO-Flood-Ops provides tools to process satellite imagery, particularly **SAR data**, to detect and map flood extents and depths.  
It is suitable for both **research** and **operational flood monitoring** applications.


## Overview

This package supports three flood modeling approaches:

- **Thresholding Model:** Computes flood inundation extent.  
- **Manifold Model:** Computes both inundation **extent** and **depth**, providing an alternative to hydraulic flood modeling.  
- **FIER:** Reconstructs flood **extent**, not depth, from water levels at one or more gauges. It learns recurring spatial patterns from historical satellite flood maps and uses new gauge readings to estimate which pixels are wet, even when no new image is available.

The **thresholding and manifold models** were originally developed by Google and are described in [Nevo et al., 2022](https://hess.copernicus.org/articles/26/4013/2022/hess-26-4013-2022.html). Their original code is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).

EO-Flood-Ops provides tools to **prepare all necessary datasets** — including water levels, DEMs, and satellite-derived flood extents — for training the models. The package also demonstrates how to **apply these models operationally** to generate flood extent predictions.

## Features

- **Geospatial utilities**: Tools for processing GeoTIFF files, clipping, masking, and generating time series data
- **Model training**: Data preparation, automated learning and training of models based on water levels and EO-derived flood maps
- **Model persistence**: Save and load trained models for operational deployment
- **Executable generation**: Build standalone executables for deployment in production environments

## Installation

### Development Installation

1. Clone the repository:
```bash
git clone https://github.com/Deltares-research/EO-Flood-Ops.git
cd EO-Flood-Ops
```

2. Create and activate a virtual environment (recommended):
```bash
# Using uv (recommended)
uv sync

# Or using standard Python
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac
```

3. Install the package with dependencies:
```bash
# Using uv (faster)
uv pip install -e .

# Or using pip
pip install -e .
```

## Usage

### Training a model

Choose the training workflow for your model:

- **Thresholding Model:** Use the `ThresholdingModel` class from `eo_flood_ops.thresholding_model`.  
- **Manifold Model:** Use the `ManifoldModel` class from `eo_flood_ops.manifold_model`.
- **FIER:** Follow the [Hoi An training notebook](notebooks/06_test_fier.ipynb) with historical wet/dry maps and overlapping gauge records. The [FIER module](src/eo_flood_ops/fier.py) extracts spatial patterns using rotated empirical orthogonal functions (REOF), matches each retained pattern to a gauge, and fits a polynomial relating its strength to water level. Calibration selects the wet/dry threshold that maximizes water-class F1 across the training observations. The notebook saves the fitted model, threshold, and ocean mask together in NetCDF for use by the runner.

Data required for model training — such as **water levels**, **satellite-derived flood extents**, and **digital elevation models (DEM)** — can be prepared using the utility functions available in `eo_flood_ops.general_utils`.

> Note: A generic model training function is currently under development (WIP).

For examples on how to train and use the models, please refer to the **notebooks** section of this repository.


### Running a model

Use [the model runner](scripts/run_model.py) for thresholding, manifold, or FIER inference:

```bash
python scripts/run_model.py \
    --input path/to/input_water_level_data.csv \
    --model path/to/trained_model.nc \
    --output path/to/output_directory
```
**Arguments:**
- `--input`: Path to the input water level data (CSV format)
- `--model`: FIER NetCDF (`.nc`) or a trusted thresholding/manifold pickle (`.pkl`, `.pickle`).
- `--output`: Directory for `output_<model stem>.nc` (FIER) or `output_<station>.nc` (pickles).
- `--threshold`: Optional FIER cutoff override; required if the model has no scalar `best_threshold`.

Note that the input CSV file can be exported from **Delft-FEWS** and must follow this structure:

| GMT+7 | ID6     |
|-------|---------|
|       | H.obs   |
| 2023-11-14 01:00:00 | 1.12 |
| 2023-11-14 02:00:00 | 1.03 |


where:
- The first row specifies the GMT offset and one station ID per column.
- The second row contains the column headers (`H.obs` = observed water level).  
- Subsequent rows contain timestamped water level observations.  

The reader keeps all gauge columns as `water_level(time, site)` in UTC and treats `-999` as missing.

- **Thresholding and manifold (pickle):** Supply exactly one gauge column for the
  station the model was trained on. The runner skips missing readings and rejects
  multi-gauge CSVs rather than choosing the first column.
- **FIER (NetCDF):** Pass the full CSV. The runner selects the station IDs stored
  in the model by name, regardless of column order, and ignores extra gauges.
  Every required station must have a finite reading at every timestamp; the
  runner does not interpolate. To limit candidate stations **during training**,
  use e.g. `da_water.sel(site=["ID1", "ID2", "ID6", "ID7"])` before fitting.
  No station filter is needed at inference.

FIER writes `wet_dry` on the trained grid
(0 = land, 1 = water, NaN = NoData); a stored boolean `ocean_mask` excludes
cells where it is true.

FIER preserves the trained model's `spatial_ref` CRS and `GeoTransform` in
the output NetCDF. If the CRS is present but the transform is missing, the
runner derives it from regular `x`/`y` or `lon`/`lat` pixel centers. The output
stays in the native projection; the runner does not assume an EPSG code or
reproject the grid.

## Creating a Standalone Executable

For operational deployment without Python dependencies, you can build a standalone executable using PyInstaller.

### Prerequisites

PyInstaller is included in the project dependencies. Ensure you have activated your virtual environment.

### Build Instructions

**Using the provided spec file** (recommended):

```powershell
# From the repository root, using the project Python environment:
python -m PyInstaller eo_flood_ops_model.spec --clean
```


- The spec file includes hidden imports for `rasterio.sample` and `rasterio.vrt` to avoid runtime import errors
- The `--clean` flag ensures a fresh build by removing cached files
- The Windows executable is `dist/eo_flood_ops_model.exe`. Supply the model
  and FEWS CSV at runtime; neither is bundled. The build includes the netCDF4
  backend and PROJ data, but not the STAC training-image downloader.

**Smoke test:** Use a FEWS CSV with both header rows and one complete timestamp.
Run the same inputs through Python and the executable, writing to separate directories:

```powershell
python .\scripts\run_model.py -i .\sample.csv -m .\trained_model.nc -o .\check_python
.\dist\eo_flood_ops_model.exe -i .\sample.csv -m .\trained_model.nc -o .\check_exe
```

Compare the decoded NetCDF datasets (wet/dry values, missing pixels, time,
gauge levels, CRS and transform). Repeat with a trusted single-gauge
thresholding or manifold pickle. Before deployment, also run the executable
on a Windows machine without the project Python environment.

### Troubleshooting PyInstaller

**ModuleNotFoundError for rasterio modules:**
- Add the missing module to `hiddenimports` in `eo_flood_ops_model.spec`
- Common modules: `rasterio.sample`, `rasterio.vrt`, `rasterio._shim`, `rasterio.crs`


## Project Structure

```
EO-Flood-Ops/
├── src/
│   └── eo_flood_ops/
│       ├── __init__.py
│       ├── fier.py                     # FIER training and synthesis
│       ├── thresholding_model.py       # Threshold model implementation
│       ├── manifold_model.py           # Manifold-based model
│       ├── model_utils.py              # Model utilities and data structures
│       └── general_utils.py            # Geospatial utility functions
├── notebooks/                          # Jupyter notebooks for testing/demos
├── scripts/run_model.py                # Main CLI script
├── eo_flood_ops_model.spec             # PyInstaller specification file
├── pyproject.toml                      # Project metadata and dependencies
└── README.md                           # This file
```

## Dependencies

Key dependencies include:
- `rasterio` - Geospatial raster I/O
- `geopandas` - Geospatial data handling
- `numpy` & `scipy` - Numerical computing
- `scikit-image` - Image processing
- `xarray` - Multi-dimensional arrays
- `matplotlib` - Visualization
- `PyInstaller` - Executable generation

See `pyproject.toml` for the complete list.


