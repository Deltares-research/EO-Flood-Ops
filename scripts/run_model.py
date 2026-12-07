import argparse
from pathlib import Path
import pickle
import warnings

from affine import Affine
import numpy as np
import xarray as xr

from eo_flood_ops.fier import synthesize_timeseries
from eo_flood_ops.general_utils import generate_timeseries_ds, read_fews_water_levels


def run_model(
    input_path: Path, model_path: Path, output_dir: Path, threshold: float | None = None
) -> Path:
    levels = read_fews_water_levels(input_path)
    suffix = model_path.suffix.lower()
    if suffix == ".nc":
        with xr.open_dataset(model_path) as model:
            ds = synthesize_timeseries(model, levels, threshold).load()
        output_name = model_path.stem
    elif suffix in {".pkl", ".pickle"}:
        if threshold is not None:
            raise ValueError("--threshold is only supported for FIER models")
        if levels.sizes["site"] != 1:
            raise ValueError("Pickled models require exactly one station in the input CSV")
        output_name = levels.site.item()
        levels = levels.isel(site=0)
        valid = np.isfinite(levels)
        if not valid.all().item():
            warnings.warn(f"Removed {int((~valid).sum())} row(s) with missing water levels")
            levels = levels.where(valid, drop=True)
        if not levels.sizes["time"]:
            raise ValueError("No valid water levels for inference")
        with model_path.open("rb") as stream:
            model = pickle.load(stream)
        # Legacy pickles do not store the Hoi An grid.
        transform = Affine(
            0.00026949458523585647, 0.0, 108.04873355319717,
            0.0, -0.00026949458523585647, 16.08101139560879,
        )
        ds = generate_timeseries_ds(levels.values, levels.time.values, model, transform)
    else:
        raise ValueError("Expected a FIER .nc model or a trusted .pkl/.pickle model")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"output_{output_name}.nc"
    ds.to_netcdf(output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a trained flood extent model.")
    parser.add_argument("--input", "-i", required=True, type=Path, help="FEWS water level CSV")
    parser.add_argument("--model", "-m", required=True, type=Path, help="Model (.nc, .pkl or .pickle)")
    parser.add_argument("--output", "-o", required=True, type=Path, help="Output directory")
    parser.add_argument("--threshold", type=float, help="Override the FIER wet/dry threshold")
    args = parser.parse_args()
    print(run_model(args.input, args.model, args.output, args.threshold))
