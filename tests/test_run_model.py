from pathlib import Path
import tempfile
import unittest

import numpy as np
from pyproj import CRS
import xarray as xr

from eo_flood_ops.thresholding_model import ThresholdingModel
from scripts.run_model import run_model


class ModelRunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "levels.csv"
        self.nc = self.root / "fier.nc"

    def write_fier(self):
        xr.Dataset(
            {
                "site": ("mode", ["A", "B"]),
                "coefficients": (("mode", "degree"), [[0, 1], [0, 1]]),
                "spatial_modes": (("mode", "x"), [[1, 0, 0], [0, 1, 1]]),
                "temporal_mean": ("x", [0, 0, 0]),
                "best_threshold": 2.0,
                "ocean_mask": ("x", [False, False, True]),
            },
            coords={"mode": [0, 1], "x": [10, 20, 30]},
        ).to_netcdf(self.nc)

    def test_fier_uses_station_labels_threshold_and_ocean_mask(self):
        self.write_fier()
        for sites, values in [("A,B", ("1,2", "3,0")), ("B,A", ("2,1", "0,3"))]:
            self.csv.write_text(
                f"GMT+7,{sites}\n,H.obs,H.obs\n2020-01-01 07:00,{values[0]}\n"
                f"2020-01-01 08:00,{values[1]}\n"
            )
            output = run_model(self.csv, self.nc, self.root)
            with xr.open_dataset(output) as result:
                np.testing.assert_equal(result.wet_dry.values, [[0, 1, np.nan], [1, 0, np.nan]])
                np.testing.assert_equal(result.x.values, [10, 20, 30])
                np.testing.assert_equal(result.water_level.sel(site="A").values, [1, 3])
                np.testing.assert_equal(result.time.values[0], np.datetime64("2020-01-01T00:00"))

    def test_fier_writes_native_crs_and_pixel_corner_transform(self):
        self.write_fier()
        model = xr.load_dataset(self.nc)
        for name in ("spatial_modes", "temporal_mean", "ocean_mask"):
            model[name] = model[name].expand_dims(y=[80, 60])
        crs = CRS.from_proj4("+proj=aeqd +lat_0=47 +lon_0=94 +ellps=WGS84 +units=m")
        model["spatial_ref"] = xr.DataArray(0, attrs=crs.to_cf())
        model.to_netcdf(self.nc)
        self.csv.write_text("GMT,A,B\n,H.obs,H.obs\n2020-01-01,1,2\n")
        output = run_model(self.csv, self.nc, self.root)
        with xr.open_dataset(output) as result:
            mapping = result[result.wet_dry.attrs["grid_mapping"]]
            self.assertEqual(CRS.from_cf(mapping.attrs), crs)
            transform = np.fromstring(mapping.attrs["GeoTransform"], sep=" ")
            np.testing.assert_array_equal(transform, [5, 10, 0, 90, 0, -20])

    def test_fier_rejects_incomplete_inputs(self):
        self.write_fier()
        for header, values, message in [
            ("A", "1", "Missing required FIER stations"),
            ("A,B", "1,-999", "Missing water level for B"),
        ]:
            self.csv.write_text(f"GMT+7,{header}\n,H.obs\n2020-01-01 07:00,{values}\n")
            with self.assertRaisesRegex(ValueError, message):
                run_model(self.csv, self.nc, self.root)

    def test_older_fier_model_requires_explicit_threshold(self):
        self.write_fier()
        old_model = self.root / "old_fier.nc"
        with xr.open_dataset(self.nc) as model:
            model.drop_vars(["best_threshold", "ocean_mask"]).to_netcdf(old_model)
        self.csv.write_text("GMT+0,A,B\n,H.obs,H.obs\n2020-01-01 00:00,1,2\n")
        with self.assertRaisesRegex(ValueError, "best_threshold"):
            run_model(self.csv, old_model, self.root)
        output = run_model(self.csv, old_model, self.root, threshold=1.5)
        with xr.open_dataset(output) as result:
            np.testing.assert_equal(result.wet_dry.values, [[0, 1, 1]])

    def test_single_station_pickle_preserves_legacy_output(self):
        model = ThresholdingModel()
        model.thresholds = np.array([[1.0, 2.0], [0.0, 1.0]])
        path = Path(model.save(self.root))
        self.csv.write_text("GMT+7,ID6\n,H.obs\n2020-01-01 07:00,1\n2020-01-01 08:00,-999\n")
        with self.assertWarnsRegex(UserWarning, "Removed 1 row"):
            output = run_model(self.csv, path, self.root)
        self.assertEqual(output.name, "output_ID6.nc")
        with xr.open_dataset(output) as result:
            np.testing.assert_equal(result.wet_dry.values, [[[1, 0], [0, 0]]])
            np.testing.assert_equal(result.water_level.values, [1])
            np.testing.assert_equal(result.time.values[0], np.datetime64("2020-01-01T00:00"))
