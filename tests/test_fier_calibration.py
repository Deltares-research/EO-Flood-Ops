import unittest

import numpy as np
import xarray as xr

from eo_flood_ops.fier import calibrate_synthesis_threshold


class CalibrationMaskTests(unittest.TestCase):
    def setUp(self):
        self.model = xr.Dataset(
            {
                "hydro_var": (("mode", "time"), [[1, 1]]),
                "site": ("mode", ["gauge"]),
                "coefficients": (("mode", "degree"), [[1]]),
                "spatial_modes": (("mode", "x"), [[0.25, 0.5, 0.75]]),
                "temporal_mean": ("x", [0, 0, 0]),
            },
            coords={"mode": [0], "time": [0, 1], "x": [0, 1, 2]},
        )
        self.images = xr.DataArray(
            [[1, 0, 1], [1, 0, 1]], dims=("time", "x"),
            coords={"time": self.model.time, "x": self.model.x},
        )

    def test_spatial_mask_changes_optimum_and_excludes_cells_each_date(self):
        baseline = calibrate_synthesis_threshold(self.model, self.images)
        result = calibrate_synthesis_threshold(
            self.model, self.images, da_msk=self.images.x == 0
        )
        self.assertEqual(baseline.best_threshold.item(), 0.25)
        self.assertEqual(result.best_threshold.item(), 0.75)
        self.assertEqual(result.best_f1.item(), 1)
        np.testing.assert_array_equal(result.image_true_positives, [1, 1])
        np.testing.assert_array_equal(result.image_f1, [1, 1])
        np.testing.assert_array_equal(result.binary, [[np.nan, 0, 1]] * 2)
        xr.testing.assert_identical(result.reconstructed, baseline.reconstructed)

    def test_misaligned_mask_is_rejected(self):
        mask = (self.images.x == 0).assign_coords(x=[1, 2, 3])
        with self.assertRaises(ValueError):
            calibrate_synthesis_threshold(self.model, self.images, da_msk=mask)
