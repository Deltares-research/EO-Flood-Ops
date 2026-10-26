import unittest

import numpy as np
import xarray as xr

from eo_flood_ops.general_utils import skill


class SkillMaskTests(unittest.TestCase):
    def setUp(self):
        self.sim = xr.DataArray(
            [[0.3, 0.3], [0.0, 0.0]],
            dims=("lat", "lon"),
            coords={"lat": [1, 2], "lon": [3, 4]},
        )
        self.obs = xr.DataArray(
            [[1, 0], [1, 0]],
            dims=self.sim.dims,
            coords=self.sim.coords,
        )

    def test_omitted_and_none_masks_match_all_valid_mask(self):
        expected_metrics, expected_map = skill(
            self.sim, self.obs, xr.zeros_like(self.sim, dtype=bool)
        )
        for result in (skill(self.sim, self.obs), skill(self.sim, self.obs, None)):
            xr.testing.assert_identical(result[0], expected_metrics)
            xr.testing.assert_identical(result[1], expected_map)
        np.testing.assert_array_equal(expected_map.values, [[3, 2], [1, 0]])
        for metric, value in {"C": 1 / 3, "H": 0.5, "F": 0.5, "E": 1, "F1": 0.5}.items():
            self.assertAlmostEqual(expected_metrics[metric].item(), value)

    def test_explicit_mask_still_excludes_cells(self):
        mask = xr.zeros_like(self.sim, dtype=bool)
        mask.values[0, 1] = True
        metrics, confusion = skill(self.sim, self.obs, mask, 0.15)
        self.assertTrue(np.isnan(confusion.values[0, 1]))
        self.assertAlmostEqual(metrics["C"].item(), 0.5)
        self.assertAlmostEqual(metrics["F"].item(), 0)

    def test_threshold_can_be_passed_without_mask(self):
        metrics, confusion = skill(self.sim, self.obs, hmin=0.4)
        np.testing.assert_array_equal(confusion.values, [[1, 0], [1, 0]])
        self.assertEqual(metrics["H"].item(), 0)


if __name__ == "__main__":
    unittest.main()
