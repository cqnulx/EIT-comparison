"""Regression checks for grouped execution and difference EIT."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import cpeit
from cpeit.cli import main
from cpeit.supervised import _pairs, measurement_mask


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, _ = cpeit.example()

    def test_selection_preserves_result_numbers(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()):
            main(root, ["--category", "regularization"])
            files = sorted((Path(root) / "results" / "example").glob("*.npz"))
            names = [path.stem for path in files]
            self.assertIn("01_NOSER", names)
            self.assertIn("12_IAS", names)
            self.assertIn("16_Gauss-Newton", names)
            self.assertEqual(
                [s.split("_", 1)[1] for s in names],
                ["Truth", *cpeit.CATEGORIES["regularization"]],
            )

    def test_training_pairs_do_not_require_target_voltages(self):
        acquisition = {k: v for k, v in self.frame.items() if k != "V"}
        _, _, _, _, voltages, labels = _pairs(acquisition, measurement_mask(acquisition))
        self.assertEqual(len(voltages), len(labels))
        self.assertGreater(np.std(labels), 0)
        self.assertTrue(np.isfinite(voltages).all())

    def test_linear_reconstruction_ignores_common_voltage_offset(self):
        shifted = dict(self.frame)
        for name in ("V", "Vref"):
            shifted[name] = self.frame[name] + 0.01
        for method in ("BP", "TSVD", "Tikhonov", "Landweber", "L1-FISTA"):
            with self.subTest(method=method):
                expected = cpeit.reconstruct(self.frame, method)["conductivity"]
                result = cpeit.reconstruct(shifted, method)["conductivity"]
                np.testing.assert_allclose(result, expected, atol=1e-7)

    def test_blank_frame(self):
        blank = dict(self.frame, V=self.frame["Vref"])
        for method in cpeit.METHODS[12:]:
            with self.subTest(method=method):
                sigma = cpeit.reconstruct(blank, method)["conductivity"]
                np.testing.assert_allclose(sigma, self.frame["bg"], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
