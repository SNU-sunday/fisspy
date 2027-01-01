"""FourierFilter regressions without importing unrelated GUI dependencies."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


_filter_path = Path(__file__).resolve().parents[1] / "fisspy" / "analysis" / "filter.py"
_spec = importlib.util.spec_from_file_location("fisspy_fourier_filter", _filter_path)
_filter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_filter)
FourierFilter = _filter.FourierFilter


class FourierFilterTests(unittest.TestCase):
    def setUp(self):
        # At dt=0.5 and nt=8 the 1st and 3rd bins are 0.25 and 0.75 Hz.
        n = np.arange(8)
        self.low = np.cos(2 * np.pi * n / 8)
        self.high = np.sin(2 * np.pi * 3 * n / 8)

    def fixture(self, tracks):
        amps = np.arange(1, tracks + 1, dtype=float)[:, None]
        wanted = amps * self.low
        mixed = wanted + (2 * amps - 1) * self.high + 3 * amps
        return mixed, wanted

    def apply(self, data, axis):
        return FourierFilter(data, 8, 0.5, [0.25, 0.25], axis=axis)

    def assert_signal(self, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)

    def test_axis_zero_reference(self):
        mixed, wanted = self.fixture(3)
        self.assert_signal(self.apply(mixed.T, 0), wanted.T)

    def test_positive_time_axis_non_square(self):
        mixed, wanted = self.fixture(3)
        self.assert_signal(self.apply(mixed, 1), wanted)

    def test_negative_time_axis(self):
        mixed, wanted = self.fixture(3)
        self.assert_signal(self.apply(mixed, -1), wanted)

    def test_equal_axis_lengths_do_not_hide_wrong_axis(self):
        mixed, wanted = self.fixture(8)
        self.assert_signal(self.apply(mixed, 1), wanted)

    def test_time_axis_between_spatial_dimensions(self):
        mixed, wanted = self.fixture(6)
        mixed = mixed.reshape(2, 3, 8).transpose(0, 2, 1)
        wanted = wanted.reshape(2, 3, 8).transpose(0, 2, 1)
        self.assert_signal(self.apply(mixed, 1), wanted)
        self.assert_signal(self.apply(mixed, -2), wanted)

    def test_dc_only_filter(self):
        mixed, _ = self.fixture(3)
        expected = np.broadcast_to(np.array([3., 6., 9.])[:, None], mixed.shape)
        self.assert_signal(FourierFilter(mixed, 8, 0.5, [0., 0.], axis=-1), expected)

    def test_default_upper_bound_preserves_legacy_nyquist_exclusion(self):
        nyquist = (-1.) ** np.arange(8)
        data = 2 + nyquist
        self.assert_signal(FourierFilter(data, 8, 0.5, [None, None]), np.full(8, 2.))
        self.assert_signal(FourierFilter(data, 8, 0.5, [0., 1.]), data)

    def test_big_endian_axis_zero_unchanged(self):
        mixed, wanted = self.fixture(3)
        self.assert_signal(self.apply(mixed.T.astype(">f8"), 0), wanted.T)


if __name__ == "__main__":
    unittest.main()
