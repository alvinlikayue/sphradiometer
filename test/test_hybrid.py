"""Tests for an installed HCheck library: python3 test/test_hybrid.py."""
import unittest
import lal
import numpy as np
from sphradiometer import hybrid


class HybridTest(unittest.TestCase):
    def setUp(self):
        self.series = {}
        for name in hybrid.IFOS:
            series = lal.CreateCOMPLEX16TimeSeries(
                name, lal.LIGOTimeGPS(1243479121), 0, 1/2048, lal.DimensionlessUnit, 351)
            series.data.data[:] = 0
            self.series[name] = series
        self.rho = dict(H1=10, L1=9, V1=6)
        self.times = dict.fromkeys(hybrid.IFOS, 1243479121.1)
        self.gains = dict.fromkeys(hybrid.IFOS, 1.)

    def test_invalid_inputs(self):
        for bad in ({'V1': np.nan}, {'H1': 7}, {'L1': 0}, {'K1': 9}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hybrid.localize(self.series, {**self.rho, **bad}, self.times, self.gains)
        with self.assertRaisesRegex(ValueError, 'No reference signal'):
            hybrid.localize(self.series, self.rho, self.times, self.gains)
        with self.assertRaisesRegex(ValueError, 'synchronized'):
            self.series['V1'].deltaT = 1/4096
            hybrid.localize(self.series, self.rho, self.times, self.gains)

    def test_normalized_map(self):
        t = np.arange(351) - 205
        for name, series in self.series.items():
            series.data.data[:] = self.rho[name] * np.exp(-0.2*t*t + 0.6j*t)
        p = hybrid.localize(self.series, self.rho, self.times, self.gains)
        self.assertIn(len(p), [12*128**2, 12*256**2])
        self.assertGreaterEqual(p.min(), 0)
        self.assertAlmostEqual(p.sum(), 1.)


if __name__ == '__main__':
    unittest.main()
