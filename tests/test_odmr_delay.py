"""ODMR phase estimates use only counts from equal, complete phase windows."""
import unittest

import numpy as np

from logic.odmr_delay import estimate_odmr_delay


class TestOdmrDelay(unittest.TestCase):
    def test_lag_polarity_and_clock_offset(self):
        rng = np.random.RandomState(104)
        low = np.roll(np.r_[np.ones(32), np.zeros(32)], 8)
        for sign in (-1, 1):
            # Each block has its own brightness, as with slow drift.
            blocks = [rng.poisson(level * (1. + sign * .35 * low))
                      for level in (3000, 7000, 11000, 1000)]
            fit = estimate_odmr_delay(blocks, 100., first_bin_offset_ns=20.)
            self.assertEqual(fit.delay_ns, 820.)
            self.assertEqual(fit.polarity, sign)
            self.assertEqual(fit.resolution_ns, 100.)
            self.assertGreater(fit.significance, 20.)

    def test_zero_delay_and_physical_bound(self):
        counts = np.r_[np.full(16, 3000), np.full(16, 6000)]
        self.assertEqual(estimate_odmr_delay(counts, 100., max_delay_ns=800.).delay_ns, 0.)
        with self.assertRaisesRegex(ValueError, 'outside'):
            estimate_odmr_delay(np.roll(counts, 12), 100., max_delay_ns=800.)

    def test_slow_response_returns_best_readout_phase(self):
        # An exponential approaches its midpoint at tau * log(2).
        # Thus the best contrast has a finite lag even with zero cable delay.
        bin_ns, tau_ns = 50., 1000.
        half = 100
        t = (np.arange(half) + 0.5) * bin_ns
        tail = np.exp(-t / tau_ns) / (1 + np.exp(-half * bin_ns / tau_ns))
        response = np.r_[tail, 1. - tail]
        counts = np.rint(100000 * (1 + response)).astype(int)
        fit = estimate_odmr_delay(counts, bin_ns, max_delay_ns=2000.)
        self.assertAlmostEqual(fit.delay_ns, tau_ns * np.log(2), delta=bin_ns)

    def test_flat_or_ambiguous_rejected(self):
        for counts in (np.zeros(32), np.random.RandomState(45).poisson(30, 32)):
            with self.assertRaisesRegex(ValueError, 'No clear'):
                estimate_odmr_delay(counts, 300.)
        # A brief bright flash on a flat trace is strongly modulated, but
        # multiple candidate half-window positions see exactly the same contrast.
        counts = np.full(64, 100)
        counts[33] = 3000
        with self.assertRaisesRegex(ValueError, 'too broad'):
            estimate_odmr_delay(counts, 100.)

    def test_invalid_data(self):
        for counts in (np.ones(9), [-1]*12, [1.2]*12, [np.inf]*12):
            with self.assertRaises(ValueError):
                estimate_odmr_delay(counts, 50.)


if __name__ == '__main__':
    unittest.main()
