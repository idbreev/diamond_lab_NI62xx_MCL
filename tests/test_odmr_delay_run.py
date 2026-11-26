"""Exercise a full delay measurement with a simulated MW source and APD."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from hardware.spincore.odmr_timing import make_timing
from logic.interfuse.odmr_counter_microwave_interfuse import ODMRCounterMicrowaveInterfuse as Interfuse


class TestDelayAcquisition(unittest.TestCase):
    def setUp(self):
        self.pb = Mock()
        self.pb.lockin_timing.side_effect = lambda *a, **kw: make_timing(300e6, 5, *a, **kw)
        self.mw = Mock()
        self.mw.get_status.return_value = ('cw', False)
        self.mw.get_frequency.return_value = 2.9e9
        self.mw.get_power.return_value = -18.
        self.mw.off.return_value = self.mw.cw_on.return_value = 0
        self.scan = SimpleNamespace(_hardware_timing=None, _calibration_live_s=.02,
                                    pulser=lambda: self.pb, _sc_device=Mock(), _mw_device=self.mw,
                                    get_odmr_channels=lambda: ['dark APD', 'bright APD'])
        self.scan._make_lockin_timing = Interfuse._make_lockin_timing
        self.scan._calibration_timing = Interfuse._calibration_timing.__get__(self.scan)
        def photons(pb, timing, pairs, source):
            k = timing.samples_per_half
            # Only APD 2 sees a dip, two phase bins after the MW rising edge.
            cycle = np.roll(np.repeat([10, 200], k), 2)
            block = np.zeros((2, pairs, 2*k), dtype=np.uint32)
            block[1] = cycle
            block[1, 0] = 999  # warm-up cycle is outside the estimate
            return block
        self.scan._sample_lockin_block = photons

    def measure(self, source='marker', channel=1):
        return Interfuse.calibrate_lockin_delay(self.scan, 2.87e9, -12., 2e4, 2, 800.,
                                               source, channel_index=channel)

    def test_selects_apd_and_restores_source(self):
        for source, expected in [('marker', 1000.), ('mw', 1020.)]:
            result = self.measure(source)
            self.assertAlmostEqual(result['delay_ns'], expected)
            self.assertEqual(result['channel_index'], 1)
            self.assertLessEqual(result['resolution_ns'], 1000.)
            self.mw.set_cw.assert_called_with(frequency=2.9e9, power=-18.)
        self.assertEqual(self.mw.off.call_count, 2)

    def test_dark_or_disconnected_input_restores_source(self):
        with self.assertRaisesRegex(ValueError, 'No clear'):
            self.measure(channel=0)
        self.scan._sample_lockin_block = Mock(side_effect=RuntimeError('Missing MW edge on PFI9'))
        with self.assertRaisesRegex(RuntimeError, 'PFI9'):
            self.measure('mw')
        self.assertEqual(self.mw.off.call_count, 2)
        self.mw.set_cw.assert_called_with(frequency=2.9e9, power=-18.)
