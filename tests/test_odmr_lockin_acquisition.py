"""Exercise the ODMR acquisition loop without starting Qudi or loading board drivers."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from logic.interfuse.odmr_counter_microwave_interfuse import ODMRCounterMicrowaveInterfuse


class TestLockinAcquisition(unittest.TestCase):
    def make_scan(self, samples_per_half, pairs):
        # Only the devices are doubles. Use the real scan and demodulation methods.
        scan = SimpleNamespace()
        scan._hardware_timing = SimpleNamespace(samples_per_half=samples_per_half,
                                                acquisition_hz=10000., delay_ns=800.,
                                                frequency_hz=5000. / samples_per_half)
        scan._oversampling = pairs
        scan._sync_source = 'marker'
        scan.hardware_lockin_metadata = {'marker_channel': 3}
        scan._marker_channel, scan._laser_channel, scan._mw_channel = 3, 0, 1
        scan._marker_terminal = '/Dev1/PFI9'
        scan.get_odmr_channels = lambda: ['APD1', 'APD2']
        scan.log = Mock()
        scan.trigger = Mock(return_value=None)
        events = []
        pb = Mock()
        scan.pulser = lambda: pb
        ni = Mock()
        scan._sc_device = ni
        pb.lockin_prepare.side_effect = lambda *args, **kwargs: events.append('program')
        ni.lockin_arm.side_effect = lambda *args, **kwargs: events.append('arm')
        pb.lockin_start.side_effect = lambda: events.append('start')
        pb.lockin_finish.side_effect = lambda: events.append('restore')
        ni.lockin_close.side_effect = lambda: events.append('clear')
        def read(markers, timeout):
            events.append('read')
            block_pairs = (markers - 1) // (2 * samples_per_half)
            self.assertEqual(2 * samples_per_half * block_pairs + 1, markers)
            steps = np.tile(np.repeat([3, 4], samples_per_half), block_pairs)
            # The first sample is arbitrary and the hardware counter wraps at 2**32.
            first_apd = np.r_[0, steps.cumsum()].astype(np.uint32) + np.uint32(2**32 - 2)
            return np.vstack([first_apd, np.full(markers, 61, dtype=np.uint32)])
        ni.lockin_read.side_effect = read
        scan._sample_lockin_block = ODMRCounterMicrowaveInterfuse._sample_lockin_block.__get__(scan)
        scan._read_lockin_block = ODMRCounterMicrowaveInterfuse._read_lockin_block.__get__(scan)
        scan._count_hardware_lockin = ODMRCounterMicrowaveInterfuse._count_hardware_lockin.__get__(scan)
        return scan, events

    def test_bin_totals_rollover_and_bounded_blocks(self):
        scan, events = self.make_scan(4, 1025)  # one full block plus one pair at each bin
        error, change = ODMRCounterMicrowaveInterfuse.count_odmr(scan, 2)
        self.assertFalse(error)
        np.testing.assert_array_equal(scan.last_lockin_counts[0], [[12300, 12300], [0, 0]])
        np.testing.assert_array_equal(scan.last_lockin_counts[1], [[16400, 16400], [0, 0]])
        np.testing.assert_array_equal(change[0], [-25., -25.])
        self.assertTrue(np.isnan(change[1]).all())
        self.assertEqual(scan.trigger.call_count, 2)
        self.assertEqual(events, ['program', 'arm', 'start', 'read', 'clear', 'restore'] * 4)
        self.assertEqual([c[0][0] for c in scan._sc_device.lockin_arm.call_args_list],
                         [8193, 9, 8193, 9])

    def test_missing_marker_rejects_partial_sweep_and_releases_devices(self):
        scan, events = self.make_scan(1, 1)
        read = scan._sc_device.lockin_read.side_effect
        scan._sc_device.lockin_read.side_effect = [read(3, 1), TimeoutError('Missing PFI9 edge')]
        error, result = ODMRCounterMicrowaveInterfuse.count_odmr(scan, 3)
        self.assertTrue(error)
        self.assertTrue(np.isnan(result).all())
        self.assertIsNone(scan.last_lockin_counts)
        self.assertEqual(scan.trigger.call_count, 2)
        self.assertEqual(events[-2:], ['clear', 'restore'])
        scan.log.exception.assert_called_once()
