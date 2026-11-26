"""Check full scans with two successful sweeps followed by a missing marker."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from logic.odmr_logic import MicrowaveMode, ODMRLogic


class TestLockinSweeps(unittest.TestCase):
    def test_shuffled_ranges_pool_counts_and_reject_partial_sweep(self):
        state = Mock(return_value='idle')
        state.lock.side_effect = lambda: setattr(state, 'return_value', 'locked')
        state.unlock.side_effect = lambda: setattr(state, 'return_value', 'idle')
        mw = Mock()
        mw.list_on.return_value = mw.off.return_value = 0
        mw.get_status.side_effect = [('list', True), ('list', False)]
        mw.set_list.side_effect = lambda freqs, power: (freqs, power, 'list')
        ni = Mock()
        ni.set_up_odmr_clock.return_value = ni.set_up_odmr.return_value = 0
        ni.close_odmr_clock.return_value = ni.close_odmr.return_value = 0
        ni.configure_hardware_lockin.return_value = {'delay_ns': 800, 'frequency_hz': 100}
        # Display order contains overlapping bins (two entries at 200).
        # Reverse each range on the wire. Keep each bin's identity.
        order = [1, 0, 3, 2]
        on = np.array([[5, 0, 0, 3], [9, 4, 7, 9]], dtype=np.uint64)
        off = np.array([[10, 0, 8, 3], [10, 10, 7, 11]], dtype=np.uint64)
        sweeps = iter(zip(on, off))

        def count(length):
            self.assertEqual(length, 4)
            try:
                sig, ref = next(sweeps)
            except StopIteration:
                ni.last_lockin_counts = None
                raise TimeoutError('Final marker missing on PFI9')
            sig, ref = sig[None, order], ref[None, order]
            ni.last_lockin_counts = sig, ref
            change = np.divide(100 * (sig.astype(float) - ref), ref,
                               out=np.full(sig.shape, np.nan), where=ref != 0)
            return False, change

        ni.count_odmr.side_effect = count
        scan = SimpleNamespace(module_state=state, _odmr_counter=ni, _mw_device=mw,
                               mw_scanmode=MicrowaveMode.LIST, _shuffle_active=True,
                               hardware_lockin=True, clock_frequency=200, lockin_divisor=1,
                               lockin_sync_source='marker',
                               lockin_delay_ns=800, mw_starts=[200., 199.], mw_stops=[201., 200.],
                               mw_steps=[1., 1.], sweep_mw_power=-20., run_time=np.inf,
                               range_to_fit=0, number_of_lines=2, fc=Mock(), log=Mock(),
                               get_hw_constraints=lambda: SimpleNamespace(list_maxentries=100),
                               get_odmr_channels=lambda: ['APD'])
        for name in ('sigParameterUpdated', 'sigOutputStateUpdated', 'sigOdmrPlotsUpdated',
                     'sigOdmrFitUpdated', 'sigOdmrElapsedTimeUpdated'):
            setattr(scan, name, Mock())
        for name in ('mw_sweep_on', '_lockin_spec', '_initialize_odmr_plots', 'mw_off',
                     '_start_odmr_counter', '_stop_odmr_counter', 'reset_sweep', '_hardware_sweep',
                     '_finish_hardware_scan'):
            setattr(scan, name, getattr(ODMRLogic, name).__get__(scan))

        with patch('numpy.random.permutation', side_effect=lambda n: np.arange(n-1, -1, -1)):
            self.assertEqual(ODMRLogic._hardware_scan(scan, blocking=True), -1)

        np.testing.assert_array_equal(mw.set_list.call_args[0][0], [201, 200, 200, 199])
        np.testing.assert_array_equal(scan.odmr_plot_x, [200, 201, 199, 200])
        np.testing.assert_array_equal(scan.lockin_on_counts, on.sum(axis=0, keepdims=True))
        np.testing.assert_array_equal(scan.lockin_off_counts, off.sum(axis=0, keepdims=True))
        np.testing.assert_allclose(scan.odmr_plot_y, [[-30, -60, -100 * 8/15., -100 * 2/14.]])
        self.assertTrue(np.isnan(scan.odmr_raw_data[1, 0, 1]))
        self.assertEqual(scan.elapsed_sweeps, 2)
        self.assertEqual(scan.odmr_raw_data.shape, (2, 1, 4))
        self.assertEqual(ni.count_odmr.call_count, 3)
        self.assertEqual(ni.close_odmr.call_count, 3)
        self.assertEqual(state(), 'idle')
        mw.off.assert_called_once()
