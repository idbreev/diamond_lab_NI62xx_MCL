"""Check the text file a lab user reads after saving a lock-in spectrum."""
import logging
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import numpy as np

from logic.odmr_logic import ODMRLogic
from logic.save_logic import SaveLogic
from logic.confocal_logic import ConfocalLogic


class TestSavedLockinCounts(unittest.TestCase):
    def test_map_writes_each_pixel_and_keeps_rate_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            odmr = SimpleNamespace(hardware_lockin=True, get_odmr_channels=lambda: ['APD'],
                                   odmr_plot_x=np.array([1e9, 2e9]), elapsed_sweeps=2,
                                   lockin_on_counts=np.array([[99, 0]]),
                                   lockin_off_counts=np.array([[100, 0]]),
                                   lockin_data_settings=dict(acquisition_hz=2000., frequency_hz=1000.,
                                                             delay_ns=800., pairs_per_bin=5),
                                   scan_single_line_with_wait=lambda: np.array([[-1.], [np.nan]]))
            scanner = SimpleNamespace(_odmr_counter=odmr, _lockin_map_path=None, _scan_counter=0,
                                      _save_logic=SimpleNamespace(get_path_for_module=lambda name: folder),
                                      _scanning_device=SimpleNamespace(scan_line=lambda pos: np.zeros(2)),
                                      log=logging.getLogger('test-map'))
            positions = np.array([[0, 1], [2, 2], [3, 3]])
            preview = ConfocalLogic._scan_lockin_map_line(scanner, positions)
            np.testing.assert_equal(preview, [[10000.], [10000.]])
            with scanner._lockin_map_path.open() as stream:
                rows = list(csv.DictReader(stream, delimiter='\t'))
            self.assertEqual(len(rows), 4)
            self.assertEqual(float(rows[0]['change_percent']), -1.)
            self.assertEqual(rows[2]['column'], '1')
            self.assertEqual(int(rows[2]['on_photons']), 99)
            self.assertEqual(float(rows[3]['frequency_Hz']), 2e9)

    def test_saved_photons_and_nan(self):
        with tempfile.TemporaryDirectory() as folder:
            writer = SimpleNamespace(log=logging.getLogger('test-save'),
                                     active_poi_name='', save_pdf=False, save_png=False,
                                     mpl_qd_style={}, _additional_parameters={})
            writer.get_path_for_module = lambda **kwargs: folder
            writer.save_data = SaveLogic.save_data.__get__(writer)
            writer.save_array_as_text = SaveLogic.save_array_as_text.__get__(writer)
            scan = SimpleNamespace(_save_logic=writer, log=writer.log, elapsed_sweeps=3,
                                   cw_mw_power=-10., sweep_mw_power=-10., run_time=1.,
                                   mw_starts=[1.e9], mw_stops=[1.001e9], mw_steps=[1.e6],
                                   clock_frequency=10000, fits_performed={}, number_of_lines=2,
                                   frequency_lists=[np.array([1.e9, 1.001e9])],
                                   lockin_data_settings={'delay_ns': 800., 'frequency_hz': 1000.})
            scan.get_odmr_channels = lambda: ['APD']
            scan.odmr_plot_y = np.array([[-25., np.nan]])
            scan.odmr_raw_data = np.repeat(scan.odmr_plot_y[None], 2, axis=0)
            scan.odmr_plot_xy = scan.odmr_raw_data
            scan.odmr_plot_x = scan.final_freq_list = scan.frequency_lists[0]
            scan.lockin_on_counts = np.array([[30000003, 0]], dtype=np.uint64)
            scan.lockin_off_counts = np.array([[40000004, 0]], dtype=np.uint64)
            scan.select_odmr_matrix_data = ODMRLogic.select_odmr_matrix_data.__get__(scan)
            scan.draw_figure = ODMRLogic.draw_figure.__get__(scan)
            ODMRLogic.save_odmr_data(scan)
            path, = Path(folder).glob('*_range0.dat')
            data = np.loadtxt(str(path))
            np.testing.assert_array_equal(data[:, :3], [[1.e9, 30000003, 40000004],
                                                       [1.001e9, 0, 0]])
            self.assertEqual(data[0, 3], -25.)
            self.assertTrue(np.isnan(data[1, 3]))
            header = path.read_text()
            for field in ('MW on (photons)', 'MW off (photons)', 'Change (%)', 'delay_ns'):
                self.assertIn(field, header)
