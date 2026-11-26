"""Check the real settings dialog and its allowed frequency steps."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy import QtWidgets

from gui.odmr.odmrgui import ODMRGui, ODMRSettingDialog
from gui.odmr.lockin_controls import LockinControls
from logic.odmr_logic import ODMRLogic


class TestLockinSettings(unittest.TestCase):
    def test_main_panel_selects_rate_and_sync_source(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        panel = LockinControls()
        changes = []
        panel.settingsChanged.connect(lambda *args: changes.append(args))
        panel.restore(False, 10000, 5, 800, 'marker')
        self.assertFalse(panel.frequency.isEnabled())
        self.assertEqual(changes, [])
        panel.enable.click()
        self.assertTrue(panel.frequency.isEnabled())
        panel.source.setCurrentIndex(panel.source.findData('mw'))
        panel.frequency.setValue(2300)
        self.assertEqual(panel.frequency.value(), 2500)
        panel.delay.setValue(1200)
        self.assertEqual(changes[-1], (True, 2, 1200, 'mw'))
        panel.frequency.stepUp()
        self.assertEqual(changes[-1], (True, 1, 1200, 'mw'))
        panel.close()

    def test_applies_only_resolved_delay_while_idle(self):
        state = Mock(return_value='idle')
        dev, counter = Mock(), Mock()
        dev.get_status.return_value = ('cw', False)
        logic = SimpleNamespace(module_state=state, _mw_device=dev, _odmr_counter=counter,
                                get_hw_constraints=lambda: SimpleNamespace(min_frequency=1, max_frequency=4e9),
                                hardware_lockin=True, lockin_delay_ns=800, lockin_divisor=2,
                                clock_frequency=10000, sweep_mw_power=-10, lockin_sync_source='mw',
                                sigParameterUpdated=Mock(), sigDelayCalibrationFinished=Mock(),
                                sigOutputStateUpdated=Mock(), log=Mock())
        counter.calibrate_lockin_delay.side_effect = ValueError('No ODMR dip')
        ODMRLogic.measure_lockin_delay(logic, 2.87e9, 1)
        self.assertEqual(logic.lockin_delay_ns, 800)
        self.assertFalse(logic.sigDelayCalibrationFinished.emit.call_args[0][0])
        counter.calibrate_lockin_delay.side_effect = None
        counter.calibrate_lockin_delay.return_value = {'delay_ns': 1200., 'resolution_ns': 200.}
        ODMRLogic.measure_lockin_delay(logic, 2.87e9, 1)
        counter.calibrate_lockin_delay.assert_called_with(2.87e9, -10, 10000, 2, 800, 'mw', channel_index=1)
        self.assertTrue(logic.sigDelayCalibrationFinished.emit.call_args[0][0])
        self.assertEqual(logic.lockin_delay_ns, 1200)
        self.assertEqual(state.unlock.call_count, 2)
        dev.get_status.return_value = ('cw', True)
        ODMRLogic.measure_lockin_delay(logic, 2.87e9, 1)
        self.assertEqual(counter.calibrate_lockin_delay.call_count, 2)

    def test_edits_arrows_and_clock_change(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        dialog = ODMRSettingDialog()
        gui = SimpleNamespace(_sd=dialog)
        gui._snap_lockin_rate = ODMRGui._snap_lockin_rate.__get__(gui)
        clock = dialog.clock_frequency_DoubleSpinBox
        rate = dialog.lockin_frequency_DoubleSpinBox
        clock.setValue(10000)
        rate.setValue(3900)
        self.assertEqual(gui._snap_lockin_rate(), 1)
        self.assertEqual(rate.value(), 5000)
        rate.stepDown()
        self.assertEqual(rate.value(), 2500)
        rate.stepDown()
        self.assertAlmostEqual(rate.value(), 10000 / 6)
        rate.stepUp()
        self.assertEqual(rate.value(), 2500)
        rate.setValue(2000)
        self.assertEqual(gui._snap_lockin_rate(), 3)
        clock.setValue(1000)
        self.assertEqual(gui._snap_lockin_rate(), 1)
        self.assertEqual(rate.value(), 500)
        self.assertEqual(dialog.lockin_delay_SpinBox.value(), 800)
        dialog.close()
