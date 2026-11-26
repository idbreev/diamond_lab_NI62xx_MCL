"""NI lock-in marker tests using a fake DAQmx device."""
import ctypes
import importlib.util
import logging
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np


# Load a separate copy of the driver so tests never import the NI DLL or change
# the DAQmx backend of a live Qudi module.
source = Path(__file__).resolve().parents[1] / 'hardware' / 'national_instruments_x_series.py'
spec = importlib.util.spec_from_file_location('ni_driver_for_marker_tests', str(source))
driver = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {'PyDAQmx': Mock()}):
    spec.loader.exec_module(driver)


class TestNiMarkers(unittest.TestCase):
    def setUp(self):
        self.daq = Mock()
        replacement = patch.object(driver, 'daq', self.daq)
        replacement.start()
        self.addCleanup(replacement.stop)
        self.daq.TaskHandle = ctypes.c_void_p
        self.daq.byref = ctypes.byref
        self.daq.int32 = ctypes.c_int32
        self.card = Mock()
        for name in ('lockin_arm', 'lockin_read', 'lockin_close'):
            setattr(self.card, name, getattr(driver.NationalInstrumentsXSeries, name).__get__(self.card))
        self.card._counter_channels = ['Ctr3', 'Ctr1']
        self.card._counter_ai_channels = []
        self.card._photon_sources = ['PFI8', 'PFI3']
        self.card._lockin_tasks = []
        self.card._lockin_clock_task = None
        self.card._clock_channel = '/Dev1/Ctr2'
        self.card._gate_in_channel = '/Dev1/PFI9'
        self.card._counting_edge_rising = True
        self.card.log = Mock(spec=logging.Logger)
        next_handle = iter(range(1, 10))
        self.daq.DAQmxCreateTask.side_effect = lambda name, dest: setattr(
            dest._obj, 'value', next(next_handle))

    def test_reads_two_counters_on_same_rising_edges(self):
        self.card.lockin_arm(3, 2000)
        samples = {1: iter([0xffffffff, 0, 2]), 2: iter([100, 101, 101])}

        def read(task, count, timeout, dest, size, received, reserved):
            dest[:] = [next(samples[task.value]) for _ in range(count)]
            received._obj.value = count

        self.daq.DAQmxReadCounterU32.side_effect = read
        actual = self.card.lockin_read(3, 1.)
        self.assertEqual(actual.dtype, np.uint32)
        self.assertEqual(actual.tolist(), [[0xffffffff, 0, 2], [100, 101, 101]])
        self.assertEqual(self.daq.DAQmxStartTask.call_count, 2)
        for call in self.daq.DAQmxCfgSampClkTiming.call_args_list:
            self.assertEqual(call[0][1:], ('/Dev1/PFI9', 2000, self.daq.DAQmx_Val_Rising,
                                           self.daq.DAQmx_Val_FiniteSamps, 3))
        self.card.lockin_close()
        self.assertEqual(self.daq.DAQmxClearTask.call_count, 2)

    def test_shared_mw_clock_retriggers_each_pair_after_programmed_delay(self):
        t = SimpleNamespace(acquisition_hz=20000., samples_per_half=10, delay_ns=800.)
        self.card.lockin_arm(41, 20000., '/Dev1/PFI9', shared_timing=t)
        clock = self.card._lockin_clock_task
        self.daq.DAQmxCreateCOPulseChanTicks.assert_called_once_with(
            clock, '/Dev1/Ctr2', '', '/Dev1/100MHzTimebase', self.daq.DAQmx_Val_Low, 80, 4998, 2)
        self.daq.DAQmxCfgDigEdgeStartTrig.assert_called_once_with(
            clock, '/Dev1/PFI9', self.daq.DAQmx_Val_Rising)
        self.daq.DAQmxSetCOPulseTerm.assert_called_once_with(clock, '/Dev1/Ctr2', '')
        self.daq.DAQmxSetStartTrigRetriggerable.assert_called_once_with(clock, True)
        self.daq.DAQmxSetCOEnableInitialDelayOnRetrigger.assert_called_once_with(
            clock, '/Dev1/Ctr2', True)
        self.daq.DAQmxCfgImplicitTiming.assert_called_once_with(clock, self.daq.DAQmx_Val_FiniteSamps, 20)
        for args, _ in self.daq.DAQmxCfgSampClkTiming.call_args_list:
            self.assertEqual(args[1], '/Dev1/Ctr2InternalOutput')
            self.assertEqual(args[-1], 41)
        self.assertEqual([args[0].value for args, _ in self.daq.DAQmxStartTask.call_args_list],
                         [2, 3, 1])
        self.card.lockin_close()
        self.assertIsNone(self.card._lockin_clock_task)
        self.assertEqual(self.daq.DAQmxClearTask.call_count, 3)

    def test_shared_clock_is_cleared_on_arm_failure(self):
        self.daq.DAQmxCfgDigEdgeStartTrig.side_effect = IOError('Cannot route trigger')
        t = SimpleNamespace(acquisition_hz=20000., samples_per_half=10, delay_ns=800.)
        with self.assertRaisesRegex(IOError, 'Cannot route trigger'):
            self.card.lockin_arm(21, 20000., shared_timing=t)
        self.daq.DAQmxClearTask.assert_called_once()
        self.assertIsNone(self.card._lockin_clock_task)

    def test_no_first_marker(self):
        self.card.lockin_arm(4001, 1000)
        self.daq.DAQmxReadCounterU32.side_effect = IOError('Timeout')
        with self.assertRaisesRegex(RuntimeError, 'PFI9 after 0 of 4001'):
            self.card.lockin_read(4001, 30.)
        self.assertLess(self.daq.DAQmxReadCounterU32.call_args[0][2], 1.1)
        self.card.log.warning.assert_called_once()

    def test_marker_train_stops_midway(self):
        self.card.lockin_arm(4001, 1000)

        def read(task, count, timeout, dest, size, received, reserved):
            if count == 1:
                received._obj.value = 1
                return
            received._obj.value = 2
            raise IOError('DAQmx timeout after two more edges')

        self.daq.DAQmxReadCounterU32.side_effect = read
        with self.assertRaisesRegex(RuntimeError, 'PFI9 after 3 of 4001'):
            self.card.lockin_read(4001, 30.)
        self.assertLess(self.daq.DAQmxReadCounterU32.call_args[0][2], 1.3)
        self.card.log.warning.assert_called_once()

    def test_releases_created_tasks_if_second_counter_is_busy(self):
        self.daq.DAQmxStartTask.side_effect = [None, IOError('Counter is busy')]
        with self.assertRaises(IOError):
            self.card.lockin_arm(3, 2000)
        self.assertEqual(self.daq.DAQmxClearTask.call_count, 2)
        self.assertFalse(self.card._lockin_tasks)

    def test_scan_line_releases_shared_counter_only_after_its_final_read(self):
        card = self.card
        card._line_length = 2
        card._RWTimeout = 1
        card._scanner_clock_frequency = 100
        card._scanner_ai_channels = []
        card._active_scanner_counter_channels = card._scanner_counter_channels = ['Ctr3', 'Ctr0']
        card._scanner_counter_daq_tasks = ['scanner3', 'scanner0']
        card.get_scanner_count_channels.return_value = ['Ctr3', 'Ctr0']
        events = []
        self.daq.DAQmxStopTask.side_effect = lambda task: events.append(('stop', task))
        self.daq.DAQmxTaskControl.side_effect = lambda task, action: events.append(('release', task))

        def read(task, count, timeout, dest, size, received, reserved):
            events.append(('read', task))
            dest[:] = 1

        self.daq.DAQmxReadCounterU32.side_effect = read
        data = driver.NationalInstrumentsXSeries.scan_line(card, np.zeros((3, 2)))
        np.testing.assert_equal(data, np.full((2, 2), 200))
        self.assertEqual([e for e in events if e[1] == 'scanner3'],
                         [('stop', 'scanner3'), ('read', 'scanner3'),
                          ('stop', 'scanner3'), ('release', 'scanner3')])
        self.daq.DAQmxTaskControl.assert_called_once_with('scanner3', self.daq.DAQmx_Val_Task_Unreserve)
