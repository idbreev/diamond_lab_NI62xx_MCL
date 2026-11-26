# -*- coding: utf-8 -*-
"""
Qudi hardware module: static analog voltage output on a National Instruments
DAQ analog-output channel, exposed through the ProcessControlInterface.

Intended use on this setup: drive '/Dev1/ao3' which sets the AOM RF power
(i.e. the laser power). The value is written on demand (software timed) and the
DAC holds it until changed, so it coexists with the confocal scanner's AO task
on the same board (verified: separate on-demand AO tasks may run concurrently
on the PCIe-6323).

Qudi is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

Qudi is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Qudi. If not, see <http://www.gnu.org/licenses/>.

Copyright (c) the Qudi Developers. See the COPYRIGHT.txt file at the
top-level directory of this distribution and at <https://github.com/Ulm-IQO/qudi/>
"""

import ctypes
import numpy as np
import PyDAQmx as daq

from core.module import Base
from core.configoption import ConfigOption
from core.util.mutex import Mutex
from interface.process_control_interface import ProcessControlInterface


class NIAnalogOutput(Base, ProcessControlInterface):
    """ Set a static voltage on a single NI DAQ analog output channel.

    Example config for copy-paste:

        aom_power:
            module.Class: 'ni_analog_output.NIAnalogOutput'
            channel: '/Dev1/ao3'
            voltage_min: 0.0        # V
            voltage_max: 10.0       # V
            initial_voltage: 0.0    # V, written on activation
            unit: 'V'               # control-value unit shown in the GUI
    """

    _channel = ConfigOption('channel', missing='error')
    _v_min = ConfigOption('voltage_min', default=0.0)
    _v_max = ConfigOption('voltage_max', default=10.0)
    _v_init = ConfigOption('initial_voltage', default=0.0)
    _unit = ConfigOption('unit', default='V')

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lock = Mutex()
        self._task = None
        self._current_value = 0.0

    def on_activate(self):
        """ Create the AO task and write the initial voltage. """
        if self._v_min > self._v_max:
            self.log.error('voltage_min ({0}) must not exceed voltage_max ({1}).'
                           ''.format(self._v_min, self._v_max))
            return -1

        chan = self._channel.encode() if isinstance(self._channel, str) else self._channel
        try:
            self._task = daq.TaskHandle()
            daq.DAQmxCreateTask(b'', ctypes.byref(self._task))
            daq.DAQmxCreateAOVoltageChan(
                self._task, chan, b'',
                float(self._v_min), float(self._v_max),
                daq.DAQmx_Val_Volts, None)
            # software-timed, single-sample-on-demand generation
            daq.DAQmxSetSampTimingType(self._task, daq.DAQmx_Val_OnDemand)
        except daq.DAQError as err:
            self.log.error('Could not set up AO task on "{0}": {1}'
                           ''.format(self._channel, err))
            self._task = None
            return -1

        self.set_control_value(self._v_init)
        return 0

    def on_deactivate(self):
        """ Set the output to the lower limit (safe/off) and release the task. """
        if self._task is not None:
            try:
                self.set_control_value(self._v_min)
                daq.DAQmxStopTask(self._task)
                daq.DAQmxClearTask(self._task)
            except daq.DAQError as err:
                self.log.warning('Error while releasing AO task: {0}'.format(err))
            finally:
                self._task = None

    # =========================================================================
    #  ProcessControlInterface
    # =========================================================================

    def set_control_value(self, value, channel=None):
        """ Write a voltage to the analog output channel.

        @param float value: voltage to set, clipped to [voltage_min, voltage_max]
        @param int channel: ignored, this module controls a single channel
        """
        if self._task is None:
            self.log.error('AO task not initialised; cannot set value.')
            return
        value = float(value)
        clipped = min(max(value, self._v_min), self._v_max)
        if clipped != value:
            self.log.warning('Requested {0} {2} out of range [{3}, {4}] {2}; '
                             'clipped to {1} {2}.'.format(
                                 value, clipped, self._unit, self._v_min, self._v_max))
        with self._lock:
            written = daq.int32()
            try:
                daq.DAQmxWriteAnalogF64(
                    self._task, 1, True, 10.0, daq.DAQmx_Val_GroupByChannel,
                    np.array([clipped], dtype=np.float64),
                    ctypes.byref(written), None)
            except daq.DAQError as err:
                self.log.error('Failed to write {0} {1} to {2}: {3}'.format(
                    clipped, self._unit, self._channel, err))
                return
            self._current_value = clipped

    def get_control_value(self, channel=None):
        """ Return the last voltage written to the channel.

        NI analog outputs have no readback, so the cached set value is returned.
        """
        return self._current_value

    def get_control_unit(self, channel=None):
        """ Return the control-value unit as (abbreviation, full name). """
        names = {'V': 'volt', 'mV': 'millivolt'}
        return self._unit, names.get(self._unit, self._unit)

    def get_control_limit(self, channel=None):
        """ Return (low, high) limits of the control value. """
        return self._v_min, self._v_max
