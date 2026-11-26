# -*- coding: utf-8 -*-
"""
Logic module for a simple manual control panel: continuous (CW) laser and
microwave switching via a pulse generator, plus a static laser-power voltage
via a ProcessControlInterface hardware (e.g. an AOM RF-power analog output).

The CW state is realised as a continuously looping single-instruction pulse
program on the pulse generator ("idle DC" output). Loading and running a real
pulse sequence on the same pulse generator overrides this CW state.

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

from qtpy import QtCore

from logic.generic_logic import GenericLogic
from core.connector import Connector
from core.configoption import ConfigOption
from core.util.mutex import Mutex


class LaserMwControlLogic(GenericLogic):
    """ Manual CW control of laser + MW (via a pulse generator) and laser power
    (via a process-control analog output).

    Example config for copy-paste:

        laser_mw_control_logic:
            module.Class: 'laser_mw_control_logic.LaserMwControlLogic'
            laser_channel: 0    # pulse generator flag bit for the laser
            mw_channel: 1       # pulse generator flag bit for the MW
            connect:
                pulser: 'pulseblaster'
                aom: 'aom_power'
    """

    pulser = Connector(interface='PulserInterface')
    aom = Connector(interface='ProcessControlInterface')

    _laser_channel = ConfigOption('laser_channel', default=0)
    _mw_channel = ConfigOption('mw_channel', default=1)

    # laser_on (bool), mw_on (bool)
    sigStateChanged = QtCore.Signal(bool, bool)
    # laser power voltage (float)
    sigVoltageChanged = QtCore.Signal(float)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = Mutex()
        self._laser_on = False
        self._mw_on = False

    def on_activate(self):
        """ Start from a defined OFF state. """
        self._laser_on = False
        self._mw_on = False
        self._apply_cw_state()
        self.sigStateChanged.emit(self._laser_on, self._mw_on)
        self.sigVoltageChanged.emit(self.get_laser_voltage())

    def on_deactivate(self):
        """ Switch everything off on shutdown. """
        try:
            self._laser_on = False
            self._mw_on = False
            self._apply_cw_state()
        except Exception:
            self.log.exception('Error while switching off on deactivate.')

    # =========================================================================
    #  CW laser / MW control
    # =========================================================================

    def _apply_cw_state(self):
        """ Program the pulse generator to hold the current CW channel state. """
        ch_list = []
        if self._laser_on:
            ch_list.append(int(self._laser_channel))
        if self._mw_on:
            ch_list.append(int(self._mw_channel))
        with self._lock:
            # A single looping instruction => continuous DC output on the
            # selected channels (empty list => all channels low).
            self.pulser().activate_channels(ch_list=ch_list, immediate_start=True)

    @property
    def laser_on(self):
        return self._laser_on

    @property
    def mw_on(self):
        return self._mw_on

    def set_laser(self, on):
        """ Turn the CW laser on or off.

        @param bool on: desired laser state
        """
        self._laser_on = bool(on)
        self._apply_cw_state()
        self.sigStateChanged.emit(self._laser_on, self._mw_on)

    def set_mw(self, on):
        """ Turn the CW microwave on or off.

        @param bool on: desired MW state
        """
        self._mw_on = bool(on)
        self._apply_cw_state()
        self.sigStateChanged.emit(self._laser_on, self._mw_on)

    # =========================================================================
    #  Laser power (AOM voltage)
    # =========================================================================

    def set_laser_voltage(self, voltage):
        """ Set the laser-power control voltage (AOM RF power).

        @param float voltage: control voltage
        """
        self.aom().set_control_value(float(voltage))
        self.sigVoltageChanged.emit(self.get_laser_voltage())

    def get_laser_voltage(self):
        """ @return float: the current laser-power control voltage """
        return float(self.aom().get_control_value())

    def get_voltage_limits(self):
        """ @return tuple(float, float): (min, max) allowed control voltage """
        return self.aom().get_control_limit()

    def get_voltage_unit(self):
        """ @return tuple(str, str): (abbreviation, full name) of the unit """
        return self.aom().get_control_unit()
