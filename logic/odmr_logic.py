# -*- coding: utf-8 -*-

"""
This file contains the Qudi Logic module base class.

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
from collections import OrderedDict
from interface.microwave_interface import MicrowaveMode
from interface.microwave_interface import TriggerEdge
import numpy as np
import time
import datetime
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

from logic.generic_logic import GenericLogic
from core.util.mutex import Mutex
from core.connector import Connector
from core.configoption import ConfigOption
from core.statusvariable import StatusVar


class ODMRLogic(GenericLogic):
    """This is the Logic class for ODMR."""

    # declare connectors
    odmrcounter = Connector(interface='ODMRCounterInterface')
    fitlogic = Connector(interface='FitLogic')
    microwave1 = Connector(interface='MicrowaveInterface')
    savelogic = Connector(interface='SaveLogic')
    taskrunner = Connector(interface='TaskRunner')

    # config option
    mw_scanmode = ConfigOption(
        'scanmode',
        'LIST',
        missing='warn',
        converter=lambda x: MicrowaveMode[x.upper()])

    clock_frequency = StatusVar('clock_frequency', 200)
    cw_mw_frequency = StatusVar('cw_mw_frequency', 2870e6)
    cw_mw_power = StatusVar('cw_mw_power', -30)
    sweep_mw_power = StatusVar('sweep_mw_power', -30)
    fit_range = StatusVar('fit_range', 0)
    mw_starts = StatusVar('mw_starts', [2800e6])
    mw_stops = StatusVar('mw_stops', [2950e6])
    mw_steps = StatusVar('mw_steps', [2e6])
    run_time = StatusVar('run_time', 60)
    number_of_lines = StatusVar('number_of_lines', 50)
    ranges = StatusVar('ranges', 1)
    fc = StatusVar('fits', None)
    lines_to_average = StatusVar('lines_to_average', 0)
    _oversampling = StatusVar('oversampling', default=10)
    _lock_in_active = StatusVar('lock_in_active', default=False)
    hardware_lockin = StatusVar('hardware_lockin', False)
    lockin_divisor = StatusVar('lockin_divisor', 1)
    lockin_delay_ns = StatusVar('lockin_delay_ns', 800)
    lockin_sync_source = StatusVar('lockin_sync_source', 'marker')
    _shuffle_active = StatusVar('shuffle_active', default=True)

    # Internal signals
    sigNextLine = QtCore.Signal()

    # Update signals, e.g. for GUI module
    sigParameterUpdated = QtCore.Signal(dict)
    sigOutputStateUpdated = QtCore.Signal(str, bool)
    sigDelayCalibrationFinished = QtCore.Signal(bool, str)
    sigOdmrPlotsUpdated = QtCore.Signal(np.ndarray, np.ndarray, np.ndarray)
    sigOdmrFitUpdated = QtCore.Signal(np.ndarray, np.ndarray, dict, str)
    sigOdmrElapsedTimeUpdated = QtCore.Signal(float, int)

    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        self.threadlock = Mutex()

    def on_activate(self):
        """
        Initialisation performed during activation of the module.
        """
        # Get connectors
        self._mw_device = self.microwave1()
        self._fit_logic = self.fitlogic()
        self._odmr_counter = self.odmrcounter()
        self._save_logic = self.savelogic()
        self._taskrunner = self.taskrunner()

        # Get hardware constraints
        limits = self.get_hw_constraints()

        # Set/recall microwave source parameters
        self.cw_mw_frequency = limits.frequency_in_range(self.cw_mw_frequency)
        self.cw_mw_power = limits.power_in_range(self.cw_mw_power)
        self.sweep_mw_power = limits.power_in_range(self.sweep_mw_power)
        self._odmr_counter.oversampling = self._oversampling
        self._odmr_counter.lock_in_active = self._lock_in_active

        # Set the trigger polarity (RISING/FALLING) of the mw-source input trigger
        # theoretically this can be changed, but the current counting scheme will not support that
        self.mw_trigger_pol = TriggerEdge.RISING
        self.set_trigger(self.mw_trigger_pol, self.clock_frequency)

        # Elapsed measurement time and number of sweeps
        self.elapsed_time = 0.0
        self.elapsed_sweeps = 0

        self.range_to_fit = 0
        self.matrix_range = 0
        self.fits_performed = {}

        self.frequency_lists = []
        self.final_freq_list = []
        self.shuffled_list = []  # Shuffled list of frequencies
        self.shuffle_order = []  # Shuffle order

        # Set flags
        # for stopping a measurement
        self._stopRequested = False
        # for clearing the ODMR data during a measurement
        self._clearOdmrData = False

        # Initalize the ODMR data arrays (mean signal and sweep matrix)
        self.lockin_data_settings = None
        self.lockin_on_counts = self.lockin_off_counts = None
        self._initialize_odmr_plots()
        # Raw data array
        self.odmr_raw_data = np.zeros_like(self.odmr_plot_xy)

        # Switch off microwave and set CW frequency and power
        self.mw_off()
        self.set_cw_parameters(self.cw_mw_frequency, self.cw_mw_power)

        # Connect signals
        self.sigNextLine.connect(self._scan_odmr_line, QtCore.Qt.QueuedConnection)
        return

    def on_deactivate(self):
        """ Deinitialisation performed during deactivation of the module.
        """
        # Stop measurement if it is still running
        if self.module_state() == 'locked':
            self.stop_odmr_scan()
        timeout = 30.0
        start_time = time.time()
        while self.module_state() == 'locked':
            time.sleep(0.5)
            timeout -= (time.time() - start_time)
            if timeout <= 0.0:
                self.log.error('Failed to properly deactivate odmr logic. Odmr scan is still '
                               'running but can not be stopped after 30 sec.')
                break
        # Switch off microwave source for sure (also if CW mode is active or module is still locked)
        self._mw_device.off()
        # Disconnect signals
        self.sigNextLine.disconnect()

    @fc.constructor
    def sv_set_fits(self, val):
        # Setup fit container
        fc = self.fitlogic().make_fit_container('ODMR sum', '1d')
        fc.set_units(['Hz', 'c/s'])
        if isinstance(val, dict) and len(val) > 0:
            fc.load_from_dict(val)
        else:
            d1 = OrderedDict()
            d1['Lorentzian dip'] = {
                'fit_function': 'lorentzian',
                'estimator': 'dip'
            }
            d1['Two Lorentzian dips'] = {
                'fit_function': 'lorentziandouble',
                'estimator': 'dip'
            }
            d1['N14'] = {
                'fit_function': 'lorentziantriple',
                'estimator': 'N14'
            }
            d1['N15'] = {
                'fit_function': 'lorentziandouble',
                'estimator': 'N15'
            }
            d1['Two Gaussian dips'] = {
                'fit_function': 'gaussiandouble',
                'estimator': 'dip'
            }
            default_fits = OrderedDict()
            default_fits['1d'] = d1
            fc.load_from_dict(default_fits)
        return fc

    @fc.representer
    def sv_get_fits(self, val):
        """ save configured fits """
        if len(val.fit_list) > 0:
            return val.save_to_dict()
        else:
            return None

    def _initialize_odmr_plots(self):
        """ Initializing the ODMR plots (line and matrix). """

        final_freq_list = []
        self.frequency_lists = []
        for mw_start, mw_stop, mw_step in zip(self.mw_starts, self.mw_stops, self.mw_steps):
            freqs = np.arange(mw_start, mw_stop + mw_step, mw_step)
            final_freq_list.extend(freqs)
            self.frequency_lists.append(freqs)

        if self.lockin_data_settings is not None:
            offset = 0
            self.frequency_lists = []
            for size in self._lockin_range_sizes:
                self.frequency_lists.append(self.final_freq_list[offset:offset + size])
                offset += size
        if type(self.final_freq_list) == list:
            self.final_freq_list = np.array(final_freq_list)

        self.odmr_plot_x = np.array(self.final_freq_list)
        self.odmr_plot_y = np.zeros([len(self.get_odmr_channels()), self.odmr_plot_x.size])

        rows = self.number_of_lines
        if self.hardware_lockin:
            # Keep the visible history under 16 MiB, independent of scan duration.
            rows = max(1, min(rows, (16 * 1024**2) // max(1, self.odmr_plot_y.nbytes)))
        self.odmr_plot_xy = np.zeros((rows,) + self.odmr_plot_y.shape)

        range_to_fit = self.range_to_fit

        self.odmr_fit_x = np.arange(self.mw_starts[range_to_fit],
                                    self.mw_stops[range_to_fit] + self.mw_steps[range_to_fit],
                                    self.mw_steps[range_to_fit])

        self.odmr_fit_y = np.zeros(self.odmr_fit_x.size)

        self.sigOdmrPlotsUpdated.emit(self.odmr_plot_x, self.odmr_plot_y, self.odmr_plot_xy)
        current_fit = self.fc.current_fit
        self.sigOdmrFitUpdated.emit(self.odmr_fit_x, self.odmr_fit_y, {}, current_fit)
        return

    def set_trigger(self, trigger_pol, frequency):
        """
        Set trigger polarity of external microwave trigger (for list and sweep mode).

        @param object trigger_pol: one of [TriggerEdge.RISING, TriggerEdge.FALLING]
        @param float frequency: trigger frequency during ODMR scan

        @return object: actually set trigger polarity returned from hardware
        """
        if self._lock_in_active and not self.hardware_lockin:
            frequency = frequency / self._oversampling

        if self.module_state() != 'locked':
            self.mw_trigger_pol, triggertime = self._mw_device.set_ext_trigger(trigger_pol, 1 / frequency)
        else:
            self.log.warning('set_trigger failed. Logic is locked.')

        update_dict = {'trigger_pol': self.mw_trigger_pol}
        self.sigParameterUpdated.emit(update_dict)
        return self.mw_trigger_pol

    def set_average_length(self, lines_to_average):
        """
        Sets the number of lines to average for the sum of the data

        @param int lines_to_average: desired number of lines to average (0 means all)

        @return int: actually set lines to average
        """
        self.lines_to_average = int(lines_to_average)

        if self.lockin_data_settings is not None:
            # Hardware contrast always uses the total photons from all completed sweeps.
            return self.lines_to_average
        if self.lines_to_average <= 0:
            self.odmr_plot_y = np.mean(
                self.odmr_raw_data[:max(1, self.elapsed_sweeps), :, :],
                axis=0,
                dtype=np.float64
            )
        else:
            self.odmr_plot_y = np.mean(
                self.odmr_raw_data[:max(1, min(self.lines_to_average, self.elapsed_sweeps)), :, :],
                axis=0,
                dtype=np.float64
            )

        self.sigOdmrPlotsUpdated.emit(self.odmr_plot_x, self.odmr_plot_y, self.odmr_plot_xy)
        self.sigParameterUpdated.emit({'average_length': self.lines_to_average})
        return self.lines_to_average

    def set_clock_frequency(self, clock_frequency):
        """
        Sets the frequency of the counter clock

        @param int clock_frequency: desired frequency of the clock

        @return int: actually set clock frequency
        """
        # checks if scanner is still running
        if self.module_state() != 'locked' and isinstance(clock_frequency, (int, float)) and clock_frequency >= 1:
            self.clock_frequency = int(clock_frequency)
        else:
            self.log.warning('set_clock_frequency failed. Logic is either locked or input value is '
                             'no integer or float.')

        update_dict = {'clock_frequency': self.clock_frequency}
        self.sigParameterUpdated.emit(update_dict)
        return self.clock_frequency

    @property
    def oversampling(self):
        return self._oversampling

    @oversampling.setter
    def oversampling(self, oversampling):
        """
        Sets the frequency of the counter clock

        @param int oversampling: desired oversampling per frequency step
        """
        # checks if scanner is still running
        if self.module_state() != 'locked' and isinstance(oversampling, (int, float)):
            self._oversampling = int(oversampling)
            self._odmr_counter.oversampling = self._oversampling
        else:
            self.log.warning('setter of oversampling failed. Logic is either locked or input value is '
                             'no integer or float.')

        update_dict = {'oversampling': self._oversampling}
        self.sigParameterUpdated.emit(update_dict)

    def set_oversampling(self, oversampling):
        self.oversampling = oversampling
        return self.oversampling

    @property
    def lock_in(self):
        return self._lock_in_active

    @lock_in.setter
    def lock_in(self, active):
        """
        Sets the frequency of the counter clock

        @param bool active: specify if signal should be detected with lock in
        """
        # checks if scanner is still running
        if self.module_state() != 'locked' and isinstance(active, bool):
            self._lock_in_active = active
            self._odmr_counter.lock_in_active = self._lock_in_active
        else:
            self.log.warning('setter of lock in failed. Logic is either locked or input value is no boolean.')

        update_dict = {'lock_in': self._lock_in_active}
        self.sigParameterUpdated.emit(update_dict)

    def set_lock_in(self, active):
        self.lock_in = active
        return self.lock_in

    def set_hardware_lockin(self, enabled, divisor, delay_ns, sync_source=None):
        if sync_source is None:
            sync_source = self.lockin_sync_source
        if (self.module_state() != 'locked' and sync_source in ('marker', 'mw')
                and 1 <= divisor <= 4096 and delay_ns >= 0):
            self.hardware_lockin = bool(enabled)
            self.lockin_divisor = int(divisor)
            self.lockin_delay_ns = int(delay_ns)
            self.lockin_sync_source = sync_source
            if enabled and self._lock_in_active:
                self.set_lock_in(False)
        self.sigParameterUpdated.emit({'hardware_lockin': self.hardware_lockin,
                                       'lockin_divisor': self.lockin_divisor,
                                       'lockin_delay_ns': self.lockin_delay_ns,
                                       'lockin_sync_source': self.lockin_sync_source})

    @QtCore.Slot(float, int)
    def measure_lockin_delay(self, frequency_hz, channel_index=0):
        """Measure the response at one resonance and apply a resolved delay."""
        if self.module_state() == 'locked' or not self.hardware_lockin:
            self.sigDelayCalibrationFinished.emit(False, 'Enable hardware lock-in and stop the scan first.')
            return
        self.module_state.lock()
        try:
            if self._mw_device.get_status()[1]:
                raise ValueError('Turn off the microwave output before measuring the delay.')
            limits = self.get_hw_constraints()
            if not limits.min_frequency <= frequency_hz <= limits.max_frequency:
                raise ValueError('The dip frequency is outside the source range.')
            result = self._odmr_counter.calibrate_lockin_delay(
                frequency_hz, self.sweep_mw_power, self.clock_frequency, self.lockin_divisor,
                self.lockin_delay_ns, self.lockin_sync_source, channel_index=channel_index)
            delay, resolution = result['delay_ns'], result['resolution_ns']
            if not (np.isfinite(delay) and 0 <= delay <= 1000000000 and
                    np.isfinite(resolution) and resolution > 0):
                raise ValueError('The measurement did not resolve a usable delay.')
            self.lockin_delay_ns = int(round(delay))
            text = 'Applied {} ns at {:g} MHz (resolution {:g} ns).'.format(
                self.lockin_delay_ns, frequency_hz / 1e6, resolution)
            if 'frequency_hz' in result:
                text += ' Measured at {:g} Hz modulation.'.format(result['frequency_hz'])
            self.sigParameterUpdated.emit({'lockin_delay_ns': self.lockin_delay_ns})
            success = True
        except Exception as error:
            success, text = False, str(error)
            self.log.warning('ODMR delay estimate failed: %s', error)
        finally:
            self.module_state.unlock()
        try:
            self.sigOutputStateUpdated.emit(*self._mw_device.get_status())
        except Exception:
            self.log.warning('Could not read the microwave output state after calibration.')
        self.sigDelayCalibrationFinished.emit(success, text)

    def set_shuffle(self, active):
        self._shuffle_active = active
        update_dict = {'shuffle': self._shuffle_active}
        self.sigParameterUpdated.emit(update_dict)
        return self._shuffle_active

    def set_matrix_line_number(self, number_of_lines):
        """
        Sets the number of lines in the ODMR matrix

        @param int number_of_lines: desired number of matrix lines

        @return int: actually set number of matrix lines
        """
        if isinstance(number_of_lines, int):
            self.number_of_lines = number_of_lines
        else:
            self.log.warning('set_matrix_line_number failed. '
                             'Input parameter number_of_lines is no integer.')

        update_dict = {'number_of_lines': self.number_of_lines}
        self.sigParameterUpdated.emit(update_dict)
        return self.number_of_lines

    def set_runtime(self, runtime):
        """
        Sets the runtime for ODMR measurement

        @param float runtime: desired runtime in seconds

        @return float: actually set runtime in seconds
        """
        if isinstance(runtime, (int, float)):
            self.run_time = runtime
        else:
            self.log.warning('set_runtime failed. Input parameter runtime is no integer or float.')

        update_dict = {'run_time': self.run_time}
        self.sigParameterUpdated.emit(update_dict)
        return self.run_time

    def set_cw_parameters(self, frequency, power):
        """ Set the desired new cw mode parameters.

        @param float frequency: frequency to set in Hz
        @param float power: power to set in dBm

        @return (float, float): actually set frequency in Hz, actually set power in dBm
        """
        if self.module_state() != 'locked' and isinstance(frequency, (int, float)) and isinstance(power, (int, float)):
            constraints = self.get_hw_constraints()
            frequency_to_set = constraints.frequency_in_range(frequency)
            power_to_set = constraints.power_in_range(power)
            self.cw_mw_frequency, self.cw_mw_power, dummy = self._mw_device.set_cw(frequency_to_set,
                                                                                   power_to_set)
        else:
            self.log.warning('set_cw_frequency failed. Logic is either locked or input value is '
                             'no integer or float.')

        param_dict = {'cw_mw_frequency': self.cw_mw_frequency, 'cw_mw_power': self.cw_mw_power}
        self.sigParameterUpdated.emit(param_dict)
        return self.cw_mw_frequency, self.cw_mw_power

    def set_sweep_parameters(self, starts, stops, steps, power):
        """ Set the desired frequency parameters for list and sweep mode

        @param list starts: list of start frequencies to set in Hz
        @param list stops: list of stop frequencies to set in Hz
        @param list steps: list of step frequencies to set in Hz
        @param list power: mw power to set in dBm

        @return list, list, list, float: current start_freq, current stop_freq,
                                            current freq_step, current power
        """
        limits = self.get_hw_constraints()
        # as everytime all the elements are read when editing of a box is finished
        # also need to reset the lists in this case
        self.mw_starts = []
        self.mw_steps = []
        self.mw_stops = []

        if self.module_state() != 'locked':
            for start, step, stop in zip(starts, steps, stops):
                if isinstance(start, (int, float)):
                    self.mw_starts.append(limits.frequency_in_range(start))
                if isinstance(stop, (int, float)) and isinstance(step, (int, float)):
                    if stop <= start:
                        stop = start + step
                    self.mw_stops.append(limits.frequency_in_range(stop))
                    if self.mw_scanmode == MicrowaveMode.LIST:
                        self.mw_steps.append(limits.list_step_in_range(step))
                    elif self.mw_scanmode == MicrowaveMode.SWEEP:
                        if self.ranges == 1:
                            self.mw_steps.append(limits.sweep_step_in_range(step))
                        else:
                            self.log.error("Sweep mode will only work with one frequency range.")

            if isinstance(power, (int, float)):
                self.sweep_mw_power = limits.power_in_range(power)
        else:
            self.log.warning('set_sweep_parameters failed. Logic is locked.')

        param_dict = {'mw_starts': self.mw_starts, 'mw_stops': self.mw_stops, 'mw_steps': self.mw_steps,
                      'sweep_mw_power': self.sweep_mw_power}
        self.sigParameterUpdated.emit(param_dict)
        return self.mw_starts, self.mw_stops, self.mw_steps, self.sweep_mw_power

    def mw_cw_on(self):
        """
        Switching on the mw source in cw mode.

        @return str, bool: active mode ['cw', 'list', 'sweep'], is_running
        """
        if self.module_state() == 'locked':
            self.log.error('Can not start microwave in CW mode. ODMRLogic is already locked.')
        else:
            self.cw_mw_frequency, \
            self.cw_mw_power, \
            mode = self._mw_device.set_cw(self.cw_mw_frequency, self.cw_mw_power)
            param_dict = {'cw_mw_frequency': self.cw_mw_frequency, 'cw_mw_power': self.cw_mw_power}
            self.sigParameterUpdated.emit(param_dict)
            if mode != 'cw':
                self.log.error('Switching to CW microwave output mode failed.')
            else:
                err_code = self._mw_device.cw_on()
                if err_code < 0:
                    self.log.error('Activation of microwave output failed.')

        mode, is_running = self._mw_device.get_status()
        self.sigOutputStateUpdated.emit(mode, is_running)
        return mode, is_running

    def mw_sweep_on(self):
        """
        Switching on the mw source in list/sweep mode.

        @return str, bool: active mode ['cw', 'list', 'sweep'], is_running
        """

        limits = self.get_hw_constraints()
        param_dict = {}
        self.final_freq_list = []
        self.shuffled_list = []
        if self.mw_scanmode == MicrowaveMode.LIST:
            final_freq_list = []
            hardware_bin_order = []
            range_sizes = []
            used_starts = []
            used_steps = []
            used_stops = []
            for mw_start, mw_stop, mw_step in zip(self.mw_starts, self.mw_stops, self.mw_steps):
                num_steps = int(np.rint((mw_stop - mw_start) / mw_step))
                end_freq = mw_start + num_steps * mw_step
                freq_list = np.linspace(mw_start, end_freq, num_steps + 1)
                # adjust the end frequency in order to have an integer multiple of step size
                # The master module (i.e. GUI) will be notified about the changed end frequency

                range_sizes.append(len(freq_list))
                final_freq_list.extend(freq_list)

                # Shuffle frequency list if enabled in settings:
                if self._shuffle_active:
                    if self.hardware_lockin:
                        # Track bin identities, even when two ranges overlap.
                        order = np.random.permutation(len(freq_list))
                        hardware_bin_order.extend(len(hardware_bin_order) + order)
                        freq_list = freq_list[order]
                    else:
                        np.random.shuffle(freq_list)
                    self.shuffled_list.extend(freq_list)

                used_starts.append(mw_start)
                used_steps.append(mw_step)
                used_stops.append(end_freq)

            if self._shuffle_active:
                self.shuffled_list = np.array(self.shuffled_list)
                self.shuffle_order = np.argsort(hardware_bin_order if self.hardware_lockin
                                               else self.shuffled_list)
                final_freq_list = self.shuffled_list
            else:
                final_freq_list = np.array(final_freq_list)

            if len(final_freq_list) >= limits.list_maxentries:
                self.log.error('Number of frequency steps too large for microwave device.')
                mode, is_running = self._mw_device.get_status()
                self.sigOutputStateUpdated.emit(mode, is_running)
                return mode, is_running
            freq_list, self.sweep_mw_power, mode = self._mw_device.set_list(final_freq_list,
                                                                            self.sweep_mw_power)

            self.final_freq_list = np.sort(freq_list)  # Must be sorted, since do_fit() and gui.update_plots() rely on that
            if self.hardware_lockin:
                self._lockin_range_sizes = range_sizes
                self.final_freq_list = np.asarray(freq_list)
                if self._shuffle_active:
                    self.final_freq_list = self.final_freq_list[self.shuffle_order]
            self.mw_starts = used_starts
            self.mw_stops = used_stops
            self.mw_steps = used_steps
            param_dict = {'mw_starts': used_starts, 'mw_stops': used_stops,
                          'mw_steps': used_steps, 'sweep_mw_power': self.sweep_mw_power}

            self.sigParameterUpdated.emit(param_dict)

        elif self.mw_scanmode == MicrowaveMode.SWEEP:
            if self.ranges == 1:
                mw_stop = self.mw_stops[0]
                mw_step = self.mw_steps[0]
                mw_start = self.mw_starts[0]

                if np.abs(mw_stop - mw_start) / mw_step >= limits.sweep_maxentries:
                    self.log.warning('Number of frequency steps too large for microwave device. '
                                     'Lowering resolution to fit the maximum length.')
                    mw_step = np.abs(mw_stop - mw_start) / (limits.list_maxentries - 1)
                    self.sigParameterUpdated.emit({'mw_steps': [mw_step]})

                sweep_return = self._mw_device.set_sweep(
                    mw_start, mw_stop, mw_step, self.sweep_mw_power)
                mw_start, mw_stop, mw_step, self.sweep_mw_power, mode = sweep_return

                param_dict = {'mw_starts': [mw_start], 'mw_stops': [mw_stop],
                              'mw_steps': [mw_step], 'sweep_mw_power': self.sweep_mw_power}
                self.final_freq_list = np.arange(mw_start, mw_stop + mw_step, mw_step)
            else:
                self.log.error('sweep mode only works for one frequency range.')

        else:
            self.log.error('Scanmode not supported. Please select SWEEP or LIST.')

        self.sigParameterUpdated.emit(param_dict)

        if mode != 'list' and mode != 'sweep':
            self.log.error('Switching to list/sweep microwave output mode failed.')
        elif self.mw_scanmode == MicrowaveMode.SWEEP:
            err_code = self._mw_device.sweep_on()
            if err_code < 0:
                self.log.error('Activation of microwave output failed.')
        else:
            err_code = self._mw_device.list_on()
            if err_code < 0:
                self.log.error('Activation of microwave output failed.')

        mode, is_running = self._mw_device.get_status()
        self.sigOutputStateUpdated.emit(mode, is_running)
        return mode, is_running

    def reset_sweep(self):
        """
        Resets the list/sweep mode of the microwave source to the first frequency step.
        """
        if self.mw_scanmode == MicrowaveMode.SWEEP:
            self._mw_device.reset_sweeppos()
        elif self.mw_scanmode == MicrowaveMode.LIST:
            self._mw_device.reset_listpos()
        return

    def mw_off(self):
        """ Switching off the MW source.

        @return str, bool: active mode ['cw', 'list', 'sweep'], is_running
        """
        error_code = self._mw_device.off()
        if error_code < 0:
            self.log.error('Switching off microwave source failed.')

        mode, is_running = self._mw_device.get_status()
        self.sigOutputStateUpdated.emit(mode, is_running)
        return mode, is_running

    def _start_odmr_counter(self):
        """
        Starting the ODMR counter and set up the clock for it.

        @return int: error code (0:OK, -1:error)
        """

        clock_status = self._odmr_counter.set_up_odmr_clock(clock_frequency=self.clock_frequency)
        if clock_status < 0:
            return -1

        counter_status = self._odmr_counter.set_up_odmr()
        if counter_status < 0:
            self._odmr_counter.close_odmr_clock()
            return -1

        return 0

    def _stop_odmr_counter(self):
        """
        Stopping the ODMR counter.

        @return int: error code (0:OK, -1:error)
        """

        ret_val1 = self._odmr_counter.close_odmr()
        if ret_val1 != 0:
            self.log.error('ODMR counter could not be stopped!')
        ret_val2 = self._odmr_counter.close_odmr_clock()
        if ret_val2 != 0:
            self.log.error('ODMR clock could not be stopped!')

        # Check with a bitwise or:
        return ret_val1 | ret_val2

    def _hardware_scan(self, resume=False, blocking=False):
        """Start or resume a scan with an external marker clock."""
        if self.module_state() == 'locked':
            return -1
        if self.mw_scanmode != MicrowaveMode.LIST:
            self.log.error('Hardware lock-in requires microwave LIST mode.')
            self.sigOutputStateUpdated.emit('list', False)
            return -1
        try:
            timing = self._odmr_counter.configure_hardware_lockin(
                True, self.clock_frequency, self.lockin_divisor, self.lockin_delay_ns,
                self.lockin_sync_source)
        except Exception:
            self.log.exception('Could not set up hardware lock-in.')
            self.sigOutputStateUpdated.emit('list', False)
            return -1

        self.module_state.lock()
        try:
            if resume and (timing != self.lockin_data_settings or
                           self._lockin_scan_spec != self._lockin_spec()):
                raise ValueError('Scan settings have changed. Start a new lock-in scan.')
            self.stopRequested = self._clearOdmrData = False
            self.fc.clear_result()
            mode, running = self.mw_sweep_on()
            if not running or mode != 'list':
                raise RuntimeError('Could not start the microwave list.')
            if resume:
                if not np.array_equal(self.odmr_plot_x, self.final_freq_list):
                    raise ValueError('Frequency bins changed. Start a new scan.')
            else:
                self.lockin_data_settings = dict(timing)
                self._lockin_scan_spec = self._lockin_spec()
                self.fits_performed = {}
                self.elapsed_time = 0.0
                self.elapsed_sweeps = 0
                self._initialize_odmr_plots()
                self.odmr_raw_data = self.odmr_plot_xy
                self.odmr_raw_data.fill(np.nan)
                self.odmr_plot_y.fill(np.nan)
                self.lockin_on_counts = np.zeros(self.odmr_plot_y.shape, dtype=np.uint64)
                self.lockin_off_counts = np.zeros_like(self.lockin_on_counts)
            self.fc.set_units(['Hz', '%'])
            self._startTime = time.time() - self.elapsed_time
            self.sigOdmrElapsedTimeUpdated.emit(self.elapsed_time, self.elapsed_sweeps)
            if not blocking:
                self.sigNextLine.emit()
                return 0
            while not self.stopRequested:
                if not self._hardware_sweep():
                    return -1
            return 0
        except Exception:
            self.log.exception('Hardware lock-in scan stopped.')
            self._finish_hardware_scan()
            return -1
        finally:
            if blocking and self.module_state() == 'locked':
                self._finish_hardware_scan()

    def _lockin_spec(self):
        return (tuple(self.mw_starts), tuple(self.mw_stops), tuple(self.mw_steps),
                self.sweep_mw_power)

    def _finish_hardware_scan(self):
        try:
            self.mw_off()
        finally:
            try:
                self._odmr_counter.configure_hardware_lockin(
                    False, self.clock_frequency, self.lockin_divisor, self.lockin_delay_ns)
            finally:
                self.module_state.unlock()
                self.sigOutputStateUpdated.emit('list', False)

    def _hardware_sweep(self):
        """Publish only full sweeps. Sum counts before taking a ratio."""
        try:
            if self._start_odmr_counter() < 0:
                raise RuntimeError('Could not arm the lock-in counter.')
            self.reset_sweep()
            failed, percent = self._odmr_counter.count_odmr(length=self.odmr_plot_x.size)
            if failed:
                return False
            on, off = self._odmr_counter.last_lockin_counts
            if self._shuffle_active:
                on, off, percent = (a[:, self.shuffle_order] for a in (on, off, percent))
            if self._clearOdmrData:
                self.lockin_on_counts.fill(0)
                self.lockin_off_counts.fill(0)
                self.odmr_raw_data.fill(np.nan)
                self._startTime = time.time()
                self.elapsed_sweeps = 0
                self._clearOdmrData = False
            self.lockin_on_counts += on
            self.lockin_off_counts += off
            difference = self.lockin_on_counts.astype(float) - self.lockin_off_counts
            self.odmr_plot_y = np.divide(100 * difference, self.lockin_off_counts,
                                         out=np.full(difference.shape, np.nan),
                                         where=self.lockin_off_counts != 0)
            self.odmr_raw_data[1:] = self.odmr_raw_data[:-1]
            self.odmr_raw_data[0] = percent
            self.elapsed_sweeps += 1
            self.elapsed_time = time.time() - self._startTime
            self.stopRequested = self.elapsed_time >= self.run_time
            self.sigOdmrElapsedTimeUpdated.emit(self.elapsed_time, self.elapsed_sweeps)
            self.sigOdmrPlotsUpdated.emit(self.odmr_plot_x, self.odmr_plot_y,
                                          self.odmr_raw_data)
            return True
        except Exception:
            self.log.exception('Could not read a complete lock-in sweep.')
            return False
        finally:
            self._stop_odmr_counter()

    def start_odmr_scan(self):
        """ Starting an ODMR scan.

        @return int: error code (0:OK, -1:error)
        """
        with self.threadlock:
            if self.module_state() == 'locked':
                self.log.error('Can not start ODMR scan. Logic is already locked.')
                return -1

            if self.hardware_lockin:
                return self._hardware_scan()
            self.lockin_data_settings = None
            self.lockin_on_counts = self.lockin_off_counts = None
            self.fc.set_units(['Hz', 'c/s'])
            self.set_trigger(self.mw_trigger_pol, self.clock_frequency)

            self.module_state.lock()
            self._clearOdmrData = False
            self.stopRequested = False
            self.fc.clear_result()

            self.elapsed_sweeps = 0
            self.elapsed_time = 0.0
            self._startTime = time.time()
            self.sigOdmrElapsedTimeUpdated.emit(self.elapsed_time, self.elapsed_sweeps)


            mode, is_running = self.mw_sweep_on()
            if not is_running:
                self._stop_odmr_counter()
                self.module_state.unlock()
                return -1

            self._initialize_odmr_plots()
            # initialize raw_data array
            estimated_number_of_lines = self.run_time * self.clock_frequency / self.odmr_plot_x.size
            estimated_number_of_lines = int(1.5 * estimated_number_of_lines)  # Safety
            if estimated_number_of_lines < self.number_of_lines:
                estimated_number_of_lines = self.number_of_lines
            self.log.debug('Estimated number of raw data lines: {0:d}'
                           ''.format(estimated_number_of_lines))
            self.odmr_raw_data = np.zeros(
                [estimated_number_of_lines,
                 len(self._odmr_counter.get_odmr_channels()),
                 self.odmr_plot_x.size]
            )
            self.sigNextLine.emit()
            return 0

    def continue_odmr_scan(self):
        """ Continue ODMR scan.

        @return int: error code (0:OK, -1:error)
        """
        with self.threadlock:
            if self.module_state() == 'locked':
                self.log.error('Can not start ODMR scan. Logic is already locked.')
                return -1

            if self.hardware_lockin:
                return self._hardware_scan(resume=True)
            if self.lockin_data_settings is not None:
                self.log.error('Start a new scan after changing the detection mode.')
                self.sigOutputStateUpdated.emit('list', False)
                return -1
            self.set_trigger(self.mw_trigger_pol, self.clock_frequency)

            self.module_state.lock()
            self.stopRequested = False
            self.fc.clear_result()

            self._startTime = time.time() - self.elapsed_time
            self.sigOdmrElapsedTimeUpdated.emit(self.elapsed_time, self.elapsed_sweeps)


            mode, is_running = self.mw_sweep_on()
            if not is_running:
                self._stop_odmr_counter()
                self.module_state.unlock()
                return -1

            self.sigNextLine.emit()
            return 0

    def stop_odmr_scan(self):
        """ Stop the ODMR scan.

        @return int: error code (0:OK, -1:error)
        """
        with self.threadlock:
            if self.module_state() == 'locked':
                self.stopRequested = True
        return 0

    def clear_odmr_data(self):
        """¨Set the option to clear the curret ODMR data.

        The clear operation has to be performed within the method
        _scan_odmr_line. This method just sets the flag for that. """
        with self.threadlock:
            if self.module_state() == 'locked':
                self._clearOdmrData = True
        return

    def _scan_odmr_line(self):
        """ Scans one line in ODMR

        (from mw_start to mw_stop in steps of mw_step)
        """
        with self.threadlock:
            # If the odmr measurement is not running do nothing
            if self.module_state() != 'locked':
                return

            if self.hardware_lockin:
                if self.stopRequested or not self._hardware_sweep():
                    self._finish_hardware_scan()
                else:
                    self.sigNextLine.emit()
                return

            # Stop measurement if stop has been requested
            print("Проверка self.stopRequested: ", self.stopRequested)
            if self.stopRequested:
                self.stopRequested = False
                self.mw_off()
                self.module_state.unlock()
                return

            # if during the scan a clearing of the ODMR data is needed:
            if self._clearOdmrData:
                self.elapsed_sweeps = 0
                self._startTime = time.time()

            odmr_status = self._start_odmr_counter()
            if odmr_status < 0:
                mode, is_running = self._mw_device.get_status()
                self.sigOutputStateUpdated.emit(mode, is_running)
                self.module_state.unlock()
                return -1

            # reset position so every line starts from the same frequency
            self.reset_sweep()

            # Acquire count data
            error, new_counts = self._odmr_counter.count_odmr(length=self.odmr_plot_x.size)

            self._stop_odmr_counter()

            # Return counts as if the frequency list was ordered
            if self._shuffle_active:
                new_counts = new_counts[:,self.shuffle_order]

            if error:
                self.stopRequested = True
                self.sigNextLine.emit()
                return

            # Add new count data to raw_data array and append if array is too small
            if self._clearOdmrData:
                self.odmr_raw_data[:, :, :] = 0
                self._clearOdmrData = False
            if self.elapsed_sweeps == (self.odmr_raw_data.shape[0] - 1):
                expanded_array = np.zeros(self.odmr_raw_data.shape)
                self.odmr_raw_data = np.concatenate((self.odmr_raw_data, expanded_array), axis=0)
                self.log.warning('raw data array in ODMRLogic was not big enough for the entire '
                                 'measurement. Array will be expanded.\nOld array shape was '
                                 '({0:d}, {1:d}), new shape is ({2:d}, {3:d}).'
                                 ''.format(self.odmr_raw_data.shape[0] - self.number_of_lines,
                                           self.odmr_raw_data.shape[1],
                                           self.odmr_raw_data.shape[0],
                                           self.odmr_raw_data.shape[1]))

            # shift data in the array "up" and add new data at the "bottom"
            self.odmr_raw_data = np.roll(self.odmr_raw_data, 1, axis=0)

            self.odmr_raw_data[0] = new_counts

            # Add new count data to mean signal
            if self._clearOdmrData:
                self.odmr_plot_y[:, :] = 0

            if self.lines_to_average <= 0:
                self.odmr_plot_y = np.mean(
                    self.odmr_raw_data[:max(1, self.elapsed_sweeps), :, :],
                    axis=0,
                    dtype=np.float64
                )
            else:
                self.odmr_plot_y = np.mean(
                    self.odmr_raw_data[:max(1, min(self.lines_to_average, self.elapsed_sweeps)), :, :],
                    axis=0,
                    dtype=np.float64
                )

            # Set plot slice of matrix
            self.odmr_plot_xy = self.odmr_raw_data[:self.number_of_lines, :, :]

            # Update elapsed time/sweeps
            self.elapsed_sweeps += 1
            self.elapsed_time = time.time() - self._startTime
            print("Проверка self.elapsed_time: ", self.elapsed_time)
            print("Проверка self.run_time: ", self.run_time)
            if self.elapsed_time >= self.run_time:
                self.stopRequested = True
            # Fire update signals
            self.sigOdmrElapsedTimeUpdated.emit(self.elapsed_time, self.elapsed_sweeps)
            self.sigOdmrPlotsUpdated.emit(self.odmr_plot_x, self.odmr_plot_y, self.odmr_plot_xy)
            self.sigNextLine.emit()
            return

    def get_odmr_channels(self):
        return self._odmr_counter.get_odmr_channels()

    def get_hw_constraints(self):
        """ Return the names of all ocnfigured fit functions.
        @return object: Hardware constraints object
        """
        constraints = self._mw_device.get_limits()
        return constraints

    def get_fit_functions(self):
        """ Return the hardware constraints/limits
        @return list(str): list of fit function names
        """
        return list(self.fc.fit_list)

    def do_fit(self, fit_function=None, x_data=None, y_data=None, channel_index=0, fit_range=0):
        """
        Execute the currently configured fit on the measurement data. Optionally on passed data
        """
        if (x_data is None) or (y_data is None):
            if self.lockin_data_settings is not None and fit_range >= 0:
                start = sum(map(len, self.frequency_lists[:fit_range]))
                x_data = self.frequency_lists[fit_range]
                y_data = self.odmr_plot_y[channel_index, start:start + len(x_data)]
            elif fit_range >= 0:
                x_data = self.frequency_lists[fit_range]
                x_data_full_length = np.zeros(len(self.final_freq_list))
                # how to insert the data at the right position?
                start_pos = np.where(np.isclose(self.final_freq_list, self.mw_starts[fit_range]))[0][0]
                x_data_full_length[start_pos:(start_pos + len(x_data))] = x_data
                y_args = np.array([ind_list[0] for ind_list in np.argwhere(x_data_full_length)])
                y_data = self.odmr_plot_y[channel_index][y_args]
            else:
                x_data = self.final_freq_list
                y_data = self.odmr_plot_y[channel_index]
        if self.lockin_data_settings is not None:
            finite = np.isfinite(y_data)
            x_data, y_data = np.asarray(x_data)[finite], np.asarray(y_data)[finite]
            if not len(x_data):
                self.log.warning('Fit skipped. No lock-in bin has a valid reference count.')
                return
        if fit_function is not None and isinstance(fit_function, str):
            if fit_function in self.get_fit_functions():
                self.fc.set_current_fit(fit_function)
            else:
                self.fc.set_current_fit('No Fit')
                if fit_function != 'No Fit':
                    self.log.warning('Fit function "{0}" not available in ODMRLogic fit container.'
                                     ''.format(fit_function))

        self.odmr_fit_x, self.odmr_fit_y, result = self.fc.do_fit(x_data, y_data)
        key = 'channel: {0}, range: {1}'.format(channel_index, fit_range)
        if fit_function != 'No Fit':
            self.fits_performed[key] = (self.odmr_fit_x, self.odmr_fit_y, result, self.fc.current_fit)
        else:
            if key in self.fits_performed:
                self.fits_performed.pop(key)

        if result is None:
            result_str_dict = {}
        else:
            result_str_dict = result.result_str_dict
        self.sigOdmrFitUpdated.emit(
            self.odmr_fit_x, self.odmr_fit_y, result_str_dict, self.fc.current_fit)
        return

    def save_odmr_data(self, tag=None, colorscale_range=None, percentile_range=None):
        """ Saves the current ODMR data to a file."""
        timestamp = datetime.datetime.now()
        filepath = self._save_logic.get_path_for_module(module_name='ODMR')

        if tag is None:
            tag = ''

        for nch, channel in enumerate(self.get_odmr_channels()):
            # first save raw data for each channel
            if len(tag) > 0:
                filelabel_raw = '{0}_ODMR_data_ch{1}_raw'.format(tag, nch)
            else:
                filelabel_raw = 'ODMR_data_ch{0}_raw'.format(nch)

            data_raw = OrderedDict()
            hardware = self.lockin_data_settings is not None
            raw_label = 'Recent sweep change (%)' if hardware else 'count data (counts/s)'
            data_raw[raw_label] = self.odmr_raw_data[:self.elapsed_sweeps, nch, :]
            parameters = OrderedDict()
            parameters['Microwave CW Power (dBm)'] = self.cw_mw_power
            parameters['Microwave Sweep Power (dBm)'] = self.sweep_mw_power
            parameters['Run Time (s)'] = self.run_time
            parameters['Number of frequency sweeps (#)'] = self.elapsed_sweeps
            parameters['Start Frequencies (Hz)'] = self.mw_starts
            parameters['Stop Frequencies (Hz)'] = self.mw_stops
            parameters['Step sizes (Hz)'] = self.mw_steps
            parameters['Clock Frequencies (Hz)'] = self.clock_frequency
            parameters['Channel'] = '{0}: {1}'.format(nch, channel)
            if hardware:
                parameters.update(self.lockin_data_settings)
                parameters['Clock Frequencies (Hz)'] = self.lockin_data_settings.get('acquisition_hz', self.clock_frequency)
                parameters['Start Frequencies (Hz)'] = [bins[0] for bins in self.frequency_lists]
                parameters['Stop Frequencies (Hz)'] = [bins[-1] for bins in self.frequency_lists]
                parameters['Step sizes (Hz)'] = [bins[1] - bins[0] if len(bins) > 1 else 0 for bins in self.frequency_lists]
                parameters['Retained sweep rows (newest first)'] = min(self.elapsed_sweeps, len(self.odmr_raw_data))
            self._save_logic.save_data(data_raw,
                                       filepath=filepath,
                                       parameters=parameters,
                                       filelabel=filelabel_raw,
                                       fmt='%.6e',
                                       delimiter='\t',
                                       timestamp=timestamp)

            # now create a plot for each scan range
            data_start_ind = 0
            for ii, frequency_arr in enumerate(self.frequency_lists):
                if len(tag) > 0:
                    filelabel = '{0}_ODMR_data_ch{1}_range{2}'.format(tag, nch, ii)
                else:
                    filelabel = 'ODMR_data_ch{0}_range{1}'.format(nch, ii)

                # prepare the data in a dict or in an OrderedDict:
                data = OrderedDict()
                data['frequency (Hz)'] = frequency_arr

                num_points = len(frequency_arr)
                data_end_ind = data_start_ind + num_points
                span = slice(data_start_ind, data_end_ind)
                if hardware:
                    data['MW on (photons)'] = self.lockin_on_counts[nch, span]
                    data['MW off (photons)'] = self.lockin_off_counts[nch, span]
                    data['Change (%)'] = self.odmr_plot_y[nch, span]
                else:
                    data['count data (counts/s)'] = self.odmr_plot_y[nch, span]
                data_start_ind += num_points

                parameters = OrderedDict()
                parameters['Microwave CW Power (dBm)'] = self.cw_mw_power
                parameters['Microwave Sweep Power (dBm)'] = self.sweep_mw_power
                parameters['Run Time (s)'] = self.run_time
                parameters['Number of frequency sweeps (#)'] = self.elapsed_sweeps
                parameters['Start Frequency (Hz)'] = frequency_arr[0]
                parameters['Stop Frequency (Hz)'] = frequency_arr[-1]
                parameters['Step size (Hz)'] = frequency_arr[1] - frequency_arr[0] if len(frequency_arr) > 1 else 0
                if hardware:
                    parameters.update(self.lockin_data_settings)
                parameters['Clock Frequencies (Hz)'] = (self.lockin_data_settings.get('acquisition_hz', self.clock_frequency)
                                                        if hardware else self.clock_frequency)
                parameters['Channel'] = '{0}: {1}'.format(nch, channel)
                parameters['frequency range'] = str(ii)

                key = 'channel: {0}, range: {1}'.format(nch, ii)
                if key in self.fits_performed.keys():
                    parameters['Fit function'] = self.fits_performed[key][3]
                    for name, param in self.fits_performed[key][2].params.items():
                        parameters[name] = str(param)
                # add all fit parameter to the saved data:

                fig = self.draw_figure(nch, ii,
                                       cbar_range=colorscale_range,
                                       percentile_range=percentile_range)

                self._save_logic.save_data(data,
                                           filepath=filepath,
                                           parameters=parameters,
                                           filelabel=filelabel,
                                           fmt=['%.12g', '%d', '%d', '%.10g'] if hardware else '%.6e',
                                           delimiter='\t',
                                           timestamp=timestamp,
                                           plotfig=fig)

        self.log.info('ODMR data saved to:\n{0}'.format(filepath))
        return

    def draw_figure(self, channel_number, freq_range, cbar_range=None, percentile_range=None):
        """ Draw the summary figure to save with the data.

        @param: list cbar_range: (optional) [color_scale_min, color_scale_max].
                                 If not supplied then a default of data_min to data_max
                                 will be used.

        @param: list percentile_range: (optional) Percentile range of the chosen cbar_range.

        @return: fig fig: a matplotlib figure object to be saved to file.
        """
        key = 'channel: {0}, range: {1}'.format(channel_number, freq_range)
        freq_data = self.frequency_lists[freq_range]
        lengths = [len(freq_range) for freq_range in self.frequency_lists]
        cumulative_sum = list()
        tmp_val = 0
        cumulative_sum.append(tmp_val)
        for length in lengths:
            tmp_val += length
            cumulative_sum.append(tmp_val)

        ind_start = cumulative_sum[freq_range]
        ind_end = cumulative_sum[freq_range + 1]
        count_data = self.odmr_plot_y[channel_number][ind_start:ind_end]
        fit_freq_vals = self.frequency_lists[freq_range]
        if key in self.fits_performed:
            fit_freq_vals, fit_count_vals = self.fits_performed[key][:2]
        else:
            fit_count_vals = 0.0
        matrix_data = self.select_odmr_matrix_data(self.odmr_plot_xy, channel_number, freq_range)

        # If no colorbar range was given, take full range of data
        if cbar_range is None:
            finite = matrix_data[np.isfinite(matrix_data)]
            cbar_range = np.array([np.min(finite), np.max(finite)] if finite.size else [0, 1])
        else:
            cbar_range = np.array(cbar_range)

        prefix = ['', 'k', 'M', 'G', 'T']
        prefix_index = 0

        # Rescale counts data with SI prefix
        while self.lockin_data_settings is None and np.max(count_data) > 1000:
            count_data = count_data / 1000
            fit_count_vals = fit_count_vals / 1000
            prefix_index = prefix_index + 1

        counts_prefix = prefix[prefix_index]

        # Rescale frequency data with SI prefix
        prefix_index = 0

        while np.max(freq_data) > 1000:
            freq_data = freq_data / 1000
            fit_freq_vals = fit_freq_vals / 1000
            prefix_index = prefix_index + 1

        mw_prefix = prefix[prefix_index]

        # Rescale matrix counts data with SI prefix
        prefix_index = 0

        while self.lockin_data_settings is None and np.max(matrix_data) > 1000:
            matrix_data = matrix_data / 1000
            cbar_range = cbar_range / 1000
            prefix_index = prefix_index + 1

        cbar_prefix = prefix[prefix_index]

        # Use qudi style
        plt.style.use(self._save_logic.mpl_qd_style)

        # Create figure
        fig, (ax_mean, ax_matrix) = plt.subplots(nrows=2, ncols=1)

        ax_mean.plot(freq_data, count_data, linestyle=':', linewidth=0.5)

        # Do not include fit curve if there is no fit calculated.
        if hasattr(fit_count_vals, '__len__'):
            ax_mean.plot(fit_freq_vals, fit_count_vals, marker='None')

        ax_mean.set_ylabel('Change (%)' if self.lockin_data_settings is not None
                           else 'Fluorescence (' + counts_prefix + 'c/s)')
        ax_mean.set_xlim(np.min(freq_data), np.max(freq_data))

        matrixplot = ax_matrix.imshow(
            matrix_data,
            cmap=plt.get_cmap('inferno'),  # reference the right place in qd
            origin='lower',
            vmin=cbar_range[0],
            vmax=cbar_range[1],
            extent=[np.min(freq_data),
                    np.max(freq_data),
                    0,
                    matrix_data.shape[0]
                    ],
            aspect='auto',
            interpolation='nearest')

        ax_matrix.set_xlabel('Frequency (' + mw_prefix + 'Hz)')
        ax_matrix.set_ylabel('Scan #')

        # Adjust subplots to make room for colorbar
        fig.subplots_adjust(right=0.8)

        # Add colorbar axis to figure
        cbar_ax = fig.add_axes([0.85, 0.15, 0.02, 0.7])

        # Draw colorbar
        cbar = fig.colorbar(matrixplot, cax=cbar_ax)
        cbar.set_label('Change (%)' if self.lockin_data_settings is not None
                       else 'Fluorescence (' + cbar_prefix + 'c/s)')

        # remove ticks from colorbar for cleaner image
        cbar.ax.tick_params(which=u'both', length=0)

        # If we have percentile information, draw that to the figure
        if percentile_range is not None:
            cbar.ax.annotate(str(percentile_range[0]),
                             xy=(-0.3, 0.0),
                             xycoords='axes fraction',
                             horizontalalignment='right',
                             verticalalignment='center',
                             rotation=90
                             )
            cbar.ax.annotate(str(percentile_range[1]),
                             xy=(-0.3, 1.0),
                             xycoords='axes fraction',
                             horizontalalignment='right',
                             verticalalignment='center',
                             rotation=90
                             )
            cbar.ax.annotate('(percentile)',
                             xy=(-0.3, 0.5),
                             xycoords='axes fraction',
                             horizontalalignment='right',
                             verticalalignment='center',
                             rotation=90
                             )

        return fig

    def select_odmr_matrix_data(self, odmr_matrix, nch, freq_range):
        if self.lockin_data_settings is not None:
            start = sum(map(len, self.frequency_lists[:freq_range]))
            return odmr_matrix[:, nch, start:start + len(self.frequency_lists[freq_range])]
        odmr_matrix_dp = odmr_matrix[:, nch]
        x_data = self.frequency_lists[freq_range]
        x_data_full_length = np.zeros(len(self.final_freq_list))
        mw_starts = [freq_arr[0] for freq_arr in self.frequency_lists]
        start_pos = np.where(np.isclose(self.final_freq_list,
                                        mw_starts[freq_range]))[0][0]
        x_data_full_length[start_pos:(start_pos + len(x_data))] = x_data
        y_args = np.array([ind_list[0] for ind_list in np.argwhere(x_data_full_length)])
        odmr_matrix_range = odmr_matrix_dp[:, y_args]
        return odmr_matrix_range

    def perform_odmr_measurement(self, freq_start, freq_step, freq_stop, power, channel, runtime,
                                 fit_function='No Fit', save_after_meas=True, name_tag=''):
        """ An independant method, which can be called by a task with the proper input values
            to perform an odmr measurement.

        @return
        """
        timeout = 30
        start_time = time.time()
        while self.module_state() != 'idle':
            time.sleep(0.5)
            timeout -= (time.time() - start_time)
            if timeout <= 0:
                self.log.error('perform_odmr_measurement failed. Logic module was still locked '
                               'and 30 sec timeout has been reached.')
                return tuple()

        # set all relevant parameter:
        self.set_sweep_parameters(freq_start, freq_stop, freq_step, power)
        self.set_runtime(runtime)

        # start the scan
        if self.start_odmr_scan() < 0:
            return tuple()
        # wait until the scan has finished
        while self.module_state() == 'locked':
            time.sleep(1)

        # Perform fit if requested
        if fit_function != 'No Fit':
            self.do_fit(fit_function, channel_index=channel)
            fit_params = self.fc.current_fit_param
        else:
            fit_params = None

        # Save data if requested
        if save_after_meas:
            self.save_odmr_data(tag=name_tag)

        return self.odmr_plot_x, self.odmr_plot_y, fit_params

    def scan_single_line_with_wait(self):
        """Start an ODMR scan, wait for it to complete, and return the counts."""
        i = self.start_odmr_scan_for3d()
        print("Проверка start_odmr_scan(): ", i)
        if self.hardware_lockin:
            if i != 0:
                return None
            return self.odmr_plot_y.T.copy()
        self._wait_for_odmr_completion()
        line_counts = self.odmr_raw_data[0, :, :]
        i = self.stop_odmr_scan()
        print("Проверка stop_odmr_scan(): ", i)
        sweep_count = self.odmr_raw_data.shape[0]
        smoothed_spectrum = np.zeros(
            [sweep_count,
             len(self._odmr_counter.get_odmr_channels()),
             self.odmr_plot_x.size])
        for j in range(sweep_count):
            print("Проверка self.odmr_raw_data[j, :, :].shape: ", self.odmr_raw_data[j, :, :].shape)
            smoothed_spectrum[j, 0, :] = savgol_filter(self.odmr_raw_data[j, 0, :], window_length=5, polyorder=2)
            smoothed_spectrum[j, 1, :] = savgol_filter(self.odmr_raw_data[j, 1, :], window_length=5, polyorder=2)
            print("Проверка smoothed_spectrum[j, :, :]: ", smoothed_spectrum[j, :, :])

        line_counts_processed = np.mean(
            smoothed_spectrum[:max(1, min(self.lines_to_average, self.elapsed_sweeps)), :, :],
            axis=0,
            dtype=np.float64
        )
        return line_counts_processed.T

    def _wait_for_odmr_completion(self):
        """Wait until the ODMR scan is complete."""
        while not self.stopRequested:
            time.sleep(0.05)  # Adjust sleep duration as needed
            if self._odmr_scan_completed():
                break

    def _odmr_scan_completed(self):
        """Check if the ODMR scan is completed."""
        # Implement the logic to check if the ODMR scan is completed
        return self.elapsed_time >= self.run_time or self.stopRequested

    def start_odmr_scan_for3d(self):
        """ Starting an ODMR scan for 3D.

        @return int: error code (0:OK, -1:error)
        """
        with self.threadlock:
            if self.module_state() == 'locked':
                self.log.error('Can not start ODMR scan. Logic is already locked.')
                return -1

            if self.hardware_lockin:
                return self._hardware_scan(blocking=True)
            self.lockin_data_settings = None
            self.lockin_on_counts = self.lockin_off_counts = None
            self.fc.set_units(['Hz', 'c/s'])
            self.set_trigger(self.mw_trigger_pol, self.clock_frequency)

            self.module_state.lock()
            self._clearOdmrData = False
            self.stopRequested = False
            self.fc.clear_result()

            self.elapsed_sweeps = 0
            self.elapsed_time = 0.0
            self._startTime = time.time()
            self.sigOdmrElapsedTimeUpdated.emit(self.elapsed_time, self.elapsed_sweeps)



            mode, is_running = self.mw_sweep_on()
            if not is_running:
                self._stop_odmr_counter()
                self.module_state.unlock()
                return -1

            self._initialize_odmr_plots()
            # initialize raw_data array
            estimated_number_of_lines = self.run_time * self.clock_frequency / self.odmr_plot_x.size
            estimated_number_of_lines = int(1.5 * estimated_number_of_lines)  # Safety
            if estimated_number_of_lines < self.number_of_lines:
                estimated_number_of_lines = self.number_of_lines
            self.log.debug('Estimated number of raw data lines: {0:d}'
                           ''.format(estimated_number_of_lines))
            self.odmr_raw_data = np.zeros(
                [estimated_number_of_lines,
                 len(self._odmr_counter.get_odmr_channels()),
                 self.odmr_plot_x.size]
            )

            # if during the scan a clearing of the ODMR data is needed:
            if self._clearOdmrData:
                self.elapsed_sweeps = 0
                self._startTime = time.time()

            while self.elapsed_sweeps < estimated_number_of_lines - 1:

                # reset position so every line starts from the same frequency
                self.reset_sweep()
                odmr_status = self._start_odmr_counter()
                if odmr_status < 0:
                    mode, is_running = self._mw_device.get_status()
                    self.sigOutputStateUpdated.emit(mode, is_running)
                    self.module_state.unlock()
                    return -1
                # Acquire count data
                error, new_counts = self._odmr_counter.count_odmr(length=self.odmr_plot_x.size)
                self._stop_odmr_counter()

                # Return counts as if the frequency list was ordered
                if self._shuffle_active:
                    new_counts = new_counts[:, self.shuffle_order]

                if error:
                    self.stopRequested = True
                    return

                # Add new count data to raw_data array and append if array is too small
                if self._clearOdmrData:
                    self.odmr_raw_data[:, :, :] = 0
                    self._clearOdmrData = False
                if self.elapsed_sweeps == (self.odmr_raw_data.shape[0] - 1):
                    expanded_array = np.zeros(self.odmr_raw_data.shape)
                    self.odmr_raw_data = np.concatenate((self.odmr_raw_data, expanded_array), axis=0)
                    self.log.warning('raw data array in ODMRLogic was not big enough for the entire '
                                        'measurement. Array will be expanded.\nOld array shape was '
                                        '({0:d}, {1:d}), new shape is ({2:d}, {3:d}).'
                                        ''.format(self.odmr_raw_data.shape[0] - self.number_of_lines,
                                                self.odmr_raw_data.shape[1],
                                                self.odmr_raw_data.shape[0],
                                                self.odmr_raw_data.shape[1]))

                # shift data in the array "up" and add new data at the "bottom"
                self.odmr_raw_data = np.roll(self.odmr_raw_data, 1, axis=0)

                self.odmr_raw_data[0] = new_counts

                # Add new count data to mean signal
                if self._clearOdmrData:
                    self.odmr_plot_y[:, :] = 0

                if self.lines_to_average <= 0:
                    self.odmr_plot_y = np.mean(
                        self.odmr_raw_data[:max(1, self.elapsed_sweeps), :, :],
                        axis=0,
                        dtype=np.float64
                        )
                else:
                    self.odmr_plot_y = np.mean(
                        self.odmr_raw_data[:max(1, min(self.lines_to_average, self.elapsed_sweeps)), :, :],
                            axis=0,
                            dtype=np.float64
                        )

                # Set plot slice of matrix
                self.odmr_plot_xy = self.odmr_raw_data[:self.number_of_lines, :, :]

                # Update elapsed time/sweeps
                self.elapsed_sweeps += 1
                self.elapsed_time = time.time() - self._startTime
                print("Проверка self.elapsed_time: ", self.elapsed_time)
                print("Проверка self.run_time: ", self.run_time)

                # Fire update signals
                self.sigOdmrElapsedTimeUpdated.emit(self.elapsed_time, self.elapsed_sweeps)
                self.sigOdmrPlotsUpdated.emit(self.odmr_plot_x, self.odmr_plot_y, self.odmr_plot_xy)

            self.stopRequested = True

            # Stop measurement if stop has been requested
            print("Проверка self.stopRequested: ", self.stopRequested)
            if self.stopRequested:
                self.stopRequested = False
                self.mw_off()

                self.module_state.unlock()
                return

            return 1
