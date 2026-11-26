# -*- coding: utf-8 -*-

"""
This file contains the Qudi interfuse between ODMR Logic and MW/Slow Counter HW.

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

import numpy as np
import time

from core.connector import Connector
from core.configoption import ConfigOption
from logic.generic_logic import GenericLogic
from logic.odmr_delay import estimate_odmr_delay
from interface.odmr_counter_interface import ODMRCounterInterface
from interface.microwave_interface import MicrowaveInterface
from interface.microwave_interface import TriggerEdge

class ODMRCounterMicrowaveInterfuse(GenericLogic, ODMRCounterInterface,
                                    MicrowaveInterface):
    """
    Interfuse to enable a software trigger of the microwave source but still
    having a hardware timed counter.

    This interfuse connects the ODMR logic with a slowcounter and a microwave
    device.
    """

    slowcounter = Connector(interface='SlowCounterInterface')
    microwave = Connector(interface='MicrowaveInterface')
    pulser = Connector(interface='PulserInterface', optional=True)
    _marker_terminal = ConfigOption('lockin_marker_terminal', '/Dev1/PFI9')
    _marker_channel = ConfigOption('lockin_marker_channel', 3)
    _mw_channel = ConfigOption('lockin_mw_channel', 1)
    _laser_channel = ConfigOption('lockin_laser_channel', 0)
    _calibration_live_s = ConfigOption('lockin_calibration_live_s', 8.)

    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        self._pulse_out_channel = 'dummy'
        self._lock_in_active = False
        self._oversampling = 10
        self._odmr_length = 100
        self._clock_frequency = 20
        self._hardware_timing = None
        self._sync_source = 'marker'
        self.hardware_lockin_metadata = None
        self.last_lockin_counts = None


    def on_activate(self):
        """ Initialisation performed during activation of the module."""
        self._mw_device = self.microwave()
        self._sc_device = self.slowcounter()  # slow counter device
        pass

    def on_deactivate(self):
        self._hardware_timing = None

    def configure_hardware_lockin(self, enabled, acquisition_hz, half_window_samples, delay_ns,
                                  sync_source='marker'):
        """Select hardware timing before a scan. Frequency is in Hz and delay in ns."""
        self._hardware_timing = None
        self.hardware_lockin_metadata = None
        self.last_lockin_counts = None
        if not enabled:
            return None
        pb = self.pulser()
        if pb is None or not hasattr(pb, 'lockin_timing'):
            raise RuntimeError('Hardware lock-in needs a PulseBlaster on the pulser connector.')
        if not hasattr(self._sc_device, 'lockin_arm'):
            raise RuntimeError('Hardware lock-in needs an NI buffered photon counter.')
        if (int(half_window_samples) != half_window_samples or
                not 1 <= half_window_samples <= 4096):
            raise ValueError('Choose 1 to 4096 acquisition samples per half-cycle.')
        if self._oversampling < 1:
            raise ValueError('Set at least one on/off pair per microwave frequency.')
        if sync_source not in ('marker', 'mw'):
            raise ValueError('Select the dedicated marker or the split MW control line.')
        if len({self._laser_channel, self._mw_channel, self._marker_channel}) != 3:
            raise ValueError('Use separate PulseBlaster outputs for laser, microwaves and markers.')
        self._sync_source = sync_source
        timing = self._make_lockin_timing(pb, acquisition_hz, half_window_samples, delay_ns,
                                          sync_source)
        self._hardware_timing = timing
        self.hardware_lockin_metadata = dict(acquisition_hz=timing.acquisition_hz,
                                             frequency_hz=timing.frequency_hz,
                                             samples_per_half=timing.samples_per_half,
                                             delay_ns=timing.delay_ns,
                                             pairs_per_bin=self._oversampling,
                                             sync_source=sync_source,
                                             marker_channel=(self._mw_channel if sync_source == 'mw'
                                                             else self._marker_channel),
                                             marker_terminal=self._marker_terminal)
        return self.hardware_lockin_metadata

    @staticmethod
    def _make_lockin_timing(pb, acquisition_hz, half_window_samples, delay_ns, sync_source):
        return pb.lockin_timing(acquisition_hz, acquisition_hz / (2 * half_window_samples),
                                delay_ns, shared_mw=(sync_source == 'mw'))

    def _sample_lockin_block(self, pb, timing, pairs, sync_source):
        """Read cumulative APD counts on marker edges, including the closing edge."""
        markers = 2 * timing.samples_per_half * pairs + 1
        shared = sync_source == 'mw'
        pb.lockin_prepare(timing, pairs, self._laser_channel, self._mw_channel,
                          self._marker_channel, shared_mw=shared)
        try:
            self._sc_device.lockin_arm(markers, timing.acquisition_hz, self._marker_terminal,
                                       shared_timing=timing if shared else None)
            try:
                pb.lockin_start()
                timeout = pairs / timing.frequency_hz + timing.delay_ns * 1e-9 + 1.0
                counts = self._sc_device.lockin_read(markers, timeout)
            finally:
                self._sc_device.lockin_close()
        finally:
            pb.lockin_finish()
        expected = (len(self.get_odmr_channels()), markers)
        if counts.shape != expected or counts.dtype != np.uint32:
            raise RuntimeError('Invalid NI marker block: expected uint32 counts of shape {}.'
                               .format(expected))
        # Subtract before widening: a 32-bit hardware counter may wrap between markers.
        return np.diff(counts, axis=1).reshape(expected[0], pairs, 2 * timing.samples_per_half)

    def _read_lockin_block(self, pb, timing, pairs):
        intervals = self._sample_lockin_block(pb, timing, pairs, self._sync_source)
        intervals = intervals.reshape(intervals.shape[0], pairs, 2, timing.samples_per_half)
        return intervals.sum(axis=(1, 3), dtype=np.uint64)

    def _calibration_timing(self, pb, scan, sync_source):
        """Sample both edges finely while keeping the modulation rate near its scan value."""
        # Aim for 500 ns bins. Use fewer bins if the NI clock needs more rearm time.
        half_bins = min(4096, int(1.e6 / scan.frequency_hz))
        while half_bins >= 4:
            rate = 2 * scan.frequency_hz * half_bins
            try:
                timing = self._make_lockin_timing(pb, rate, half_bins, 0, sync_source)
                if abs(timing.frequency_hz / scan.frequency_hz - 1.) <= 0.005:
                    return timing
            except ValueError:
                pass
            half_bins //= 2
        raise ValueError('No suitable phase clock at this modulation rate. Try another rate.')

    def calibrate_lockin_delay(self, frequency_hz, power_dbm, acquisition_hz, half_window_samples,
                               delay_ns, sync_source='marker', channel_index=0):
        """Measure a folded photon trace at resonance and return a supported readout shift."""
        pb = self.pulser()
        if pb is None or not hasattr(self._sc_device, 'lockin_arm'):
            raise RuntimeError('Delay measurement needs a PulseBlaster and an NI photon counter.')
        if self._hardware_timing is not None or self._mw_device.get_status()[1]:
            raise RuntimeError('Stop the scan and turn off the microwave output before calibration.')
        if sync_source not in ('marker', 'mw') or not 0 <= channel_index < len(self.get_odmr_channels()):
            raise ValueError('Select a valid timing source and APD.')
        live_s = float(self._calibration_live_s)
        if not np.isfinite(live_s) or live_s <= 0:
            raise ValueError('Set a positive lockin_calibration_live_s.')
        # The current delay need not be valid; calibration may be used to repair it.
        scan = self._make_lockin_timing(pb, acquisition_hz, half_window_samples, 0, sync_source)
        timing = self._calibration_timing(pb, scan, sync_source)
        period_bins = 2 * timing.samples_per_half
        histogram = np.zeros(period_bins, dtype=np.uint64)
        target = max(1, int(np.ceil(live_s * timing.frequency_hz)))
        block_size = min(32768 // period_bins, max(2, int(timing.frequency_hz * .25)))
        wall_limit = max(30., live_s * 3.)
        if 2. / timing.frequency_hz > wall_limit:
            raise ValueError('The modulation period is too long for this calibration exposure.')
        done = 0
        mw = self._mw_device
        saved_frequency, saved_power = mw.get_frequency(), mw.get_power()
        try:
            mw.set_cw(frequency=frequency_hz, power=power_dbm)
            if mw.cw_on() != 0:
                raise RuntimeError('Could not enable the microwave source for calibration.')
            deadline = time.monotonic() + wall_limit
            while done < target and time.monotonic() < deadline:
                keep = min(target - done, block_size - 1)
                block = self._sample_lockin_block(pb, timing, keep + 1, sync_source)
                # Allow one complete cycle to settle after each program start.
                histogram += block[channel_index, 1:].sum(axis=0, dtype=np.uint64)
                done += keep
        finally:
            # Never retune the source until its output has been switched off.
            if mw.off() != 0:
                raise RuntimeError('Could not turn off the microwave source after calibration.')
            mw.set_cw(frequency=saved_frequency, power=saved_power)
        bin_ns = 1e9 / timing.acquisition_hz
        estimate = estimate_odmr_delay(histogram, bin_ns, first_bin_offset_ns=timing.delay_ns,
                                       max_delay_ns=1e9 / scan.acquisition_hz)
        if estimate.resolution_ns > max(1000., .25 * estimate.delay_ns):
            raise ValueError('ODMR delay is too uncertain ({} ns). Use a stronger resonance or '
                             'increase lockin_calibration_live_s.'.format(round(estimate.resolution_ns)))
        # Confirm that the estimated delay can be used by this scan and this timing source.
        applied = self._make_lockin_timing(pb, acquisition_hz, half_window_samples,
                                           estimate.delay_ns, sync_source)
        return dict(delay_ns=applied.delay_ns, resolution_ns=estimate.resolution_ns,
                    phase_bin_ns=bin_ns, frequency_hz=timing.frequency_hz,
                    signal_to_noise=estimate.significance, polarity=estimate.polarity,
                    live_s=done / timing.frequency_hz, channel_index=channel_index)

    def _count_hardware_lockin(self, length):
        timing = self._hardware_timing
        pb = self.pulser()
        shape = (len(self.get_odmr_channels()), length)
        on = np.zeros(shape, dtype=np.uint64)
        off = np.zeros_like(on)
        self.last_lockin_counts = None
        # Keep at most 8192 count intervals per APD in RAM per burst.
        block_pairs = 8192 // (2 * timing.samples_per_half)
        try:
            for index in range(length):
                # The SRS list is active. Its driver waits for the new frequency to settle.
                if self.trigger() == -1:
                    raise RuntimeError('The microwave source could not step to the next frequency.')
                remaining = self._oversampling
                while remaining:
                    pairs = min(remaining, block_pairs)
                    sums = self._read_lockin_block(pb, timing, pairs)
                    on[:, index] += sums[:, 0]
                    off[:, index] += sums[:, 1]
                    remaining -= pairs
        except Exception:
            self.log.exception('Hardware lock-in stopped at frequency bin %d of %d. '
                               'Check PulseBlaster flag %s and NI marker input %s.',
                               index + 1, length, self.hardware_lockin_metadata['marker_channel'],
                               self._marker_terminal)
            return True, np.full(shape, np.nan)
        change = np.full(shape, np.nan)
        np.divide(100.0 * (on.astype(np.float64) - off), off, out=change, where=off != 0)
        self.last_lockin_counts = on, off
        return False, change

    ### ODMR counter interface commands

    def set_up_odmr_clock(self, clock_frequency=None, clock_channel=None):
        """ Configures the hardware clock of the NiDAQ card to give the timing.

        @param float clock_frequency: if defined, this sets the frequency of the
                                      clock
        @param str clock_channel: if defined, this is the physical channel of
                                  the clock

        @return int: error code (0:OK, -1:error)
        """
        print("Setting up ODMR clock")
        self._clock_frequency = clock_frequency
        if self._hardware_timing is not None:
            return 0
        return self._sc_device.set_up_clock(clock_frequency=clock_frequency,
                                                   clock_channel=clock_channel)

    def set_up_odmr(self, counter_channel=None, photon_source=None,
                    clock_channel=None, odmr_trigger_channel=None):
        """ Configures the actual counter with a given clock.

        @param str counter_channel: if defined, this is the physical channel of
                                    the counter
        @param str photon_source: if defined, this is the physical channel where
                                  the photons are to count from
        @param str clock_channel: if defined, this specifies the clock for the
                                  counter
        @param str odmr_trigger_channel: if defined, this specifies the trigger
                                         output for the microwave

        @return int: error code (0:OK, -1:error)
        """
        if self._hardware_timing is not None:
            return 0  # Arm the NI counter for each finite PulseBlaster program.
        print("Setting up ODMR counter")
        return self._sc_device.set_up_counter(counter_channels=counter_channel,
                                                sources=photon_source,
                                                clock_channel=clock_channel,
                                                counter_buffer=None)  # For NI X-series
                                                #counter_buffer=None, odmr=True) # For NI M-series

    def set_odmr_length(self, length=100):
        """Set up the trigger sequence for the ODMR and the triggered microwave.

        @param int length: length of microwave sweep in pixel

        @return int: error code (0:OK, -1:error)
        """
        self._odmr_length = length
        return 0

    def start_odmr_line_scan(self):
        """ Starts an ODMR line scan and returns the necessary variables.

        @return tuple: (start_frequency, stop_frequency, num_points, scan_data)
        """
        return 0

    def count_odmr(self, length = 100):
        """ Sweeps the microwave and returns the counts on that sweep.

        @param int length: length of microwave sweep in pixel

        @return float[]: the photon counts per second
        """

        if self._hardware_timing is not None:
            return self._count_hardware_lockin(length)
        signal = np.zeros((len(self.get_odmr_channels()), length))

        if self._lock_in_active:
            for i in range(length):
                self.trigger()
                t1 = time.time()
                print("Проверка i ", i)
                accumulated_lockin_counts = np.zeros(len(self.get_odmr_channels()))
                for _ in range(self._oversampling):


                    self.list_on()

                    # **Modified section: Get 5 samples in one go, use the LAST value**
                    on_counts_array = self._sc_device.get_counter(samples=1)  # Get 5 samples at once
                    on_counts = np.zeros(len(self.get_odmr_channels()))  # Initialize on_counts for assignment
                    for chan_index in range(len(self.get_odmr_channels())):  # Loop through channels
                        on_counts[chan_index] = on_counts_array[chan_index, -1]  # Take last sample for each channel
                    print("Проверка on_counts[0] ", on_counts[0])

                    self.off()

                    # **Modified section: Get 5 samples in one go, use the LAST value**
                    off_counts_array = self._sc_device.get_counter(samples=1)  # Get 5 samples at once
                    off_counts = np.zeros(len(self.get_odmr_channels()))  # Initialize off_counts for assignment
                    for chan_index in range(len(self.get_odmr_channels())):  # Loop through channels
                        off_counts[chan_index] = off_counts_array[chan_index, -1]  # Take last sample for each channel
                    print("Проверка off_counts[0] ", off_counts[0])


                    accumulated_lockin_counts += on_counts - off_counts


                signal[:, i] = accumulated_lockin_counts / self._oversampling
                print("Проверка step time: ", time.time() - t1)
            self.trigger()
        else:
            for i in range(length):
                t1 = time.time()
                self.trigger()
                t2 = time.time()
                print("Проверка trigger time: ", time.time() - t2)
                print("Проверка self._clock_frequency: ", self._clock_frequency)
                #time.sleep(1.0 / self._clock_frequency)
                print("Проверка sleep time: ", 1.0 / self._clock_frequency)
                signal[:, i] = np.zeros(len(self.get_odmr_channels()))  # Initialize signal
                # **Modified section: Get 5 samples in one go, use the LAST value**
                counts_array = self._sc_device.get_counter(samples=1)  # Get 5 samples at once
                print("Проверка step time: ", time.time() - t1)
                # **Corrected loop for non-lock-in case:**
                for chan_index in range(len(self.get_odmr_channels())):
                    signal[chan_index, i] = counts_array[chan_index, -1]  # Take last sample for each channel
#            for i in range(length):
#                self.trigger()
#                signal[:, i] = self._sc_device.get_counter(samples=1)[:, 0]
            self.trigger()
        return False, signal

    def close_odmr(self):
        """ Close the odmr and clean up afterwards.

        @return int: error code (0:OK, -1:error)
        """
        if self._hardware_timing is not None:
            return 0
        return self._sc_device.close_counter()

    def close_odmr_clock(self):
        """ Close the odmr and clean up afterwards.

        @return int: error code (0:OK, -1:error)
        """
        if self._hardware_timing is not None:
            return 0
        return self._sc_device.close_clock()

    def get_odmr_channels(self):
        """ Return a list of channel names.

        @return list(str): channels recorded during ODMR measurement
        """
        return self._sc_device.get_counter_channels()

    ### ----------- Microwave interface commands -----------

    def trigger(self):

        return self._mw_device.trigger()

    def off(self):
        """
        Switches off any microwave output.
        Must return AFTER the device is actually stopped.

        @return int: error code (0:OK, -1:error)
        """
        return self._mw_device.off()

    def get_status(self):
        """
        Gets the current status of the MW source, i.e. the mode (cw, list or sweep) and
        the output state (stopped, running)

        @return str, bool: mode ['cw', 'list', 'sweep'], is_running [True, False]
        """
        return self._mw_device.get_status()

    def get_power(self):
        """
        Gets the microwave output power for the currently active mode.

        @return float: the output power in dBm
        """
        return self._mw_device.get_power()

    def get_frequency(self):
        """
        Gets the frequency of the microwave output.
        Returns single float value if the device is in cw mode.
        Returns list like [start, stop, step] if the device is in sweep mode.
        Returns list of frequencies if the device is in list mode.

        @return [float, list]: frequency(s) currently set for this device in Hz
        """
        return self._mw_device.get_frequency()

    def cw_on(self):
        """
        Switches on cw microwave output.
        Must return AFTER the device is actually running.

        @return int: error code (0:OK, -1:error)
        """
        return self._mw_device.cw_on()

    def set_cw(self, frequency=None, power=None):
        """
        Configures the device for cw-mode and optionally sets frequency and/or power

        @param float frequency: frequency to set in Hz
        @param float power: power to set in dBm

        @return tuple(float, float, str): with the relation
            current frequency in Hz,
            current power in dBm,
            current mode
        """
        return self._mw_device.set_cw(frequency=frequency, power=power)

    def list_on(self):
        """
        Switches on the list mode microwave output.
        Must return AFTER the device is actually running.

        @return int: error code (0:OK, -1:error)
        """
        return self._mw_device.list_on()

    def set_list(self, frequency=None, power=None):
        """
        Configures the device for list-mode and optionally sets frequencies and/or power

        @param list frequency: list of frequencies in Hz
        @param float power: MW power of the frequency list in dBm

        @return list, float, str: current frequencies in Hz, current power in dBm, current mode
        """
        return self._mw_device.set_list(frequency=frequency, power=power)

    def reset_listpos(self):
        """
        Reset of MW list mode position to start (first frequency step)

        @return int: error code (0:OK, -1:error)
        """
        return self._mw_device.reset_listpos()

    def sweep_on(self):
        """ Switches on the sweep mode.

        @return int: error code (0:OK, -1:error)
        """
        return self._mw_device.sweep_on()

    def set_sweep(self, start=None, stop=None, step=None, power=None):
        """
        Configures the device for sweep-mode and optionally sets frequency start/stop/step
        and/or power

        @return float, float, float, float, str: current start frequency in Hz,
                                                 current stop frequency in Hz,
                                                 current frequency step in Hz,
                                                 current power in dBm,
                                                 current mode
        """
        return self._mw_device.set_sweep(start=start, stop=stop, step=step,
                                         power=power)

    def reset_sweeppos(self):
        """
        Reset of MW sweep mode position to start (start frequency)

        @return int: error code (0:OK, -1:error)
        """
        return self._mw_device.reset_sweeppos()

    def set_ext_trigger(self, pol, timing):
        """ Set the external trigger for this device with proper polarization.

        @param TriggerEdge pol: polarisation of the trigger (basically rising edge or falling edge)
        @param timing: estimated time between triggers

        @return object: current trigger polarity [TriggerEdge.RISING, TriggerEdge.FALLING]
        """
        return self._mw_device.set_ext_trigger(pol=pol, timing=timing)

    def get_limits(self):
        """ Return the device-specific limits in a nested dictionary.

          @return MicrowaveLimits: Microwave limits object
        """
        return self._mw_device.get_limits()

    @property
    def oversampling(self):
        return self._oversampling

    @oversampling.setter
    def oversampling(self, val):
        if not isinstance(val, (int, float)):
            self.log.error('oversampling has to be int of float.')
        else:
            self._oversampling = int(val)

    @property
    def lock_in_active(self):
        return self._lock_in_active

    @lock_in_active.setter
    def lock_in_active(self, val):
        if not isinstance(val, bool):
            self.log.error('lock_in_active has to be boolean.')
        else:
            self._lock_in_active = val
