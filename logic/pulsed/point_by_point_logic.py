# -*- coding: utf-8 -*-
"""
Point-by-point pulsed measurement logic.

Instead of playing one long sweep and slicing it (the standard Qudi pulsed
approach, which is capped by the PicoHarp's 33.55 us histogram span), this logic
loops over the controlled variable (tau): for each point it programs the
PulseBlaster with a SINGLE-point sequence, accumulates a PicoHarp histogram of
just that point's readout until a stop condition is met (integration time OR a
maximum counts-per-bin), extracts the signal, and moves on. This is the
LabView-style flow and it removes the sweep-length limit, so it supports both
high-resolution Rabi and long / logarithmically-spaced T1.

Phase 1: Rabi preset, reusing the existing predefined generate methods +
sample/load pipeline.

Qudi is free software: see the GNU GPL, <http://www.gnu.org/licenses/>.
Copyright (c) the Qudi Developers.
"""

import numpy as np
from qtpy import QtCore

from logic.generic_logic import GenericLogic
from core.connector import Connector
from core.statusvariable import StatusVar
from core.util.mutex import Mutex


class PointByPointLogic(GenericLogic):
    """ Point-by-point (per-tau) pulsed measurement using the PicoHarp histogram.

    Example config for copy-paste:

        point_by_point_logic:
            module.Class: 'pulsed.point_by_point_logic.PointByPointLogic'
            connect:
                generatelogic: 'sequencegeneratorlogic'
                pulser: 'pulseblaster'
                fastcounter: 'fastcounter_picoharp300'
                savelogic: 'savelogic'
    """

    generatelogic = Connector(interface='SequenceGeneratorLogic')
    pulser = Connector(interface='PulserInterface')
    fastcounter = Connector(interface='FastCounterInterface')
    savelogic = Connector(interface='SaveLogic')

    # --- measurement settings (persisted) ---
    _measurement_type = StatusVar(default='rabi')
    _tau_start = StatusVar(default=20e-9)
    _tau_stop = StatusVar(default=1.0e-6)
    _num_points = StatusVar(default=30)
    _tau_spacing = StatusVar(default='linear')          # 'linear' or 'log'

    # stop conditions per point (whichever is reached first; 0 disables that one)
    _integration_time = StatusVar(default=2.0)          # seconds per point
    _max_counts_per_bin = StatusVar(default=0)          # counts; 0 = disabled

    # readout analysis (absolute time in the single-point histogram; offset by
    # the ~1 us AOM/readout delay of this setup)
    _signal_start = StatusVar(default=1.0e-6)
    _signal_width = StatusVar(default=0.30e-6)
    _reference_start = StatusVar(default=1.5e-6)
    _reference_width = StatusVar(default=0.30e-6)
    _bin_width = StatusVar(default=512e-12)

    _poll_interval_ms = 200
    _asset_name = 'pbp_point'

    # tau_array, signal_array
    sigDataUpdated = QtCore.Signal(object, object)
    # running (bool)
    sigMeasurementStateChanged = QtCore.Signal(bool)
    # index, tau, signal (per-point completion)
    sigPointCompleted = QtCore.Signal(int, float, float)
    # raw single-point histogram: trace, bin_width, (sig_start, sig_width), (ref_start, ref_width)
    sigRawDataUpdated = QtCore.Signal(object, float, object, object)
    # status: point_index, num_points, tau, elapsed_time, max_counts_per_bin
    sigStatusUpdated = QtCore.Signal(int, int, float, float, int)
    # internal: advance to next point
    _sigNextPoint = QtCore.Signal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = Mutex()
        self._running = False
        self._index = 0
        self._tau_array = np.zeros(0)
        self._signal_array = np.zeros(0)
        self._point_ensemble_length = 0.0
        self._point_t0 = 0.0
        self._poll_timer = None
        self._last_raw_trace = np.zeros(0)

    def on_activate(self):
        self._running = False
        self._poll_timer = QtCore.QTimer()
        self._poll_timer.setInterval(self._poll_interval_ms)
        self._poll_timer.setSingleShot(False)
        self._poll_timer.timeout.connect(self._poll_accumulation, QtCore.Qt.QueuedConnection)
        self._sigNextPoint.connect(self._start_point, QtCore.Qt.QueuedConnection)

    def on_deactivate(self):
        self.stop_measurement()
        if self._poll_timer is not None:
            self._poll_timer.timeout.disconnect()
        self._sigNextPoint.disconnect()

    # =========================================================================
    #  Tau array
    # =========================================================================
    def compute_tau_array(self):
        """ Build the controlled-variable array (linear or logarithmic). """
        n = max(int(self._num_points), 1)
        if self._tau_spacing == 'log':
            start = max(self._tau_start, 1e-12)
            stop = max(self._tau_stop, start * (1 + 1e-9))
            arr = np.logspace(np.log10(start), np.log10(stop), n)
        else:
            arr = np.linspace(self._tau_start, self._tau_stop, n)
        return arr

    # =========================================================================
    #  Measurement control
    # =========================================================================
    def start_measurement(self):
        """ Start a point-by-point measurement over the configured tau array. """
        if self._running:
            self.log.warning('Point-by-point measurement already running.')
            return
        self._tau_array = self.compute_tau_array()
        self._signal_array = np.full(self._tau_array.size, np.nan)
        self._index = 0
        self._running = True
        self.sigMeasurementStateChanged.emit(True)
        self.sigDataUpdated.emit(self._tau_array, self._signal_array)
        self._sigNextPoint.emit()

    def stop_measurement(self):
        """ Stop the measurement after the current point. """
        if not self._running:
            return
        self._running = False
        if self._poll_timer is not None:
            self._poll_timer.stop()
        try:
            self.fastcounter().stop_measure()
            self.pulser().pulser_off()
        except Exception:
            self.log.exception('Error while stopping hardware.')
        self.sigMeasurementStateChanged.emit(False)

    @property
    def is_running(self):
        return self._running

    # =========================================================================
    #  Per-point loop
    # =========================================================================
    def _start_point(self):
        """ Program the pulser for the current tau and begin accumulating. """
        if not self._running:
            return
        if self._index >= self._tau_array.size:
            self._finish()
            return

        tau = float(self._tau_array[self._index])
        try:
            length_s = self._program_point(tau)
        except Exception:
            self.log.exception('Failed to program point {0} (tau={1:.3e}s).'
                               ''.format(self._index, tau))
            self.stop_measurement()
            return

        self._point_ensemble_length = length_s
        # size the histogram to just this single-point block
        self.fastcounter().configure(self._bin_width, length_s, 0)
        self.pulser().pulser_on()
        self.fastcounter().start_measure()
        self._point_t0 = 0.0
        self._poll_timer.start()

    def _program_point(self, tau):
        """ Build, sample and load the single-point sequence for this tau.

        @return float: the length of the single-point block in seconds.
        """
        gen = self.generatelogic()
        # Reuse the predefined generate method with a single point.
        gen.generate_predefined_sequence(
            self._measurement_type,
            {'name': self._asset_name, 'tau_start': tau, 'tau_step': 0.0,
             'num_of_points': 1})
        ensemble = gen.saved_pulse_block_ensembles[self._asset_name]
        gen.sample_pulse_block_ensemble(ensemble)
        gen.load_ensemble(ensemble)
        length_s, _, _ = gen.get_ensemble_info(ensemble)
        return length_s

    def _poll_accumulation(self):
        """ Check whether the current point's stop condition is met. """
        if not self._running:
            self._poll_timer.stop()
            return
        try:
            trace, info = self.fastcounter().get_data_trace()
        except Exception:
            self.log.exception('Error reading fast counter trace.')
            self.stop_measurement()
            return

        elapsed = info.get('elapsed_time') or 0.0
        max_count = int(np.max(trace)) if np.size(trace) else 0

        # live view of what is being accumulated + progress
        self._last_raw_trace = np.asarray(trace)
        self.sigRawDataUpdated.emit(self._last_raw_trace, self._bin_width,
                                    (self._signal_start, self._signal_width),
                                    (self._reference_start, self._reference_width))
        self.sigStatusUpdated.emit(self._index, int(self._tau_array.size),
                                   float(self._tau_array[self._index]), elapsed, max_count)

        time_done = self._integration_time > 0 and elapsed >= self._integration_time
        count_done = self._max_counts_per_bin > 0 and max_count >= self._max_counts_per_bin
        if not (time_done or count_done):
            return

        # point finished
        self._poll_timer.stop()
        self.fastcounter().stop_measure()
        self.pulser().pulser_off()

        signal = self._extract_signal(trace)
        self._signal_array[self._index] = signal
        self.sigPointCompleted.emit(self._index, float(self._tau_array[self._index]), signal)
        self.sigDataUpdated.emit(self._tau_array, self._signal_array)

        self._index += 1
        self._sigNextPoint.emit()

    def _finish(self):
        self._running = False
        self.pulser().pulser_off()
        self.sigMeasurementStateChanged.emit(False)
        self.sigDataUpdated.emit(self._tau_array, self._signal_array)

    def _extract_signal(self, trace):
        """ Integrate the signal window, normalized by the reference window. """
        trace = np.asarray(trace, dtype=float)
        n = trace.size

        def _window_mean(start_s, width_s):
            a = int(round(start_s / self._bin_width))
            b = int(round((start_s + width_s) / self._bin_width))
            a, b = max(0, a), min(n, b)
            if b <= a:
                return 0.0
            return float(trace[a:b].mean())

        sig = _window_mean(self._signal_start, self._signal_width)
        if self._reference_width > 0:
            ref = _window_mean(self._reference_start, self._reference_width)
            return sig / ref if ref > 0 else 0.0
        return sig

    # =========================================================================
    #  Saving
    # =========================================================================
    def save_data(self, tag=None):
        """ Save the current signal-vs-tau curve (and last raw trace) to disk. """
        save = self.savelogic()
        filepath = save.get_path_for_module('PointByPoint')
        label = 'point_by_point_{0}'.format(self._measurement_type)
        if tag:
            label = '{0}_{1}'.format(tag, label)

        parameters = {
            'measurement_type': self._measurement_type,
            'tau_spacing': self._tau_spacing,
            'tau_start (s)': self._tau_start,
            'tau_stop (s)': self._tau_stop,
            'num_points': int(self._num_points),
            'integration_time (s)': self._integration_time,
            'max_counts_per_bin': int(self._max_counts_per_bin),
            'signal_start (s)': self._signal_start,
            'signal_width (s)': self._signal_width,
            'reference_start (s)': self._reference_start,
            'reference_width (s)': self._reference_width,
            'bin_width (s)': self._bin_width}

        data = {'Tau (s)': np.asarray(self._tau_array),
                'Signal': np.asarray(self._signal_array)}
        save.save_data(data, filepath=filepath, parameters=parameters,
                       filelabel=label, fmt='%.15e')

        if self._last_raw_trace.size:
            raw = {'Counts': self._last_raw_trace}
            save.save_data(raw, filepath=filepath, parameters=parameters,
                           filelabel=label + '_last_raw', fmt='%d')
        self.log.info('Point-by-point data saved to {0}'.format(filepath))

    # =========================================================================
    #  Settings setters (used by the GUI)
    # =========================================================================
    def set_measurement_settings(self, **kwargs):
        """ Update any of the measurement settings when idle. """
        if self._running:
            # ignore silently; the GUI disables editing while running
            return
        mapping = {
            'measurement_type': '_measurement_type', 'tau_start': '_tau_start',
            'tau_stop': '_tau_stop', 'num_points': '_num_points',
            'tau_spacing': '_tau_spacing', 'integration_time': '_integration_time',
            'max_counts_per_bin': '_max_counts_per_bin', 'signal_start': '_signal_start',
            'signal_width': '_signal_width', 'reference_start': '_reference_start',
            'reference_width': '_reference_width', 'bin_width': '_bin_width'}
        for key, attr in mapping.items():
            if key in kwargs:
                setattr(self, attr, kwargs[key])
