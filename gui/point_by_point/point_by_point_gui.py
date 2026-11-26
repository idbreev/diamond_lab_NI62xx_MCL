# -*- coding: utf-8 -*-
"""
GUI for the point-by-point pulsed measurement logic.

Reuses Qudi's shared widget toolkit (unit-aware ScienDSpinBox / ScienSpinBox,
pyqtgraph plotting, palette) rather than duplicating the full pulsed GUI. It
exposes the engine settings (measurement type, tau range + lin/log, the two
per-point stop conditions, signal/reference windows) and shows a live
signal-vs-tau plot with Start/Stop.

Qudi is free software: see the GNU GPL, <http://www.gnu.org/licenses/>.
Copyright (c) the Qudi Developers.
"""

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from core.connector import Connector
from gui.guibase import GUIBase
from gui.colordefs import QudiPalettePale as palette
from qtwidgets.scientific_spinbox import ScienDSpinBox, ScienSpinBox


class PointByPointMainWindow(QtWidgets.QMainWindow):
    """ Window: settings panel on the left, live plot on the right. """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle('qudi: Point-by-Point Measurement')

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        hbox = QtWidgets.QHBoxLayout(central)

        # --- toolbar: run/stop + save ---
        toolbar = self.addToolBar('control')
        self.action_run_stop = QtWidgets.QAction('Start', self)
        self.action_run_stop.setCheckable(True)
        toolbar.addAction(self.action_run_stop)
        self.action_save = QtWidgets.QAction('Save', self)
        toolbar.addAction(self.action_save)

        # --- settings form ---
        form_box = QtWidgets.QGroupBox('Settings')
        form = QtWidgets.QFormLayout(form_box)

        self.type_ComboBox = QtWidgets.QComboBox()
        self.type_ComboBox.addItems(['rabi'])
        self.spacing_ComboBox = QtWidgets.QComboBox()
        self.spacing_ComboBox.addItems(['linear', 'log'])

        self.tau_start_SpinBox = ScienDSpinBox()
        self.tau_stop_SpinBox = ScienDSpinBox()
        self.num_points_SpinBox = ScienSpinBox()
        self.integration_time_SpinBox = ScienDSpinBox()
        self.max_counts_SpinBox = ScienSpinBox()
        self.signal_start_SpinBox = ScienDSpinBox()
        self.signal_width_SpinBox = ScienDSpinBox()
        self.ref_start_SpinBox = ScienDSpinBox()
        self.ref_width_SpinBox = ScienDSpinBox()

        for sb in (self.tau_start_SpinBox, self.tau_stop_SpinBox,
                   self.integration_time_SpinBox, self.signal_start_SpinBox,
                   self.signal_width_SpinBox, self.ref_start_SpinBox,
                   self.ref_width_SpinBox):
            sb.setSuffix('s')
            sb.setRange(0.0, 1e3)
        self.num_points_SpinBox.setRange(1, 100000)
        self.max_counts_SpinBox.setRange(0, 2**31 - 1)

        form.addRow('Measurement:', self.type_ComboBox)
        form.addRow('Tau spacing:', self.spacing_ComboBox)
        form.addRow('Tau start:', self.tau_start_SpinBox)
        form.addRow('Tau stop:', self.tau_stop_SpinBox)
        form.addRow('Num points:', self.num_points_SpinBox)
        form.addRow('Integration time:', self.integration_time_SpinBox)
        form.addRow('Max counts/bin (0=off):', self.max_counts_SpinBox)
        form.addRow('Signal start:', self.signal_start_SpinBox)
        form.addRow('Signal width:', self.signal_width_SpinBox)
        form.addRow('Reference start:', self.ref_start_SpinBox)
        form.addRow('Reference width:', self.ref_width_SpinBox)
        form_box.setMaximumWidth(340)

        # --- sequence description + live status (left column, under settings) ---
        self.sequence_Label = QtWidgets.QLabel()
        self.sequence_Label.setWordWrap(True)
        self.sequence_Label.setStyleSheet('color: #8ab4f8;')
        self.status_Label = QtWidgets.QLabel('idle')
        self.status_Label.setWordWrap(True)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(form_box)
        left.addWidget(QtWidgets.QLabel('<b>Sequence per point:</b>'))
        left.addWidget(self.sequence_Label)
        left.addWidget(QtWidgets.QLabel('<b>Status:</b>'))
        left.addWidget(self.status_Label)
        left.addStretch(1)

        # --- signal vs tau plot ---
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel('bottom', 'Tau', units='s')
        self.plot_widget.setLabel('left', 'Signal')
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.data_item = pg.PlotDataItem(pen=palette.c1, symbol='o', symbolSize=7,
                                         symbolBrush=palette.c1, symbolPen=palette.c1)
        self.plot_widget.addItem(self.data_item)

        # --- raw single-point histogram plot (what is being measured now) ---
        self.raw_widget = pg.PlotWidget()
        self.raw_widget.setLabel('bottom', 'Time in readout', units='s')
        self.raw_widget.setLabel('left', 'Counts')
        self.raw_widget.showGrid(x=True, y=True, alpha=0.3)
        self.raw_item = pg.PlotDataItem(pen=palette.c2)
        self.raw_widget.addItem(self.raw_item)
        # signal (green) and reference (blue) analysis windows
        self.signal_region = pg.LinearRegionItem(brush=pg.mkBrush(46, 125, 50, 60),
                                                 movable=False)
        self.reference_region = pg.LinearRegionItem(brush=pg.mkBrush(30, 90, 200, 60),
                                                    movable=False)
        self.raw_widget.addItem(self.signal_region)
        self.raw_widget.addItem(self.reference_region)

        right = QtWidgets.QVBoxLayout()
        right.addWidget(self.plot_widget, 1)
        right.addWidget(self.raw_widget, 1)

        hbox.addLayout(left)
        hbox.addLayout(right, 1)

        # collect the setting widgets for enable/disable
        self.setting_widgets = [
            self.type_ComboBox, self.spacing_ComboBox, self.tau_start_SpinBox,
            self.tau_stop_SpinBox, self.num_points_SpinBox,
            self.integration_time_SpinBox, self.max_counts_SpinBox,
            self.signal_start_SpinBox, self.signal_width_SpinBox,
            self.ref_start_SpinBox, self.ref_width_SpinBox]


class PointByPointGui(GUIBase):
    """ GUI front-end for PointByPointLogic.

    Example config for copy-paste:

        point_by_point_gui:
            module.Class: 'point_by_point.point_by_point_gui.PointByPointGui'
            connect:
                pbplogic: 'point_by_point_logic'
    """

    pbplogic = Connector(interface='PointByPointLogic')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mw = None

    def on_activate(self):
        self._mw = PointByPointMainWindow()
        logic = self.pbplogic()

        self._pull_settings_from_logic(logic)

        self._update_sequence_text()

        # GUI -> logic
        self._mw.action_run_stop.triggered.connect(self._run_stop_clicked)
        self._mw.action_save.triggered.connect(self._save_clicked)
        for w in self._mw.setting_widgets:
            if isinstance(w, QtWidgets.QComboBox):
                w.currentIndexChanged.connect(self._settings_changed)
            else:
                w.editingFinished.connect(self._settings_changed)

        # logic -> GUI
        logic.sigDataUpdated.connect(self._update_plot, QtCore.Qt.QueuedConnection)
        logic.sigMeasurementStateChanged.connect(self._state_changed, QtCore.Qt.QueuedConnection)
        logic.sigRawDataUpdated.connect(self._update_raw, QtCore.Qt.QueuedConnection)
        logic.sigStatusUpdated.connect(self._update_status, QtCore.Qt.QueuedConnection)

        self.restoreWindowPos(self._mw)
        self.show()

    def on_deactivate(self):
        logic = self.pbplogic()
        logic.sigDataUpdated.disconnect(self._update_plot)
        logic.sigMeasurementStateChanged.disconnect(self._state_changed)
        logic.sigRawDataUpdated.disconnect(self._update_raw)
        logic.sigStatusUpdated.disconnect(self._update_status)
        self._mw.action_run_stop.triggered.disconnect()
        self._mw.action_save.triggered.disconnect()
        for w in self._mw.setting_widgets:
            try:
                if isinstance(w, QtWidgets.QComboBox):
                    w.currentIndexChanged.disconnect()
                else:
                    w.editingFinished.disconnect()
            except Exception:
                pass
        self.saveWindowPos(self._mw)
        self._mw.close()

    def show(self):
        self._mw.show()
        self._mw.raise_()

    # ---- settings sync ----
    def _pull_settings_from_logic(self, logic):
        m = self._mw
        idx = m.type_ComboBox.findText(logic._measurement_type)
        m.type_ComboBox.setCurrentIndex(idx if idx >= 0 else 0)
        idx = m.spacing_ComboBox.findText(logic._tau_spacing)
        m.spacing_ComboBox.setCurrentIndex(idx if idx >= 0 else 0)
        m.tau_start_SpinBox.setValue(logic._tau_start)
        m.tau_stop_SpinBox.setValue(logic._tau_stop)
        m.num_points_SpinBox.setValue(int(logic._num_points))
        m.integration_time_SpinBox.setValue(logic._integration_time)
        m.max_counts_SpinBox.setValue(int(logic._max_counts_per_bin))
        m.signal_start_SpinBox.setValue(logic._signal_start)
        m.signal_width_SpinBox.setValue(logic._signal_width)
        m.ref_start_SpinBox.setValue(logic._reference_start)
        m.ref_width_SpinBox.setValue(logic._reference_width)

    SEQUENCES = {
        'rabi': 'Rabi:  MW(tau)  ->  readout laser  ->  wait.\n'
                'Signal window integrates the bright transient; reference the '
                'repolarised plateau. Windows are offset by the ~1 us readout delay.'}

    def _update_sequence_text(self):
        mtype = self._mw.type_ComboBox.currentText()
        self._mw.sequence_Label.setText(self.SEQUENCES.get(mtype, mtype))

    def _settings_changed(self):
        if self.pbplogic().is_running:
            return
        self._update_sequence_text()
        m = self._mw
        self.pbplogic().set_measurement_settings(
            measurement_type=m.type_ComboBox.currentText(),
            tau_spacing=m.spacing_ComboBox.currentText(),
            tau_start=m.tau_start_SpinBox.value(),
            tau_stop=m.tau_stop_SpinBox.value(),
            num_points=int(m.num_points_SpinBox.value()),
            integration_time=m.integration_time_SpinBox.value(),
            max_counts_per_bin=int(m.max_counts_SpinBox.value()),
            signal_start=m.signal_start_SpinBox.value(),
            signal_width=m.signal_width_SpinBox.value(),
            reference_start=m.ref_start_SpinBox.value(),
            reference_width=m.ref_width_SpinBox.value())

    # ---- run control ----
    def _run_stop_clicked(self, checked):
        if checked:
            self.pbplogic().start_measurement()
        else:
            self.pbplogic().stop_measurement()

    def _save_clicked(self):
        self.pbplogic().save_data()

    @QtCore.Slot(object, float, object, object)
    def _update_raw(self, trace, bin_width, sig_window, ref_window):
        trace = np.asarray(trace, dtype=float)
        t = np.arange(trace.size) * bin_width
        self._mw.raw_item.setData(t, trace)
        self._mw.signal_region.setRegion((sig_window[0], sig_window[0] + sig_window[1]))
        self._mw.reference_region.setRegion((ref_window[0], ref_window[0] + ref_window[1]))

    @QtCore.Slot(int, int, float, float, int)
    def _update_status(self, index, total, tau, elapsed, max_counts):
        self._mw.status_Label.setText(
            'point {0}/{1}   tau = {2:.3g} s\nelapsed {3:.1f} s   max counts/bin {4}'
            ''.format(index + 1, total, tau, elapsed, max_counts))

    # ---- logic -> GUI slots ----
    @QtCore.Slot(object, object)
    def _update_plot(self, tau_array, signal_array):
        tau = np.asarray(tau_array, dtype=float)
        sig = np.asarray(signal_array, dtype=float)
        mask = ~np.isnan(sig)
        self._mw.plot_widget.setLogMode(x=(self.pbplogic()._tau_spacing == 'log'), y=False)
        if np.any(mask):
            self._mw.data_item.setData(tau[mask], sig[mask])

    @QtCore.Slot(bool)
    def _state_changed(self, running):
        self._mw.action_run_stop.blockSignals(True)
        self._mw.action_run_stop.setChecked(running)
        self._mw.action_run_stop.setText('Stop' if running else 'Start')
        self._mw.action_run_stop.blockSignals(False)
        for w in self._mw.setting_widgets:
            w.setEnabled(not running)
