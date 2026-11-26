# -*- coding: utf-8 -*-
"""
A small manual control panel: Laser and MW on/off toggles plus a laser-power
voltage box. Talks to LaserMwControlLogic.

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

from qtpy import QtWidgets, QtCore

from core.connector import Connector
from gui.guibase import GUIBase


class LaserMwControlMainWindow(QtWidgets.QMainWindow):
    """ Main window with two toggle buttons and a voltage spin box. """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle('qudi: Laser / MW control')

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QGridLayout(central)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setHorizontalSpacing(16)
        layout.setVerticalSpacing(14)

        # Laser / MW toggle buttons
        self.laser_button = QtWidgets.QPushButton('Laser')
        self.mw_button = QtWidgets.QPushButton('MW')
        for btn in (self.laser_button, self.mw_button):
            btn.setCheckable(True)
            btn.setMinimumSize(110, 56)
            btn.setStyleSheet(
                'QPushButton {font-size: 14pt;}'
                'QPushButton:checked {background-color: #2e7d32; color: white;'
                ' font-weight: bold;}')
        layout.addWidget(self.laser_button, 0, 0)
        layout.addWidget(self.mw_button, 0, 1)

        # Laser power voltage
        layout.addWidget(QtWidgets.QLabel('Laser power:'), 1, 0,
                         QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.voltage_spinbox = QtWidgets.QDoubleSpinBox()
        self.voltage_spinbox.setDecimals(3)
        self.voltage_spinbox.setSingleStep(0.05)
        self.voltage_spinbox.setSuffix(' V')
        self.voltage_spinbox.setMinimumHeight(30)
        layout.addWidget(self.voltage_spinbox, 1, 1)

        # Menu bar with a close action
        menu = self.menuBar().addMenu('Menu')
        self.action_close = QtWidgets.QAction('Close Window', self)
        self.action_close.triggered.connect(self.close)
        menu.addAction(self.action_close)


class LaserMwControlGui(GUIBase):
    """ GUI for manual laser/MW switching and laser power setting.

    Example config for copy-paste:

        laser_mw_control_gui:
            module.Class: 'laser_mw_control.laser_mw_control_gui.LaserMwControlGui'
            connect:
                controllogic: 'laser_mw_control_logic'
    """

    controllogic = Connector(interface='LaserMwControlLogic')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mw = None

    def on_activate(self):
        """ Build the window, initialise it from the logic and show it. """
        self._mw = LaserMwControlMainWindow()
        logic = self.controllogic()

        # configure the voltage spin box from the hardware limits/unit
        v_min, v_max = logic.get_voltage_limits()
        unit = logic.get_voltage_unit()[0]
        self._mw.voltage_spinbox.setRange(float(v_min), float(v_max))
        self._mw.voltage_spinbox.setSuffix(' {0}'.format(unit))

        # initialise widget states from the logic
        self._update_state(logic.laser_on, logic.mw_on)
        self._update_voltage(logic.get_laser_voltage())

        # GUI -> logic
        self._mw.laser_button.clicked.connect(self._laser_clicked)
        self._mw.mw_button.clicked.connect(self._mw_clicked)
        self._mw.voltage_spinbox.editingFinished.connect(self._voltage_edited)

        # logic -> GUI
        logic.sigStateChanged.connect(self._update_state, QtCore.Qt.QueuedConnection)
        logic.sigVoltageChanged.connect(self._update_voltage, QtCore.Qt.QueuedConnection)

        self.restoreWindowPos(self._mw)
        self.show()

    def on_deactivate(self):
        """ Disconnect everything and close the window. """
        logic = self.controllogic()
        logic.sigStateChanged.disconnect(self._update_state)
        logic.sigVoltageChanged.disconnect(self._update_voltage)
        self._mw.laser_button.clicked.disconnect()
        self._mw.mw_button.clicked.disconnect()
        self._mw.voltage_spinbox.editingFinished.disconnect()
        self.saveWindowPos(self._mw)
        self._mw.close()

    def show(self):
        """ Bring the window to the front. """
        self._mw.show()
        self._mw.raise_()

    # ---- GUI -> logic ----
    def _laser_clicked(self, checked):
        self.controllogic().set_laser(checked)

    def _mw_clicked(self, checked):
        self.controllogic().set_mw(checked)

    def _voltage_edited(self):
        self.controllogic().set_laser_voltage(self._mw.voltage_spinbox.value())

    # ---- logic -> GUI ----
    @QtCore.Slot(bool, bool)
    def _update_state(self, laser_on, mw_on):
        self._mw.laser_button.blockSignals(True)
        self._mw.mw_button.blockSignals(True)
        self._mw.laser_button.setChecked(bool(laser_on))
        self._mw.mw_button.setChecked(bool(mw_on))
        self._mw.laser_button.blockSignals(False)
        self._mw.mw_button.blockSignals(False)

    @QtCore.Slot(float)
    def _update_voltage(self, voltage):
        self._mw.voltage_spinbox.blockSignals(True)
        self._mw.voltage_spinbox.setValue(float(voltage))
        self._mw.voltage_spinbox.blockSignals(False)
