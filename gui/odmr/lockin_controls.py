"""Hardware lock-in settings in the main ODMR window."""
from qtpy import QtCore, QtWidgets

from gui.odmr.lockin_frequency import LockinFrequencySpinBox
from hardware.spincore.odmr_timing import MAX_SAMPLES_PER_HALF, select_lockin_divisor


class LockinControls(QtWidgets.QGroupBox):
    settingsChanged = QtCore.Signal(bool, int, int, str)
    calibrate = QtCore.Signal(float)

    def __init__(self, parent=None):
        super().__init__('Hardware lock-in', parent)
        layout = QtWidgets.QGridLayout(self)
        self.enable = QtWidgets.QCheckBox('Enable')
        self.frequency = LockinFrequencySpinBox()
        self.frequency.setDecimals(8)
        self.frequency.setKeyboardTracking(False)
        self.frequency.setToolTip('Steps through the acquisition rate divided by an even integer.')
        self.delay = QtWidgets.QSpinBox()
        self.delay.setRange(0, 1000000000)
        self.delay.setKeyboardTracking(False)
        self.source = QtWidgets.QComboBox()
        self.source.addItem('Separate marker (BNC3)', 'marker')
        self.source.addItem('Split MW switch TTL', 'mw')
        self.resonance = QtWidgets.QDoubleSpinBox()
        self.resonance.setDecimals(6)
        self.resonance.setKeyboardTracking(False)
        self.measure = QtWidgets.QPushButton('Measure delay')
        self.measure.setToolTip('Measure at a known ODMR dip using the scan microwave power.')
        self.result = QtWidgets.QLabel()
        self.result.setWordWrap(True)
        layout.addWidget(self.enable, 0, 0)
        layout.addWidget(self.source, 0, 1, 1, 3)
        self.source.setToolTip('Select the pulse wired to the NI timing input.')
        layout.addWidget(QtWidgets.QLabel('Rate (Hz)'), 1, 0)
        layout.addWidget(self.frequency, 1, 1)
        layout.addWidget(QtWidgets.QLabel('Delay (ns)'), 1, 2)
        layout.addWidget(self.delay, 1, 3)
        layout.addWidget(QtWidgets.QLabel('Dip (MHz)'), 2, 0)
        layout.addWidget(self.resonance, 2, 1)
        layout.addWidget(self.measure, 2, 2, 1, 2)
        layout.addWidget(self.result, 3, 0, 1, 4)
        self.result.hide()
        self._updating = False
        self.enable.toggled.connect(self._edit)
        self.frequency.valueChanged.connect(self._edit)
        self.delay.valueChanged.connect(self._edit)
        self.source.currentIndexChanged.connect(self._edit)
        self.measure.clicked.connect(lambda: self.calibrate.emit(self.resonance.value() * 1e6))

    def restore(self, active, acquisition_hz, divisor, delay_ns, source):
        self._updating = True
        try:
            self.frequency.setRange(acquisition_hz / (2 * MAX_SAMPLES_PER_HALF), acquisition_hz / 2)
            self.frequency.setValue(acquisition_hz / (2 * divisor))
            self.enable.setChecked(active)
            self.delay.setValue(delay_ns)
            self.source.setCurrentIndex(self.source.findData(source))
            self._enable_fields(active)
        finally:
            self._updating = False

    def _enable_fields(self, active):
        for widget in (self.frequency, self.delay, self.source, self.resonance, self.measure):
            widget.setEnabled(active)

    def _edit(self):
        if self._updating:
            return
        acquisition = self.frequency.maximum() * 2
        divisor = select_lockin_divisor(acquisition, self.frequency.value())
        active, delay, source = self.enable.isChecked(), self.delay.value(), self.source.currentData()
        self.restore(active, acquisition, divisor, delay, source)
        self.result.hide()
        self.settingsChanged.emit(active, divisor, delay, source)

    def show_result(self, text):
        self.result.setText(text)
        self.result.setVisible(bool(text))
