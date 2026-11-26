"""A frequency field whose arrows step through whole half-cycle divisors."""

from qtpy import QtWidgets

from hardware.spincore.odmr_timing import MAX_SAMPLES_PER_HALF, select_lockin_divisor


class LockinFrequencySpinBox(QtWidgets.QDoubleSpinBox):
    def stepBy(self, steps):
        acquisition = 2 * self.maximum()
        divisor = select_lockin_divisor(acquisition, self.value())
        divisor = max(1, min(MAX_SAMPLES_PER_HALF, divisor - steps))
        self.setValue(acquisition / (2 * divisor))
