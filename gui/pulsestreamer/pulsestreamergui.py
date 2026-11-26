import os

from core.connector import Connector
from gui.guibase import GUIBase
from qtpy import QtWidgets
from qtpy import QtCore
from qtpy import uic


class PulserMainWindow(QtWidgets.QMainWindow):
    """ Helper class for window loaded from UI file.
    """
    def __init__(self):
        """ Create the switch GUI window.
        """
        # Get the path to the *.ui file
        this_dir = os.path.dirname(__file__)
        ui_file = os.path.join(this_dir, 'ui_output.ui')

        # Load it
        super().__init__()
        uic.loadUi(ui_file, self)
        self.show()


class pulsestreamerGui(GUIBase):
    """ A grephical interface to mofe switches by hand and change their calibration.
    """

    # declare connectors
    pulsestreamer = Connector(interface='SequenceLogicForPulser')
    sigOutputChanged = QtCore.Signal()


    def on_activate(self):
        """Create all UI objects and show the window.
        """
        self.pulse_logic = self.pulsestreamer()

        self._mw = PulserMainWindow()

        self._mw.checkBox_1.clicked.connect(self.change_output)
        self._mw.checkBox_2.clicked.connect(self.change_output)
        self._mw.checkBox_3.clicked.connect(self.change_output)
        self._mw.checkBox_4.clicked.connect(self.change_output)
        self._mw.checkBox_5.clicked.connect(self.change_output)
        self._mw.checkBox_6.clicked.connect(self.change_output)
        self._mw.checkBox_7.clicked.connect(self.change_output)
        self._mw.checkBox_8.clicked.connect(self.change_output)


        self.checkBox_list = [self._mw.checkBox_1,
                              self._mw.checkBox_2,
                              self._mw.checkBox_3,
                              self._mw.checkBox_4,
                              self._mw.checkBox_5,
                              self._mw.checkBox_6,
                              self._mw.checkBox_7,
                              self._mw.checkBox_8]


        self.restoreWindowPos(self._mw)
        self.show()

        self.sigOutputChanged.connect(self.change_output)

    def change_output(self):
        """ Invert the state of the switch associated with this widget.
        """
        active_channels = []
        for channel in range(8):
            if self.checkBox_list[channel].isChecked():
                active_channels.append(channel)

        self.pulse_logic.constant_output(active_channels=active_channels)


    def show(self):
        """Make sure that the window is visible and at the top.
        """
        self._mw.show()

    def on_deactivate(self):
        """ Hide window and stop ipython console.
        """
        self.saveWindowPos(self._mw)
        self._mw.close()
