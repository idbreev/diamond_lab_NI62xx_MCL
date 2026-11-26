# -*- coding: utf-8 -*-
"""
Master logic to combine sequence_generator_logic and pulsed_measurement_logic to be
used with a single GUI.

QuDi is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

QuDi is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with QuDi. If not, see <http://www.gnu.org/licenses/>.

Copyright (c) the Qudi Developers. See the COPYRIGHT.txt file at the
top-level directory of this distribution and at <https://github.com/Ulm-IQO/qudi/>
"""

import copy
import re
import time
from core.connector import Connector
from core.configoption import ConfigOption
from core.statusvariable import StatusVar
from logic.generic_logic import GenericLogic
from logic.pulsed.pulse_objects import PulseBlock, PulseBlockElement, PulseBlockEnsemble
from logic.pulsed.sampling_functions import SamplingFunctions
from qtpy import QtCore
import numpy as np


class PulsedMasterLogic(GenericLogic):
    """
    This logic module combines the functionality of two modules.

    It can be used to generate pulse sequences/waveforms and to control the settings for the pulse
    generator via SequenceGeneratorLogic. Essentially this part controls what is played on the
    pulse generator.
    Furthermore it can be used to set up a pulsed measurement with an already set-up pulse generator
    together with a fast counting device via PulsedMeasurementLogic.

    The main purpose for this module is to provide a single interface while maintaining a modular
    structure for complex pulsed measurements. Each of the sub-modules can be used without this
    module but more care has to be taken in that case.
    Automatic transfer of information from one sub-module to the other for convenience is also
    handled here.
    Another important aspect is the use of this module in scripts (e.g. jupyter notebooks).
    All calls to sub-module setter functions (PulsedMeasurementLogic and SequenceGeneratorLogic)
    are decoupled from the calling thread via Qt queued connections.
    This ensures a more intuitive and less error prone use of scripting.
    """

    # declare connectors
    pulsedmeasurementlogic = Connector(interface='PulsedMeasurementLogic')
    sequencegeneratorlogic = Connector(interface='SequenceGeneratorLogic')
    optimizerlogic = Connector(interface='OptimizerLogic')
    lasermwcontrollogic = Connector(interface='LaserMwControlLogic', optional=True)

    # AO3 voltage used only while a point-by-point confocal optimization runs.
    _refocus_laser_voltage = ConfigOption('refocus_laser_voltage', default=2.0)

    # point-by-point acquisition mode settings
    _measurement_mode = StatusVar(default='sweep')          # 'sweep' or 'point_by_point'
    _pbp_integration_time = StatusVar(default=2.0)          # s per point
    _pbp_max_counts_per_bin = StatusVar(default=0)          # counts; 0 = disabled
    _pbp_spacing = StatusVar(default='as_loaded')           # 'as_loaded' or 'log'
    _pbp_record_length = StatusVar(default=3.0e-6)          # PicoHarp histogram span
    _pbp_photon_delay = StatusVar(default=1.0e-6)           # measured PicoHarp path delay
    _pbp_histogram_margin = StatusVar(default=1.0e-6)       # margin after readout
    _pbp_auto_refocus = StatusVar(default=False)
    _pbp_refocus_interval_min = StatusVar(default=10.0)

    # PulsedMeasurementLogic control signals
    sigDoFit = QtCore.Signal(str, bool)
    sigPointByPointProgress = QtCore.Signal(int, int, float)
    sigPointByPointRefocus = QtCore.Signal(bool, object)
    sigToggleMeasurement = QtCore.Signal(bool, str)
    sigToggleMeasurementPause = QtCore.Signal(bool)
    sigTogglePulser = QtCore.Signal(bool)
    sigToggleExtMicrowave = QtCore.Signal(bool)
    sigFastCounterSettingsChanged = QtCore.Signal(dict)
    sigMeasurementSettingsChanged = QtCore.Signal(dict)
    sigExtMicrowaveSettingsChanged = QtCore.Signal(dict)
    sigAnalysisSettingsChanged = QtCore.Signal(dict)
    sigExtractionSettingsChanged = QtCore.Signal(dict)
    sigTimerIntervalChanged = QtCore.Signal(float)
    sigAlternativeDataTypeChanged = QtCore.Signal(str)
    sigManuallyPullData = QtCore.Signal()
    sigAcquireSinglePoint = QtCore.Signal(float, float, int)
    sigAbortSinglePoint = QtCore.Signal()
    sigRequestPointByPoint = QtCore.Signal(bool)
    sigStartPointOptimizer = QtCore.Signal(object, str)
    sigStopPointOptimizer = QtCore.Signal()

    # signals for master module (i.e. GUI) coming from PulsedMeasurementLogic
    sigMeasurementDataUpdated = QtCore.Signal()
    sigTimerUpdated = QtCore.Signal(float, int, float)
    sigFitUpdated = QtCore.Signal(str, np.ndarray, object, bool)
    sigMeasurementStatusUpdated = QtCore.Signal(bool, bool)
    sigPulserRunningUpdated = QtCore.Signal(bool)
    sigExtMicrowaveRunningUpdated = QtCore.Signal(bool)
    sigExtMicrowaveSettingsUpdated = QtCore.Signal(dict)
    sigFastCounterSettingsUpdated = QtCore.Signal(dict)
    sigMeasurementSettingsUpdated = QtCore.Signal(dict)
    sigAnalysisSettingsUpdated = QtCore.Signal(dict)
    sigExtractionSettingsUpdated = QtCore.Signal(dict)

    # SequenceGeneratorLogic control signals
    sigSavePulseBlock = QtCore.Signal(object)
    sigSaveBlockEnsemble = QtCore.Signal(object)
    sigSaveSequence = QtCore.Signal(object)
    sigDeletePulseBlock = QtCore.Signal(str)
    sigDeleteBlockEnsemble = QtCore.Signal(str)
    sigDeleteSequence = QtCore.Signal(str)
    sigLoadBlockEnsemble = QtCore.Signal(str)
    sigLoadSequence = QtCore.Signal(str)
    sigSampleBlockEnsemble = QtCore.Signal(str)
    sigSampleSequence = QtCore.Signal(str)
    sigClearPulseGenerator = QtCore.Signal()
    sigGeneratorSettingsChanged = QtCore.Signal(dict)
    sigSamplingSettingsChanged = QtCore.Signal(dict)
    sigGeneratePredefinedSequence = QtCore.Signal(str, dict)

    # signals for master module (i.e. GUI) coming from SequenceGeneratorLogic
    sigBlockDictUpdated = QtCore.Signal(dict)
    sigEnsembleDictUpdated = QtCore.Signal(dict)
    sigSequenceDictUpdated = QtCore.Signal(dict)
    sigAvailableWaveformsUpdated = QtCore.Signal(list)
    sigAvailableSequencesUpdated = QtCore.Signal(list)
    sigSampleEnsembleComplete = QtCore.Signal(object)
    sigSampleSequenceComplete = QtCore.Signal(object)
    sigLoadedAssetUpdated = QtCore.Signal(str, str)
    sigGeneratorSettingsUpdated = QtCore.Signal(dict)
    sigSamplingSettingsUpdated = QtCore.Signal(dict)
    sigPredefinedSequenceGenerated = QtCore.Signal(object, bool)

    def __init__(self, config, **kwargs):
        """ Create PulsedMasterLogic object with connectors.

          @param dict kwargs: optional parameters
        """
        super().__init__(config=config, **kwargs)

        # Dictionary servings as status register
        self.status_dict = dict()

        # point-by-point loop state
        self._pbp_running = False
        self._pbp_index = 0
        self._pbp_variant = 0
        self._pbp_alternating = False
        self._pbp_tau = np.zeros(0)
        self._pbp_positions = np.zeros(0)
        self._pbp_ensemble = None
        self._pbp_temp_ensemble_name = None
        self._pbp_temp_block_names = []
        self._pbp_refocus_active = False
        self._pbp_last_refocus_time = 0.0
        self._pbp_refocus_previous_laser_voltage = None
        return

    def on_activate(self):
        """ Initialisation performed during activation of the module.
        """

        # Initialize status register
        self.status_dict = {'sampling_ensemble_busy': False,
                            'sampling_sequence_busy': False,
                            'sampload_busy': False,
                            'loading_busy': False,
                            'pulser_running': False,
                            'measurement_running': False,
                            'microwave_running': False,
                            'predefined_generation_busy': False,
                            'fitting_busy': False}

        # Connect signals controlling PulsedMeasurementLogic
        self.sigDoFit.connect(
            self.pulsedmeasurementlogic().do_fit, QtCore.Qt.QueuedConnection)
        self.sigToggleMeasurement.connect(
            self.pulsedmeasurementlogic().toggle_pulsed_measurement, QtCore.Qt.QueuedConnection)
        self.sigToggleMeasurementPause.connect(
            self.pulsedmeasurementlogic().toggle_measurement_pause, QtCore.Qt.QueuedConnection)
        self.sigTogglePulser.connect(
            self.pulsedmeasurementlogic().toggle_pulse_generator, QtCore.Qt.QueuedConnection)
        self.sigToggleExtMicrowave.connect(
            self.pulsedmeasurementlogic().toggle_microwave, QtCore.Qt.QueuedConnection)
        self.sigFastCounterSettingsChanged.connect(
            self.pulsedmeasurementlogic().set_fast_counter_settings, QtCore.Qt.QueuedConnection)
        self.sigMeasurementSettingsChanged.connect(
            self.pulsedmeasurementlogic().set_measurement_settings, QtCore.Qt.QueuedConnection)
        self.sigExtMicrowaveSettingsChanged.connect(
            self.pulsedmeasurementlogic().set_microwave_settings, QtCore.Qt.QueuedConnection)
        self.sigAnalysisSettingsChanged.connect(
            self.pulsedmeasurementlogic().set_analysis_settings, QtCore.Qt.QueuedConnection)
        self.sigExtractionSettingsChanged.connect(
            self.pulsedmeasurementlogic().set_extraction_settings, QtCore.Qt.QueuedConnection)
        self.sigTimerIntervalChanged.connect(
            self.pulsedmeasurementlogic().set_timer_interval, QtCore.Qt.QueuedConnection)
        self.sigAlternativeDataTypeChanged.connect(
            self.pulsedmeasurementlogic().set_alternative_data_type, QtCore.Qt.QueuedConnection)
        self.sigManuallyPullData.connect(
            self.pulsedmeasurementlogic().manually_pull_data, QtCore.Qt.QueuedConnection)
        self.sigAcquireSinglePoint.connect(
            self.pulsedmeasurementlogic().acquire_single_point,
            QtCore.Qt.QueuedConnection)
        self.sigAbortSinglePoint.connect(
            self.pulsedmeasurementlogic().abort_single_point,
            QtCore.Qt.QueuedConnection)
        self.sigRequestPointByPoint.connect(
            self.toggle_point_by_point_measurement, QtCore.Qt.QueuedConnection)
        self.sigStartPointOptimizer.connect(
            self.optimizerlogic().start_refocus_once, QtCore.Qt.QueuedConnection)
        self.sigStopPointOptimizer.connect(
            self.optimizerlogic().stop_refocus, QtCore.Qt.QueuedConnection)
        self.optimizerlogic().sigRefocusFinished.connect(
            self._pbp_refocus_finished, QtCore.Qt.QueuedConnection)

        # Connect signals coming from PulsedMeasurementLogic
        self.pulsedmeasurementlogic().sigMeasurementDataUpdated.connect(
            self.sigMeasurementDataUpdated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigSinglePointDone.connect(
            self._pbp_point_done, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigTimerUpdated.connect(
            self.sigTimerUpdated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigFitUpdated.connect(
            self.fit_updated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigMeasurementStatusUpdated.connect(
            self.measurement_status_updated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigPulserRunningUpdated.connect(
            self.pulser_running_updated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigExtMicrowaveRunningUpdated.connect(
            self.ext_microwave_running_updated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigExtMicrowaveSettingsUpdated.connect(
            self.sigExtMicrowaveSettingsUpdated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigFastCounterSettingsUpdated.connect(
            self.sigFastCounterSettingsUpdated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigMeasurementSettingsUpdated.connect(
            self.sigMeasurementSettingsUpdated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigAnalysisSettingsUpdated.connect(
            self.sigAnalysisSettingsUpdated, QtCore.Qt.QueuedConnection)
        self.pulsedmeasurementlogic().sigExtractionSettingsUpdated.connect(
            self.sigExtractionSettingsUpdated, QtCore.Qt.QueuedConnection)

        # Connect signals controlling SequenceGeneratorLogic
        self.sigSavePulseBlock.connect(
            self.sequencegeneratorlogic().save_block, QtCore.Qt.QueuedConnection)
        self.sigSaveBlockEnsemble.connect(
            self.sequencegeneratorlogic().save_ensemble, QtCore.Qt.QueuedConnection)
        self.sigSaveSequence.connect(
            self.sequencegeneratorlogic().save_sequence, QtCore.Qt.QueuedConnection)
        self.sigDeletePulseBlock.connect(
            self.sequencegeneratorlogic().delete_block, QtCore.Qt.QueuedConnection)
        self.sigDeleteBlockEnsemble.connect(
            self.sequencegeneratorlogic().delete_ensemble, QtCore.Qt.QueuedConnection)
        self.sigDeleteSequence.connect(
            self.sequencegeneratorlogic().delete_sequence, QtCore.Qt.QueuedConnection)
        self.sigLoadBlockEnsemble.connect(
            self.sequencegeneratorlogic().load_ensemble, QtCore.Qt.QueuedConnection)
        self.sigLoadSequence.connect(
            self.sequencegeneratorlogic().load_sequence, QtCore.Qt.QueuedConnection)
        self.sigSampleBlockEnsemble.connect(
            self.sequencegeneratorlogic().sample_pulse_block_ensemble, QtCore.Qt.QueuedConnection)
        self.sigSampleSequence.connect(
            self.sequencegeneratorlogic().sample_pulse_sequence, QtCore.Qt.QueuedConnection)
        self.sigClearPulseGenerator.connect(
            self.sequencegeneratorlogic().clear_pulser, QtCore.Qt.QueuedConnection)
        self.sigGeneratorSettingsChanged.connect(
            self.sequencegeneratorlogic().set_pulse_generator_settings, QtCore.Qt.QueuedConnection)
        self.sigSamplingSettingsChanged.connect(
            self.sequencegeneratorlogic().set_generation_parameters, QtCore.Qt.QueuedConnection)
        self.sigGeneratePredefinedSequence.connect(
            self.sequencegeneratorlogic().generate_predefined_sequence, QtCore.Qt.QueuedConnection)

        # Connect signals coming from SequenceGeneratorLogic
        self.sequencegeneratorlogic().sigBlockDictUpdated.connect(
            self.sigBlockDictUpdated, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigEnsembleDictUpdated.connect(
            self.sigEnsembleDictUpdated, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigSequenceDictUpdated.connect(
            self.sigSequenceDictUpdated, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigAvailableWaveformsUpdated.connect(
            self.sigAvailableWaveformsUpdated, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigAvailableSequencesUpdated.connect(
            self.sigAvailableSequencesUpdated, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigGeneratorSettingsUpdated.connect(
            self.sigGeneratorSettingsUpdated, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigSamplingSettingsUpdated.connect(
            self.sigSamplingSettingsUpdated, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigPredefinedSequenceGenerated.connect(
            self.predefined_sequence_generated, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigSampleEnsembleComplete.connect(
            self.sample_ensemble_finished, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigSampleSequenceComplete.connect(
            self.sample_sequence_finished, QtCore.Qt.QueuedConnection)
        self.sequencegeneratorlogic().sigLoadedAssetUpdated.connect(
            self.loaded_asset_updated, QtCore.Qt.QueuedConnection)
        self._pbp_cleanup_stale_assets()
        return

    def on_deactivate(self):
        """

        @return:
        """
        # Disconnect all signals
        # Disconnect signals controlling PulsedMeasurementLogic
        self.sigDoFit.disconnect()
        self.sigToggleMeasurement.disconnect()
        self.sigToggleMeasurementPause.disconnect()
        self.sigTogglePulser.disconnect()
        self.sigToggleExtMicrowave.disconnect()
        self.sigFastCounterSettingsChanged.disconnect()
        self.sigMeasurementSettingsChanged.disconnect()
        self.sigExtMicrowaveSettingsChanged.disconnect()
        self.sigAnalysisSettingsChanged.disconnect()
        self.sigExtractionSettingsChanged.disconnect()
        self.sigTimerIntervalChanged.disconnect()
        self.sigAlternativeDataTypeChanged.disconnect()
        self.sigManuallyPullData.disconnect()
        self.sigAcquireSinglePoint.disconnect()
        self.sigAbortSinglePoint.disconnect()
        self.sigRequestPointByPoint.disconnect()
        self.sigStartPointOptimizer.disconnect()
        self.sigStopPointOptimizer.disconnect()
        self.optimizerlogic().sigRefocusFinished.disconnect(self._pbp_refocus_finished)
        # Disconnect signals coming from PulsedMeasurementLogic
        self.pulsedmeasurementlogic().sigMeasurementDataUpdated.disconnect()
        self.pulsedmeasurementlogic().sigSinglePointDone.disconnect()
        self.pulsedmeasurementlogic().sigTimerUpdated.disconnect()
        self.pulsedmeasurementlogic().sigFitUpdated.disconnect()
        self.pulsedmeasurementlogic().sigMeasurementStatusUpdated.disconnect()
        self.pulsedmeasurementlogic().sigPulserRunningUpdated.disconnect()
        self.pulsedmeasurementlogic().sigExtMicrowaveRunningUpdated.disconnect()
        self.pulsedmeasurementlogic().sigExtMicrowaveSettingsUpdated.disconnect()
        self.pulsedmeasurementlogic().sigFastCounterSettingsUpdated.disconnect()
        self.pulsedmeasurementlogic().sigMeasurementSettingsUpdated.disconnect()
        self.pulsedmeasurementlogic().sigAnalysisSettingsUpdated.disconnect()
        self.pulsedmeasurementlogic().sigExtractionSettingsUpdated.disconnect()

        # Disconnect signals controlling SequenceGeneratorLogic
        self.sigSavePulseBlock.disconnect()
        self.sigSaveBlockEnsemble.disconnect()
        self.sigSaveSequence.disconnect()
        self.sigDeletePulseBlock.disconnect()
        self.sigDeleteBlockEnsemble.disconnect()
        self.sigDeleteSequence.disconnect()
        self.sigLoadBlockEnsemble.disconnect()
        self.sigLoadSequence.disconnect()
        self.sigSampleBlockEnsemble.disconnect()
        self.sigSampleSequence.disconnect()
        self.sigClearPulseGenerator.disconnect()
        self.sigGeneratorSettingsChanged.disconnect()
        self.sigSamplingSettingsChanged.disconnect()
        self.sigGeneratePredefinedSequence.disconnect()
        # Disconnect signals coming from SequenceGeneratorLogic
        self.sequencegeneratorlogic().sigBlockDictUpdated.disconnect()
        self.sequencegeneratorlogic().sigEnsembleDictUpdated.disconnect()
        self.sequencegeneratorlogic().sigSequenceDictUpdated.disconnect()
        self.sequencegeneratorlogic().sigAvailableWaveformsUpdated.disconnect()
        self.sequencegeneratorlogic().sigAvailableSequencesUpdated.disconnect()
        self.sequencegeneratorlogic().sigGeneratorSettingsUpdated.disconnect()
        self.sequencegeneratorlogic().sigSamplingSettingsUpdated.disconnect()
        self.sequencegeneratorlogic().sigPredefinedSequenceGenerated.disconnect()
        self.sequencegeneratorlogic().sigSampleEnsembleComplete.disconnect()
        self.sequencegeneratorlogic().sigSampleSequenceComplete.disconnect()
        self.sequencegeneratorlogic().sigLoadedAssetUpdated.disconnect()
        return

    #######################################################################
    ###             Point-by-point measurement helpers                  ###
    #######################################################################
    def _loaded_pico_sweep_has_multiple_syncs(self):
        """Return sync-edge count if a PicoHarp sweep would merge readouts."""
        fast_counter = self.pulsedmeasurementlogic().fastcounter()
        if 'picoharp' not in type(fast_counter).__name__.lower():
            return 0
        asset_name, asset_type = self.loaded_asset
        if asset_type != 'PulseBlockEnsemble':
            return 0
        ensembles = self.sequencegeneratorlogic().saved_pulse_block_ensembles
        ensemble = ensembles.get(asset_name)
        if ensemble is None:
            matches = [item for name, item in ensembles.items()
                       if name.startswith(asset_name or '')]
            if len(matches) != 1:
                return 0
            ensemble = matches[0]
        generation_parameters = ensemble.sampling_information.get(
            'generation_parameters', {})
        sync_channel = generation_parameters.get('sync_channel', '')
        if not sync_channel:
            return 0
        blocks = self.sequencegeneratorlogic().saved_pulse_blocks
        sync_edges = 0
        previous_high = False
        for block_name, repetitions in ensemble.block_list:
            for dummy in range(repetitions + 1):
                for element in blocks[block_name].element_list:
                    high = bool(element.digital_high.get(sync_channel, False))
                    if high and not previous_high:
                        sync_edges += 1
                    previous_high = high
        return sync_edges

    def render_single_point(self, ensemble, index, name=None, variant=None):
        """ Build a single-point PulseBlockEnsemble for point ``index`` from a
        swept (multi-point) ensemble.

        The sweep is encoded in each PulseBlockElement's ``increment_s``: point i
        sets every element length to ``init_length_s + i * increment_s`` and plays
        the swept block exactly once. Non-incrementing ("fixed") blocks - e.g. a
        sync or init block - are kept as-is. This works for any block-editor
        sequence, not just the predefined methods.

        @param PulseBlockEnsemble ensemble: the multi-point ensemble to decompose
        @param float index: point position in units of the ensemble increment.
                            Integer values reproduce the original sweep points;
                            fractional values allow logarithmic interpolation.
        @param str name: optional name for the produced ensemble/blocks
        @param int variant: for point-by-point acquisition, select shot 0
                            (MW on) or shot 1 (MW off) from an alternating pair.
                            None leaves all shots in the rendered asset.
        @return (PulseBlockEnsemble, list): the single-point ensemble and a list of
                the NEW PulseBlock objects it references (must be saved in the
                sequence generator before sampling).
        """
        gen = self.sequencegeneratorlogic()
        blocks_by_name = gen.saved_pulse_blocks
        name = name or '{0}_pt{1}'.format(ensemble.name, index)
        new_blocks = list()
        new_block_list = list()
        sweep_encoded_by_increment = False
        for bi, (block_name, reps) in enumerate(ensemble.block_list):
            block = blocks_by_name[block_name]
            has_increment = any(el.increment_s != 0 for el in block.element_list)
            if has_increment and reps > 0:
                sweep_encoded_by_increment = True
                new_elements = list()
                for el in block.element_list:
                    ne = copy.deepcopy(el)
                    ne.init_length_s = el.init_length_s + float(index) * el.increment_s
                    if ne.init_length_s < 0:
                        raise ValueError('Point rendering produced a negative element length.')
                    ne.increment_s = 0.0
                    new_elements.append(ne)
                nb = PulseBlock(name='{0}_b{1}'.format(name, bi), element_list=new_elements)
                new_blocks.append(nb)
                new_block_list.append((nb.name, 0))
            else:
                new_block_list.append((block_name, reps))

        # New assets contain an explicit sync element at the user-selected
        # location and are left unchanged.  For compatibility only, legacy Qudi
        # assets that append a standalone sync block after the whole sweep are
        # converted to evolution/MW -> sync -> first laser -> recovery/idle.
        block_lookup = dict(blocks_by_name)
        block_lookup.update({block.name: block for block in new_blocks})
        generation_parameters = ensemble.sampling_information.get(
            'generation_parameters', {})
        sync_channel = generation_parameters.get('sync_channel', '')
        laser_channel = generation_parameters.get('laser_channel', '')
        if new_block_list and sync_channel and laser_channel:
            final_block = block_lookup[new_block_list[-1][0]]
            final_is_sync = any(element.digital_high.get(sync_channel, False)
                                for element in final_block.element_list)
            if final_is_sync:
                readout_location = None
                for list_index, (candidate_name, candidate_reps) in enumerate(
                        new_block_list[:-1]):
                    candidate = block_lookup[candidate_name]
                    for element_index, element in enumerate(candidate.element_list):
                        laser_high = (element.laser_on or
                                      element.digital_high.get(laser_channel, False))
                        if laser_high:
                            readout_location = (list_index, element_index,
                                                candidate, candidate_reps)
                            break
                    if readout_location is not None:
                        break
                if readout_location is not None:
                    list_index, element_index, readout_block, readout_reps = readout_location
                    if readout_reps != 0:
                        raise ValueError('Single-point readout block still has repetitions.')
                    pre_elements = copy.deepcopy(readout_block.element_list[:element_index])
                    post_elements = copy.deepcopy(readout_block.element_list[element_index:])
                    replacement = list()
                    if pre_elements:
                        pre_block = PulseBlock('{0}_evolution'.format(name), pre_elements)
                        new_blocks.append(pre_block)
                        replacement.append((pre_block.name, 0))
                    replacement.append(new_block_list[-1])
                    post_block = PulseBlock('{0}_readout'.format(name), post_elements)
                    new_blocks.append(post_block)
                    replacement.append((post_block.name, 0))
                    new_block_list[list_index:list_index + 1] = replacement
                    del new_block_list[-1]

        # Explicit-point predefined methods store all points consecutively in
        # one fixed block, while incremented methods store one template with
        # repetitions.  Reduce either representation to one synchronized shot.
        # Alternating assets contain two timing-identical shots per point:
        # variant 0 is MW on and variant 1 is MW off.
        if variant is not None:
            block_lookup.update({block.name: block for block in new_blocks})
            flat_elements = list()
            for block_name, repetitions in new_block_list:
                block = block_lookup[block_name]
                for dummy in range(repetitions + 1):
                    flat_elements.extend(copy.deepcopy(block.element_list))

            sync_positions = list()
            previous_high = False
            for element_index, element in enumerate(flat_elements):
                high = bool(element.digital_high.get(sync_channel, False))
                if high and not previous_high:
                    sync_positions.append(element_index)
                previous_high = high
            if not sync_positions:
                raise ValueError('Single-point rendering found no explicit sync pulse.')

            alternating = bool(ensemble.measurement_information.get('alternating', False))
            variants_per_point = 2 if alternating else 1
            if variant < 0 or variant >= variants_per_point:
                raise ValueError('Invalid alternating shot index: {0}'.format(variant))
            if sweep_encoded_by_increment:
                shot_index = int(variant)
            else:
                rounded_index = int(round(float(index)))
                if abs(float(index) - rounded_index) > 1e-9:
                    raise ValueError('Log interpolation is unavailable for an explicit point list.')
                shot_index = rounded_index * variants_per_point + int(variant)

            if len(sync_positions) == 1:
                if shot_index != 0:
                    raise ValueError('Requested shot is absent from the rendered sequence.')
                selected_elements = flat_elements
            else:
                shot_period = sync_positions[1] - sync_positions[0]
                if (shot_period <= 0 or
                        any((right - left) != shot_period
                            for left, right in zip(sync_positions[:-1], sync_positions[1:])) or
                        len(flat_elements) != len(sync_positions) * shot_period):
                    raise ValueError(
                        'Cannot separate synchronized shots: each point/alternate must have '
                        'the same editable element structure.')
                if shot_index >= len(sync_positions):
                    raise ValueError('Point index exceeds the synchronized shots in this asset.')
                first = shot_index * shot_period
                selected_elements = flat_elements[first:first + shot_period]

            shot_block = PulseBlock(name='{0}_shot'.format(name),
                                    element_list=selected_elements)
            new_blocks = [shot_block]
            new_block_list = [(shot_block.name, 0)]

        block_lookup.update({block.name: block for block in new_blocks})
        total_length = sum(block_lookup[block_name].init_length_s * (reps + 1)
                           for block_name, reps in new_block_list)
        if total_length < self._pbp_record_length:
                pad_length = self._pbp_record_length - total_length
                # A remainder close to the record boundary can be shorter than
                # one legal PulseBlaster instruction (for example 10 ns at
                # point 67 of a 20 ns-step Rabi scan).  Extending the idle pad
                # to the hardware minimum is safe: the next sync then occurs
                # just after, rather than just before, the histogram window.
                constraints = gen.pulse_generator_constraints
                sample_rate = gen.pulse_generator_settings.get('sample_rate', 0.0)
                min_length_s = (constraints.waveform_length.min / sample_rate
                                if sample_rate > 0 else 0.0)
                if 0 < pad_length < min_length_s:
                    pad_length = min_length_s
                padding_element = PulseBlockElement(
                    init_length_s=pad_length,
                    increment_s=0.0,
                    pulse_function={channel: SamplingFunctions.Idle()
                                    for channel in gen.analog_channels},
                    digital_high={channel: False for channel in gen.digital_channels},
                    laser_on=False)
                padding_block = PulseBlock(
                    name='{0}_histpad'.format(name),
                    element_list=[padding_element])
                new_blocks.append(padding_block)
                # Padding is after readout and before the next repetition's MW.
                new_block_list.append((padding_block.name, 0))
        new_ensemble = PulseBlockEnsemble(name=name, block_list=new_block_list,
                                          rotating_frame=ensemble.rotating_frame)
        new_ensemble.measurement_information = copy.deepcopy(ensemble.measurement_information)
        return new_ensemble, new_blocks

    def toggle_point_by_point_measurement(self, start):
        """ Start/stop a point-by-point measurement of the currently loaded
        ensemble. Each controlled-variable point is played on its own and its
        readout accumulated separately (integration-time / max-counts stop). """
        if start:
            try:
                self.start_point_by_point()
            except Exception:
                self.log.exception('Unable to start point-by-point measurement.')
                self._pbp_running = False
            if not self._pbp_running:
                # Return the toolbar to Stop/idle after any preflight failure.
                self.sigMeasurementStatusUpdated.emit(False, False)
        else:
            self.stop_point_by_point()

    def start_point_by_point(self):
        if self._pbp_running:
            self.log.warning('Point-by-point measurement already running.')
            return
        gen = self.sequencegeneratorlogic()
        meas = self.pulsedmeasurementlogic()

        name, asset_type = self.loaded_asset
        if not name or asset_type != 'PulseBlockEnsemble':
            self.log.error('Point-by-point mode needs a loaded PulseBlockEnsemble.')
            return
        ensembles = gen.saved_pulse_block_ensembles
        if name in ensembles:
            source_name = name
        else:
            # SpinAPI/PulseBlaster reports a shortened waveform name (for
            # example ``rabi_live`` for ensemble ``rabi_live_test``). Resolve a
            # unique saved ensemble whose name begins with the hardware name.
            matches = [saved_name for saved_name in ensembles
                       if saved_name.startswith(name)
                       and not (saved_name.rsplit('_pt', 1)[-1].isdigit()
                                and '_pt' in saved_name)]
            if len(matches) != 1:
                self.log.error(
                    'Loaded PulseBlaster asset "{0}" does not identify one saved '
                    'ensemble (matches: {1}). Reload the desired ensemble.'.format(
                        name, matches))
                return
            source_name = matches[0]
            self.log.info('Resolved PulseBlaster asset "{0}" to ensemble "{1}".'
                          ''.format(name, source_name))
        self._pbp_ensemble = ensembles[source_name]
        generation_parameters = self._pbp_ensemble.sampling_information.get(
            'generation_parameters', {})
        readout_length = float(generation_parameters.get('laser_length', 0.0) or 0.0)
        if readout_length <= 0:
            laser_channel = generation_parameters.get('laser_channel', '')
            for block_name, _reps in self._pbp_ensemble.block_list:
                for element in gen.saved_pulse_blocks[block_name].element_list:
                    if element.laser_on or element.digital_high.get(laser_channel, False):
                        readout_length = max(readout_length, element.init_length_s)
        if readout_length <= 0:
            self.log.error('Unable to identify a readout laser pulse in the loaded ensemble.')
            return
        self._pbp_record_length = (float(self._pbp_photon_delay) + readout_length +
                                   float(self._pbp_histogram_margin))
        self.log.info('Point histogram automatically set to {0:.3f} us '
                      '(PicoHarp delay {1:.3f} us + readout {2:.3f} us + '
                      'margin {3:.3f} us).'.format(
                          self._pbp_record_length * 1e6,
                          float(self._pbp_photon_delay) * 1e6,
                          readout_length * 1e6,
                          float(self._pbp_histogram_margin) * 1e6))
        cv = self._pbp_ensemble.measurement_information.get('controlled_variable')
        if cv is None or len(cv) == 0:
            self.log.error('Loaded ensemble has no controlled_variable; cannot run point-by-point.')
            return

        loaded_tau = np.asarray(cv, dtype=float)
        self._pbp_tau = loaded_tau.copy()
        self._pbp_positions = np.arange(loaded_tau.size, dtype=float)
        if self._pbp_spacing == 'log':
            if loaded_tau.size < 2 or loaded_tau[0] <= 0 or loaded_tau[-1] <= 0:
                self.log.error('Log point spacing needs at least two positive controlled-variable values.')
                return
            self._pbp_tau = np.geomspace(loaded_tau[0], loaded_tau[-1], loaded_tau.size)
            span = loaded_tau[-1] - loaded_tau[0]
            if span == 0:
                self.log.error('Log point spacing needs distinct controlled-variable endpoints.')
                return
            self._pbp_positions = ((self._pbp_tau - loaded_tau[0]) / span
                                   * (loaded_tau.size - 1))

        self._pbp_alternating = bool(
            self._pbp_ensemble.measurement_information.get('alternating', False))
        variants_per_point = 2 if self._pbp_alternating else 1

        # Every rendered histogram must have exactly one synchronization edge.
        # Alternating MW-on/MW-off pairs are rendered and acquired separately.
        sync_channel = generation_parameters.get('sync_channel', '')
        if not sync_channel:
            self.log.error('Point-by-point measurement needs an explicit sync channel.')
            return
        for variant in range(variants_per_point):
            test_ensemble, test_blocks = self.render_single_point(
                self._pbp_ensemble, self._pbp_positions[0], variant=variant)
            test_lookup = dict(gen.saved_pulse_blocks)
            test_lookup.update({block.name: block for block in test_blocks})
            sync_edges = 0
            previous_high = False
            for block_name, repetitions in test_ensemble.block_list:
                for dummy in range(repetitions + 1):
                    for element in test_lookup[block_name].element_list:
                        high = bool(element.digital_high.get(sync_channel, False))
                        if high and not previous_high:
                            sync_edges += 1
                        previous_high = high
            if sync_edges != 1:
                self.log.error(
                    'Point-by-point measurement needs exactly one {0} rising edge '
                    'per histogram, but alternate {1} contains {2}.'.format(
                        sync_channel, variant + 1, sync_edges))
                return

        # Reject an invalid sweep before programming the PulseBlaster.
        constraints = gen.pulse_generator_constraints
        sample_rate = gen.pulse_generator_settings.get('sample_rate', 0.0)
        min_length_s = (constraints.waveform_length.min / sample_rate
                        if sample_rate > 0 else 0.0)
        if min_length_s > 0:
            for point_index, position in enumerate(self._pbp_positions):
                for variant in range(variants_per_point):
                    _, rendered_blocks = self.render_single_point(
                        self._pbp_ensemble, position, variant=variant)
                    for block in rendered_blocks:
                        for element_index, element in enumerate(block.element_list):
                            length = element.init_length_s
                            if 0 < length < min_length_s:
                                self.log.error(
                                    'Cannot start point-by-point measurement: point {0}, '
                                    'alternate {1} contains a {2:.2f} ns element (block '
                                    '"{3}", element {4}); PulseBlaster minimum is '
                                    '{5:.2f} ns. Increase tau_start or the offending '
                                    'pulse length.'.format(
                                        point_index + 1, variant + 1, length * 1e9,
                                        block.name, element_index + 1,
                                        min_length_s * 1e9))
                                return
        n = self._pbp_tau.size
        number_of_lasers = int(n * variants_per_point)
        meas.set_measurement_settings(controlled_variable=list(self._pbp_tau),
                                      number_of_lasers=number_of_lasers,
                                      alternating=self._pbp_alternating)
        if self._pbp_alternating:
            # The generated pair is MW-on followed by MW-off; display their
            # pointwise contrast by default while retaining both raw traces.
            meas.set_alternative_data_type('Delta')
        signal_rows = 3 if self._pbp_alternating else 2
        meas.signal_data = np.zeros((signal_rows, n), dtype=float)
        meas.signal_data[0] = self._pbp_tau
        meas.signal_alt_data = np.zeros((signal_rows, n), dtype=float)
        meas.signal_alt_data[0] = self._pbp_tau
        meas.measurement_error = np.zeros((signal_rows, n), dtype=float)
        meas.measurement_error[0] = self._pbp_tau

        self._pbp_index = 0
        self._pbp_variant = 0
        self._pbp_running = True
        self._pbp_refocus_active = False
        self._pbp_last_refocus_time = time.monotonic()
        if (meas.ext_microwave_settings.get('use_ext_microwave', False) and
                meas.prepare_microwave_for_measurement() < 0):
            self.log.error('Cannot start point-by-point measurement: external '
                           'microwave setup or verification failed.')
            self._pbp_running = False
            meas.sigMeasurementStatusUpdated.emit(False, False)
            return
        if meas.module_state() != 'locked':
            meas.module_state.lock()
        meas.sigMeasurementStatusUpdated.emit(True, False)
        self._pbp_run_point(0)

    def stop_point_by_point(self):
        self._pbp_running = False
        self.sigAbortSinglePoint.emit()
        if self._pbp_refocus_active:
            self.log.info('Stopping automatic refocus before ending point-by-point measurement.')
            self.sigStopPointOptimizer.emit()
            return
        self._pbp_finish()

    def _pbp_run_point(self, i):
        if not self._pbp_running or i >= self._pbp_tau.size:
            self._pbp_finish()
            return
        gen = self.sequencegeneratorlogic()
        if self._pbp_variant == 0:
            self.sigPointByPointProgress.emit(i + 1, int(self._pbp_tau.size),
                                              float(self._pbp_tau[i]))
        variant_suffix = '_v{0}'.format(self._pbp_variant) if self._pbp_alternating else ''
        single_ens, new_blocks = self.render_single_point(
            self._pbp_ensemble, self._pbp_positions[i],
            name='{0}_pt{1}{2}'.format(self._pbp_ensemble.name, i, variant_suffix),
            variant=self._pbp_variant)
        # Loading an asset normally invokes its measurement metadata. Replace
        # sweep-wide metadata so the temporary one-point asset cannot configure
        # the PicoHarp for the full ensemble duration/laser count.
        single_ens.measurement_information['controlled_variable'] = np.asarray(
            [self._pbp_tau[i]])
        single_ens.measurement_information['number_of_lasers'] = 1
        single_ens.measurement_information['alternating'] = False
        single_ens.measurement_information['counting_length'] = self._pbp_record_length
        for b in new_blocks:
            gen.save_block(b)
        gen.save_ensemble(single_ens)
        gen.sample_pulse_block_ensemble(single_ens)
        gen.load_ensemble(single_ens)
        # The previous point is no longer loaded and can safely be removed from
        # both the asset browser and disk.  Point assets are implementation
        # details, not user-created pulse blocks.
        self._pbp_cleanup_temporary_asset()
        self._pbp_temp_ensemble_name = single_ens.name
        self._pbp_temp_block_names = [block.name for block in new_blocks]
        # Histogram length is deliberately independent of the full sequence
        # duration. For T1 a sequence may be 100 ms long while only a short
        # readout window after the sync pulse needs to be histogrammed.
        self.sigAcquireSinglePoint.emit(
            self._pbp_record_length, self._pbp_integration_time,
            self._pbp_max_counts_per_bin)

    @QtCore.Slot(float, float)
    def _pbp_point_done(self, signal, error):
        if not self._pbp_running:
            return
        meas = self.pulsedmeasurementlogic()
        i = self._pbp_index
        if i < meas.signal_data.shape[1]:
            row = 1 + self._pbp_variant
            meas.signal_data[row, i] = signal
            meas.measurement_error[row, i] = error
            meas._compute_alt_data()
            meas.sigMeasurementDataUpdated.emit()
        if self._pbp_alternating and self._pbp_variant == 0:
            self._pbp_variant = 1
            self._pbp_run_point(self._pbp_index)
            return
        self._pbp_variant = 0
        self._pbp_index += 1
        refocus_due = (self._pbp_auto_refocus and
                       self._pbp_index < self._pbp_tau.size and
                       time.monotonic() - self._pbp_last_refocus_time >=
                       60.0 * self._pbp_refocus_interval_min)
        if refocus_due:
            self._pbp_start_refocus()
        else:
            self._pbp_run_point(self._pbp_index)

    def _pbp_start_refocus(self):
        """Run confocal optimization between two completed point histograms."""
        optimizer = self.optimizerlogic()
        if optimizer.module_state() == 'locked':
            self.log.warning('Automatic refocus is due, but optimizer is busy. '
                             'Will retry after the next point.')
            self._pbp_run_point(self._pbp_index)
            return
        meas = self.pulsedmeasurementlogic()
        if meas.ext_microwave_settings.get('use_ext_microwave', False):
            meas.microwave_off()

        # Optimization uses full, continuous illumination rather than the
        # pulsed-measurement readout duty cycle. Preserve the user's AO3 value
        # and restore it after refocus.
        control = self.lasermwcontrollogic()
        if control is not None:
            try:
                self._pbp_refocus_previous_laser_voltage = control.get_laser_voltage()
                control.set_laser_voltage(float(self._refocus_laser_voltage))
                actual_voltage = control.get_laser_voltage()
                if abs(actual_voltage - float(self._refocus_laser_voltage)) > 1e-6:
                    raise RuntimeError(
                        'AO3 readback is {0:.3f} V after requesting {1:.3f} V.'
                        ''.format(actual_voltage, float(self._refocus_laser_voltage)))
            except Exception:
                self.log.exception('Unable to set full laser power for automatic refocus.')
                self._pbp_restore_refocus_laser_voltage()
                self._pbp_run_point(self._pbp_index)
                return
        else:
            self.log.warning('No laser-power control is connected; automatic refocus '
                             'will use the current AO3 voltage.')

        self._pbp_refocus_active = True
        # A looping DC instruction holds d_ch1 high for the entire optimizer
        # scan: effectively unlimited laser-pulse length.
        meas.pulsegenerator().constant_output(active_channels=[0])
        self.sigPointByPointRefocus.emit(True, None)
        self.log.info('Starting automatic confocal optimization between points {0} and {1} '
                      'with continuous laser at {2:.3f} V.'
                      ''.format(self._pbp_index, self._pbp_index + 1,
                                float(self._refocus_laser_voltage)))
        self.sigStartPointOptimizer.emit(None, 'pulsed_point_by_point')

    def _pbp_restore_refocus_laser_voltage(self):
        """Restore the AO3 voltage saved before automatic optimization."""
        previous = self._pbp_refocus_previous_laser_voltage
        self._pbp_refocus_previous_laser_voltage = None
        control = self.lasermwcontrollogic()
        if previous is None or control is None:
            return
        try:
            control.set_laser_voltage(previous)
        except Exception:
            self.log.exception('Unable to restore AO3 after automatic refocus.')

    @QtCore.Slot(str, list)
    def _pbp_refocus_finished(self, caller_tag, optimal_pos):
        if caller_tag != 'pulsed_point_by_point' or not self._pbp_refocus_active:
            return
        meas = self.pulsedmeasurementlogic()
        # Explicitly drive every PulseBlaster output low before restoring a
        # point sequence; stop() alone may preserve the last TTL state.
        meas.pulsegenerator().constant_output(active_channels=[])
        meas.pulse_generator_off()
        self._pbp_restore_refocus_laser_voltage()
        self._pbp_refocus_active = False
        self._pbp_last_refocus_time = time.monotonic()
        self.sigPointByPointRefocus.emit(False, optimal_pos)
        if not self._pbp_running:
            self._pbp_finish()
            return
        if (meas.ext_microwave_settings.get('use_ext_microwave', False) and
                meas.prepare_microwave_for_measurement() < 0):
            self.log.error('Stopping point-by-point measurement because microwave '
                           'setup failed after automatic refocus.')
            self._pbp_finish()
            return
        self._pbp_run_point(self._pbp_index)

    def _pbp_finish(self):
        self._pbp_running = False
        self._pbp_refocus_active = False
        meas = self.pulsedmeasurementlogic()
        self._pbp_restore_refocus_laser_voltage()
        if meas.ext_microwave_settings.get('use_ext_microwave', False):
            meas.microwave_off()
        if meas.module_state() == 'locked':
            meas.module_state.unlock()
        if self._pbp_tau.size:
            variants_per_point = 2 if self._pbp_alternating else 1
            meas.set_measurement_settings(controlled_variable=list(self._pbp_tau),
                                          number_of_lasers=int(self._pbp_tau.size *
                                                               variants_per_point),
                                          alternating=self._pbp_alternating)
        # Every point is loaded as a temporary asset. Restore the user's source
        # ensemble so another run starts from the original custom sequence.
        if self._pbp_ensemble is not None:
            try:
                gen = self.sequencegeneratorlogic()
                gen.sample_pulse_block_ensemble(self._pbp_ensemble)
                gen.load_ensemble(self._pbp_ensemble)
                self._pbp_cleanup_temporary_asset()
            except Exception:
                self.log.exception('Unable to restore the source ensemble after '
                                   'point-by-point acquisition.')
        self.sigPointByPointProgress.emit(0, int(self._pbp_tau.size), 0.0)
        meas.sigMeasurementStatusUpdated.emit(False, False)

    def _pbp_cleanup_temporary_asset(self):
        """Remove the internally rendered one-point asset after it is unloaded."""
        gen = self.sequencegeneratorlogic()
        if self._pbp_temp_ensemble_name:
            gen.delete_ensemble(self._pbp_temp_ensemble_name)
        for block_name in self._pbp_temp_block_names:
            gen.delete_block(block_name)
        self._pbp_temp_ensemble_name = None
        self._pbp_temp_block_names = []

    def _pbp_cleanup_stale_assets(self):
        """Delete point-rendering artifacts left on disk by older runs."""
        gen = self.sequencegeneratorlogic()
        ensemble_names = list(gen.saved_pulse_block_ensembles)
        block_names = list(gen.saved_pulse_blocks)
        stale_ensembles = [name for name in ensemble_names
                           if re.match(r'^.+_pt\d+(?:_v[01])?$', name)]
        stale_blocks = [name for name in block_names
                        if re.match(r'^.+_pt\d+(?:_v[01])?_(?:b\d+|evolution|readout|shot|histpad)$',
                                    name)]
        for name in stale_ensembles:
            gen.delete_ensemble(name)
        for name in stale_blocks:
            gen.delete_block(name)
        if stale_ensembles or stale_blocks:
            self.log.info('Removed {0} stale point ensembles and {1} stale point blocks.'
                          ''.format(len(stale_ensembles), len(stale_blocks)))

    @property
    def point_by_point_settings(self):
        """Return point-by-point acquisition settings for the GUI."""
        return {
            'mode': self._measurement_mode,
            'integration_time': float(self._pbp_integration_time),
            'max_counts_per_bin': int(self._pbp_max_counts_per_bin),
            'spacing': self._pbp_spacing,
            'record_length': float(self._pbp_record_length),
            'auto_refocus': bool(self._pbp_auto_refocus),
            'refocus_interval_min': float(self._pbp_refocus_interval_min)
        }

    def set_point_by_point_settings(self, mode=None, integration_time=None,
                                    max_counts_per_bin=None, spacing=None,
                                    record_length=None, auto_refocus=None,
                                    refocus_interval_min=None):
        """Update point-by-point acquisition settings while idle."""
        if self._pbp_running or self.status_dict.get('measurement_running', False):
            self.log.warning('Cannot change point-by-point settings while measuring.')
            return self.point_by_point_settings
        if mode is not None:
            if mode not in ('sweep', 'point_by_point'):
                raise ValueError('Unknown measurement mode: {0}'.format(mode))
            self._measurement_mode = mode
        if integration_time is not None:
            self._pbp_integration_time = max(0.0, float(integration_time))
        if max_counts_per_bin is not None:
            self._pbp_max_counts_per_bin = max(0, int(max_counts_per_bin))
        if record_length is not None:
            self._pbp_record_length = max(0.0, float(record_length))
        if spacing is not None:
            if spacing not in ('as_loaded', 'log'):
                raise ValueError('Unknown point spacing: {0}'.format(spacing))
            self._pbp_spacing = spacing
        if auto_refocus is not None:
            self._pbp_auto_refocus = bool(auto_refocus)
        if refocus_interval_min is not None:
            self._pbp_refocus_interval_min = max(0.1, float(refocus_interval_min))
        if self._measurement_mode == 'point_by_point' \
                and self._pbp_integration_time <= 0 \
                and self._pbp_max_counts_per_bin <= 0:
            raise ValueError('Point-by-point mode needs an integration-time or count limit.')
        if self._measurement_mode == 'point_by_point' and self._pbp_record_length <= 0:
            raise ValueError('Point-by-point histogram length must be greater than zero.')
        return self.point_by_point_settings

    #######################################################################
    ###             Pulsed measurement properties                       ###
    #######################################################################
    @property
    def fast_counter_constraints(self):
        return self.pulsedmeasurementlogic().fast_counter_constraints

    @property
    def fast_counter_settings(self):
        return self.pulsedmeasurementlogic().fast_counter_settings

    @property
    def elapsed_sweeps(self):
        return self.pulsedmeasurementlogic().elapsed_sweeps

    @property
    def elapsed_time(self):
        return self.pulsedmeasurementlogic().elapsed_time

    @property
    def ext_microwave_constraints(self):
        return self.pulsedmeasurementlogic().ext_microwave_constraints

    @property
    def ext_microwave_settings(self):
        return self.pulsedmeasurementlogic().ext_microwave_settings

    @property
    def measurement_settings(self):
        return self.pulsedmeasurementlogic().measurement_settings

    @property
    def timer_interval(self):
        return self.pulsedmeasurementlogic().timer_interval

    @property
    def analysis_methods(self):
        return self.pulsedmeasurementlogic().analysis_methods

    @property
    def extraction_methods(self):
        return self.pulsedmeasurementlogic().extraction_methods

    @property
    def analysis_settings(self):
        return self.pulsedmeasurementlogic().analysis_settings

    @property
    def extraction_settings(self):
        return self.pulsedmeasurementlogic().extraction_settings

    @property
    def signal_data(self):
        return self.pulsedmeasurementlogic().signal_data

    @property
    def signal_alt_data(self):
        return self.pulsedmeasurementlogic().signal_alt_data

    @property
    def measurement_error(self):
        return self.pulsedmeasurementlogic().measurement_error

    @property
    def raw_data(self):
        return self.pulsedmeasurementlogic().raw_data

    @property
    def laser_data(self):
        return self.pulsedmeasurementlogic().laser_data

    @property
    def point_analysis_rising_time(self):
        return self.pulsedmeasurementlogic().point_analysis_rising_time

    @property
    def point_analysis_windows_absolute(self):
        return self.pulsedmeasurementlogic().point_analysis_windows_absolute

    @property
    def alternative_data_type(self):
        return self.pulsedmeasurementlogic().alternative_data_type

    @property
    def fit_container(self):
        return self.pulsedmeasurementlogic().fc

    #######################################################################
    ###             Pulsed measurement methods                          ###
    #######################################################################
    @QtCore.Slot(dict)
    def set_measurement_settings(self, settings_dict=None, **kwargs):
        """

        @param settings_dict:
        @param kwargs:
        """
        if isinstance(settings_dict, dict):
            self.sigMeasurementSettingsChanged.emit(settings_dict)
        else:
            self.sigMeasurementSettingsChanged.emit(kwargs)
        return

    @QtCore.Slot(dict)
    def set_fast_counter_settings(self, settings_dict=None, **kwargs):
        """

        @param settings_dict:
        @param kwargs:
        """
        if isinstance(settings_dict, dict):
            self.sigFastCounterSettingsChanged.emit(settings_dict)
        else:
            self.sigFastCounterSettingsChanged.emit(kwargs)
        return

    @QtCore.Slot(dict)
    def set_ext_microwave_settings(self, settings_dict=None, **kwargs):
        """

        @param settings_dict:
        @param kwargs:
        """
        if isinstance(settings_dict, dict):
            self.sigExtMicrowaveSettingsChanged.emit(settings_dict)
        else:
            self.sigExtMicrowaveSettingsChanged.emit(kwargs)
        return

    @QtCore.Slot(dict)
    def set_analysis_settings(self, settings_dict=None, **kwargs):
        """

        @param settings_dict:
        @param kwargs:
        """
        if isinstance(settings_dict, dict):
            self.sigAnalysisSettingsChanged.emit(settings_dict)
        else:
            self.sigAnalysisSettingsChanged.emit(kwargs)
        return

    @QtCore.Slot(dict)
    def set_extraction_settings(self, settings_dict=None, **kwargs):
        """

        @param settings_dict:
        @param kwargs:
        """
        if isinstance(settings_dict, dict):
            self.sigExtractionSettingsChanged.emit(settings_dict)
        else:
            self.sigExtractionSettingsChanged.emit(kwargs)
        return

    @QtCore.Slot(int)
    @QtCore.Slot(float)
    def set_timer_interval(self, interval):
        """

        @param int|float interval: The timer interval to set in seconds.
        """
        if isinstance(interval, (int, float)):
            self.sigTimerIntervalChanged.emit(interval)
        return

    @QtCore.Slot(str)
    def set_alternative_data_type(self, alt_data_type):
        """

        @param alt_data_type:
        @return:
        """
        if isinstance(alt_data_type, str):
            self.sigAlternativeDataTypeChanged.emit(alt_data_type)
        return

    @QtCore.Slot()
    def manually_pull_data(self):
        """
        """
        self.sigManuallyPullData.emit()
        return

    @QtCore.Slot(bool)
    def toggle_ext_microwave(self, switch_on):
        """

        @param switch_on:
        """
        if isinstance(switch_on, bool):
            self.sigToggleExtMicrowave.emit(switch_on)
        return

    @QtCore.Slot(bool)
    def ext_microwave_running_updated(self, is_running):
        """

        @param is_running:
        """
        if isinstance(is_running, bool):
            self.status_dict['microwave_running'] = is_running
            self.sigExtMicrowaveRunningUpdated.emit(is_running)
        return

    @QtCore.Slot(bool)
    def toggle_pulse_generator(self, switch_on):
        """

        @param switch_on:
        """
        if isinstance(switch_on, bool):
            self.sigTogglePulser.emit(switch_on)
        return

    @QtCore.Slot(bool)
    def pulser_running_updated(self, is_running):
        """

        @param is_running:
        """
        if isinstance(is_running, bool):
            self.status_dict['pulser_running'] = is_running
            self.sigPulserRunningUpdated.emit(is_running)
        return

    @QtCore.Slot(bool)
    @QtCore.Slot(bool, str)
    def toggle_pulsed_measurement(self, start, stash_raw_data_tag=''):
        """

        @param bool start:
        @param str stash_raw_data_tag:
        """
        if isinstance(start, bool) and isinstance(stash_raw_data_tag, str):
            if self._measurement_mode == 'point_by_point':
                self.toggle_point_by_point_measurement(start)
            else:
                if start:
                    sync_edges = self._loaded_pico_sweep_has_multiple_syncs()
                    if sync_edges > 1:
                        self.log.error(
                            'Cannot run this asset in Sweep mode with the PicoHarp: it '
                            'contains {0} sync edges, which would be accumulated into one '
                            'indistinguishable histogram. Select Point by point; each MW-on/'
                            'MW-off shot will then be acquired and extracted separately.'
                            ''.format(sync_edges))
                        self.sigMeasurementStatusUpdated.emit(False, False)
                        return
                self.sigToggleMeasurement.emit(start, stash_raw_data_tag)
        return

    @QtCore.Slot(bool)
    def toggle_pulsed_measurement_pause(self, pause):
        """

        @param pause:
        """
        if isinstance(pause, bool):
            self.sigToggleMeasurementPause.emit(pause)
        return

    @QtCore.Slot(bool, bool)
    def measurement_status_updated(self, is_running, is_paused):
        """

        @param is_running:
        @param is_paused:
        """
        if isinstance(is_running, bool) and isinstance(is_paused, bool):
            self.status_dict['measurement_running'] = is_running
            self.sigMeasurementStatusUpdated.emit(is_running, is_paused)
        return

    @QtCore.Slot(str)
    @QtCore.Slot(str, bool)
    def do_fit(self, fit_function, use_alternative_data=False):
        """

        @param str fit_function:
        @param bool use_alternative_data:
        """
        if isinstance(fit_function, str) and isinstance(use_alternative_data, bool):
            self.status_dict['fitting_busy'] = True
            self.sigDoFit.emit(fit_function, use_alternative_data)
        return

    @QtCore.Slot(str, np.ndarray, object, bool)
    def fit_updated(self, fit_name, fit_data, fit_result, use_alternative_data):
        """

        @return:
        """
        self.status_dict['fitting_busy'] = False
        self.sigFitUpdated.emit(fit_name, fit_data, fit_result, use_alternative_data)
        return

    def save_measurement_data(self, tag=None, with_error=True, save_laser_pulses=True, save_pulsed_measurement=True,
                              save_figure=True):
        """
        Prepare data to be saved and create a proper plot of the data.
        This is just handed over to the measurement logic.

        @param str tag: a filetag which will be included in the filename
        @param bool with_error: select whether errors should be saved/plotted
        @param bool save_laser_pulses: select whether extracted lasers should be saved
        @param bool save_pulsed_measurement: select whether final measurement should be saved
        @param bool save_figure: select whether png and pdf should be saved

        @return str: filepath where data were saved
        """
        self.pulsedmeasurementlogic().save_measurement_data(tag, with_error, save_laser_pulses, save_pulsed_measurement,
                                                            save_figure)
        return

    #######################################################################
    ###             Sequence generator properties                       ###
    #######################################################################
    @property
    def pulse_generator_constraints(self):
        return self.sequencegeneratorlogic().pulse_generator_constraints

    @property
    def pulse_generator_settings(self):
        return self.sequencegeneratorlogic().pulse_generator_settings

    @property
    def generation_parameters(self):
        return self.sequencegeneratorlogic().generation_parameters

    @property
    def analog_channels(self):
        return self.sequencegeneratorlogic().analog_channels

    @property
    def digital_channels(self):
        return self.sequencegeneratorlogic().digital_channels

    @property
    def saved_pulse_blocks(self):
        return self.sequencegeneratorlogic().saved_pulse_blocks

    @property
    def saved_pulse_block_ensembles(self):
        return self.sequencegeneratorlogic().saved_pulse_block_ensembles

    @property
    def saved_pulse_sequences(self):
        return self.sequencegeneratorlogic().saved_pulse_sequences

    @property
    def sampled_waveforms(self):
        return self.sequencegeneratorlogic().sampled_waveforms

    @property
    def sampled_sequences(self):
        return self.sequencegeneratorlogic().sampled_sequences

    @property
    def loaded_asset(self):
        return self.sequencegeneratorlogic().loaded_asset

    @property
    def generate_methods(self):
        return getattr(self.sequencegeneratorlogic(), 'generate_methods', dict())

    @property
    def generate_method_params(self):
        return getattr(self.sequencegeneratorlogic(), 'generate_method_params', dict())

    #######################################################################
    ###             Sequence generator methods                          ###
    #######################################################################
    @QtCore.Slot()
    def clear_pulse_generator(self):
        still_busy = self.status_dict['sampling_ensemble_busy'] or self.status_dict[
            'sampling_sequence_busy'] or self.status_dict['loading_busy'] or self.status_dict[
                                   'sampload_busy']
        if still_busy:
            self.log.error('Can not clear pulse generator. Sampling/Loading still in progress.')
        elif self.status_dict['measurement_running']:
            self.log.error('Can not clear pulse generator. Measurement is still running.')
        else:
            if self.status_dict['pulser_running']:
                self.log.warning('Can not clear pulse generator while it is still running. '
                                 'Turned off.')
                self.pulsedmeasurementlogic().pulse_generator_off()
            self.sigClearPulseGenerator.emit()
        return

    @QtCore.Slot(str)
    @QtCore.Slot(str, bool)
    def sample_ensemble(self, ensemble_name, with_load=False):
        already_busy = self.status_dict['sampling_ensemble_busy'] or self.status_dict[
            'sampling_sequence_busy'] or self.sequencegeneratorlogic().module_state() == 'locked'
        if already_busy:
            self.log.error('Sampling of a different asset already in progress.\n'
                           'PulseBlockEnsemble "{0}" not sampled!'.format(ensemble_name))
        else:
            if with_load:
                self.status_dict['sampload_busy'] = True
            self.status_dict['sampling_ensemble_busy'] = True
            self.sigSampleBlockEnsemble.emit(ensemble_name)
        return

    @QtCore.Slot(object)
    def sample_ensemble_finished(self, ensemble):
        self.status_dict['sampling_ensemble_busy'] = False
        self.sigSampleEnsembleComplete.emit(ensemble)
        if self.status_dict['sampload_busy'] and not self.status_dict['sampling_sequence_busy']:
            if ensemble is None:
                self.status_dict['sampload_busy'] = False
                self.sigLoadedAssetUpdated.emit(*self.loaded_asset)
            else:
                self.load_ensemble(ensemble.name)
        return

    @QtCore.Slot(str)
    @QtCore.Slot(str, bool)
    def sample_sequence(self, sequence_name, with_load=False):
        already_busy = self.status_dict['sampling_ensemble_busy'] or self.status_dict[
            'sampling_sequence_busy'] or self.sequencegeneratorlogic().module_state() == 'locked'
        if already_busy:
            self.log.error('Sampling of a different asset already in progress.\n'
                           'PulseSequence "{0}" not sampled!'.format(sequence_name))
        else:
            if with_load:
                self.status_dict['sampload_busy'] = True
            self.status_dict['sampling_sequence_busy'] = True
            self.sigSampleSequence.emit(sequence_name)
        return

    @QtCore.Slot(object)
    def sample_sequence_finished(self, sequence):
        self.status_dict['sampling_sequence_busy'] = False
        self.sigSampleSequenceComplete.emit(sequence)
        if self.status_dict['sampload_busy']:
            if sequence is None:
                self.status_dict['sampload_busy'] = False
                self.sigLoadedAssetUpdated.emit(*self.loaded_asset)
            else:
                self.load_sequence(sequence.name)
        return

    @QtCore.Slot(str)
    def load_ensemble(self, ensemble_name):
        if self.status_dict['loading_busy']:
            self.log.error('Loading of a different asset already in progress.\n'
                           'PulseBlockEnsemble "{0}" not loaded!'.format(ensemble_name))
            self.loaded_asset_updated(*self.loaded_asset)
        elif self.status_dict['measurement_running']:
            self.log.error('Loading of ensemble not possible while measurement is running.\n'
                           'PulseBlockEnsemble "{0}" not loaded!'.format(ensemble_name))
            self.loaded_asset_updated(*self.loaded_asset)
        else:
            self.status_dict['loading_busy'] = True
            if self.status_dict['pulser_running']:
                self.log.warning('Can not load new asset into pulse generator while it is still '
                                 'running. Turned off.')
                self.pulsedmeasurementlogic().pulse_generator_off()
            self.sigLoadBlockEnsemble.emit(ensemble_name)
        return

    @QtCore.Slot(str)
    def load_sequence(self, sequence_name):
        if self.status_dict['loading_busy']:
            self.log.error('Loading of a different asset already in progress.\n'
                           'PulseSequence "{0}" not loaded!'.format(sequence_name))
            self.loaded_asset_updated(*self.loaded_asset)
        elif self.status_dict['measurement_running']:
            self.log.error('Loading of sequence not possible while measurement is running.\n'
                           'PulseSequence "{0}" not loaded!'.format(sequence_name))
            self.loaded_asset_updated(*self.loaded_asset)
        else:
            self.status_dict['loading_busy'] = True
            if self.status_dict['pulser_running']:
                self.log.warning('Can not load new asset into pulse generator while it is still '
                                 'running. Turned off.')
                self.pulsedmeasurementlogic().pulse_generator_off()
            self.sigLoadSequence.emit(sequence_name)
        return

    @QtCore.Slot(str, str)
    def loaded_asset_updated(self, asset_name, asset_type):
        """

        @param asset_name:
        @param asset_type:
        @return:
        """
        self.status_dict['sampload_busy'] = False
        self.status_dict['loading_busy'] = False
        self.sigLoadedAssetUpdated.emit(asset_name, asset_type)
        # Temporary one-histogram assets are an internal point-by-point detail.
        # Do not let their deliberately non-alternating, one-laser metadata
        # replace the source sweep settings or hide the MW-on/MW-off traces in
        # the GUI while acquisition is running.
        if (self._pbp_running and asset_type == 'PulseBlockEnsemble' and
                re.match(r'^.+_pt\d+(?:_v[01])?$', asset_name or '')):
            return
        # Transfer sequence information from PulseBlockEnsemble or PulseSequence to
        # PulsedMeasurementLogic to be able to invoke measurement settings from them
        if not asset_type:
            # If no asset loaded or asset type unknown, clear sequence_information dict

            object_instance = None
        elif asset_type == 'PulseBlockEnsemble':
            object_instance = self.saved_pulse_block_ensembles.get(asset_name)
        elif asset_type == 'PulseSequence':
            object_instance = self.saved_pulse_sequences.get(asset_name)
        else:
            object_instance = None

        if object_instance is None:
            self.pulsedmeasurementlogic().sampling_information = dict()
            self.pulsedmeasurementlogic().measurement_information = dict()
        else:
            self.pulsedmeasurementlogic().sampling_information = object_instance.sampling_information
            self.pulsedmeasurementlogic().measurement_information = object_instance.measurement_information
        return

    @QtCore.Slot(object)
    def save_pulse_block(self, block_instance):
        """

        @param block_instance:
        @return:
        """
        self.sigSavePulseBlock.emit(block_instance)
        return

    @QtCore.Slot(object)
    def save_block_ensemble(self, ensemble_instance):
        """


        @param ensemble_instance:
        @return:
        """
        self.sigSaveBlockEnsemble.emit(ensemble_instance)
        return

    @QtCore.Slot(object)
    def save_sequence(self, sequence_instance):
        """

        @param sequence_instance:
        @return:
        """
        self.sigSaveSequence.emit(sequence_instance)
        return

    @QtCore.Slot(str)
    def delete_pulse_block(self, block_name):
        """

        @param block_name:
        @return:
        """
        self.sigDeletePulseBlock.emit(block_name)
        return

    @QtCore.Slot()
    def delete_all_pulse_blocks(self):
        """
        Helper method to delete all pulse blocks at once.
        """
        to_delete = tuple(self.saved_pulse_blocks)
        for block_name in to_delete:
            self.sigDeletePulseBlock.emit(block_name)
        return

    @QtCore.Slot(str)
    def delete_block_ensemble(self, ensemble_name):
        """

        @param ensemble_name:
        @return:
        """
        if self.status_dict['pulser_running'] and self.loaded_asset[0] == ensemble_name and self.loaded_asset[1] == 'PulseBlockEnsemble':
            self.log.error('Can not delete PulseBlockEnsemble "{0}" since the corresponding '
                           'waveform(s) is(are) currently loaded and running.'
                           ''.format(ensemble_name))
        else:
            self.sigDeleteBlockEnsemble.emit(ensemble_name)
        return

    @QtCore.Slot()
    def delete_all_block_ensembles(self):
        """
        Helper method to delete all pulse block ensembles at once.
        """
        if self.status_dict['pulser_running'] or self.status_dict['measurement_running']:
            self.log.error('Can not delete all PulseBlockEnsembles. Pulse generator is currently '
                           'running or measurement is in progress.')
        else:
            to_delete = tuple(self.saved_pulse_block_ensembles)
            for ensemble_name in to_delete:
                self.sigDeleteBlockEnsemble.emit(ensemble_name)
        return

    @QtCore.Slot(str)
    def delete_sequence(self, sequence_name):
        """

        @param sequence_name:
        @return:
        """
        if self.status_dict['pulser_running'] and self.loaded_asset[0] == sequence_name and self.loaded_asset[1] == 'PulseSequence':
            self.log.error('Can not delete PulseSequence "{0}" since the corresponding sequence is '
                           'currently loaded and running.'.format(sequence_name))
        else:
            self.sigDeleteSequence.emit(sequence_name)
        return

    @QtCore.Slot()
    def delete_all_pulse_sequences(self):
        """
        Helper method to delete all pulse sequences at once.
        """
        if self.status_dict['pulser_running'] or self.status_dict['measurement_running']:
            self.log.error('Can not delete all PulseSequences. Pulse generator is currently '
                           'running or measurement is in progress.')
        else:
            to_delete = tuple(self.saved_pulse_sequences)
            for sequence_name in to_delete:
                self.sigDeleteSequence.emit(sequence_name)
        return

    @QtCore.Slot(dict)
    def set_pulse_generator_settings(self, settings_dict=None, **kwargs):
        """
        Either accept a settings dictionary as positional argument or keyword arguments.
        If both are present both are being used by updating the settings_dict with kwargs.
        The keyword arguments take precedence over the items in settings_dict if there are
        conflicting names.

        @param settings_dict:
        @param kwargs:
        @return:
        """
        if not isinstance(settings_dict, dict):
            settings_dict = kwargs
        else:
            settings_dict.update(kwargs)
        self.sigGeneratorSettingsChanged.emit(settings_dict)
        return

    @QtCore.Slot(dict)
    def set_generation_parameters(self, settings_dict=None, **kwargs):
        """
        Either accept a settings dictionary as positional argument or keyword arguments.
        If both are present both are being used by updating the settings_dict with kwargs.
        The keyword arguments take precedence over the items in settings_dict if there are
        conflicting names.

        @param settings_dict:
        @param kwargs:
        @return:
        """
        if not isinstance(settings_dict, dict):
            settings_dict = kwargs
        else:
            settings_dict.update(kwargs)

        # Force empty gate channel if fast counter is not gated
        if 'gate_channel' in settings_dict and not self.fast_counter_settings.get('is_gated'):
            settings_dict['gate_channel'] = ''
        self.sigSamplingSettingsChanged.emit(settings_dict)
        return

    @QtCore.Slot(str)
    @QtCore.Slot(str, dict)
    @QtCore.Slot(str, dict, bool)
    def generate_predefined_sequence(self, generator_method_name, kwarg_dict=None, sample_and_load=False):
        """

        @param generator_method_name:
        @param kwarg_dict:
        @param sample_and_load:
        @return:
        """
        if kwarg_dict is None:
            kwarg_dict = dict()
        elif not isinstance(kwarg_dict, dict):
            # Also accept mapping proxies (for example an RPyC netref used by
            # the live hardware diagnostic client).
            try:
                kwarg_dict = dict(kwarg_dict)
            except (TypeError, ValueError):
                kwarg_dict = dict()
        self.status_dict['predefined_generation_busy'] = True
        if sample_and_load:
            self.status_dict['sampload_busy'] = True
        self.sigGeneratePredefinedSequence.emit(generator_method_name, kwarg_dict)
        return

    def prepare_point_by_point_rabi_test(self, name='rabi_live_test',
                                         tau_start=20e-9, tau_step=10e-9,
                                         num_of_points=5):
        """Remote-diagnostic helper using scalar arguments only.

        RPyC mapping proxies cannot be passed through PyQt5 ``dict`` signals in
        the Python 3.6 stack used by this setup. Convert every value locally and
        use the normal predefined-generation path.
        """
        parameters = {
            'name': str(name),
            'tau_start': float(tau_start),
            'tau_step': float(tau_step),
            'num_of_points': int(num_of_points)
        }
        self.generate_predefined_sequence('rabi', parameters, True)
        return parameters

    @QtCore.Slot(object, bool)
    def predefined_sequence_generated(self, asset_name, is_sequence):
        self.status_dict['predefined_generation_busy'] = False
        if asset_name is None:
            self.status_dict['sampload_busy'] = False
        self.sigPredefinedSequenceGenerated.emit(asset_name, is_sequence)
        if self.status_dict['sampload_busy']:
            if is_sequence:
                self.sample_sequence(asset_name, True)
            else:
                self.sample_ensemble(asset_name, True)
        return

    def get_ensemble_info(self, ensemble):
        """
        This helper method is just there for backwards compatibility. Essentially it will call the
        method "analyze_block_ensemble".

        Will return information like length in seconds and bins (with currently set sampling rate)
        as well as number of laser pulses (with currently selected laser/gate channel)

        @param PulseBlockEnsemble ensemble: The PulseBlockEnsemble instance to analyze
        @return (float, int, int): length in seconds, length in bins, number of laser/gate pulses
        """
        return self.sequencegeneratorlogic().get_ensemble_info(ensemble=ensemble)

    def get_sequence_info(self, sequence):
        """
        This helper method will analyze a PulseSequence and return information like length in
        seconds and bins (with currently set sampling rate), number of laser pulses (with currently
        selected laser/gate channel)

        @param PulseSequence sequence: The PulseSequence instance to analyze
        @return (float, int, int): length in seconds, length in bins, number of laser/gate pulses
        """
        return self.sequencegeneratorlogic().get_sequence_info(sequence=sequence)

    def analyze_block_ensemble(self, ensemble):
        """
        This helper method runs through each element of a PulseBlockEnsemble object and extracts
        important information about the Waveform that can be created out of this object.
        Especially the discretization due to the set self.sample_rate is taken into account.
        The positions in time (as integer time bins) of the PulseBlockElement transitions are
        determined here (all the "rounding-to-best-match-value").
        Additional information like the total number of samples, total number of PulseBlockElements
        and the timebins for digital channel low-to-high transitions get returned as well.

        This method assumes that sanity checking has been already performed on the
        PulseBlockEnsemble (via _sampling_ensemble_sanity_check). Meaning it assumes that all
        PulseBlocks are actually present in saved blocks and the channel activation matches the
        current pulse settings.

        @param ensemble: A PulseBlockEnsemble object (see logic.pulse_objects.py)
        @return: number_of_samples (int): The total number of samples in a Waveform provided the
                                              current sample_rate and PulseBlockEnsemble object.
                 total_elements (int): The total number of PulseBlockElements (incl. repetitions) in
                                       the provided PulseBlockEnsemble.
                 elements_length_bins (1D numpy.ndarray[int]): Array of number of timebins for each
                                                               PulseBlockElement in chronological
                                                               order (incl. repetitions).
                 digital_rising_bins (dict): Dictionary with keys being the digital channel
                                             descriptor string and items being arrays of
                                             chronological low-to-high transition positions
                                             (in timebins; incl. repetitions) for each digital
                                             channel.
        """
        return self.sequencegeneratorlogic().analyze_block_ensemble(ensemble=ensemble)

    def analyze_sequence(self, sequence):
        """
        This helper method runs through each step of a PulseSequence object and extracts
        important information about the Sequence that can be created out of this object.
        Especially the discretization due to the set self.sample_rate is taken into account.
        The positions in time (as integer time bins) of the PulseBlockElement transitions are
        determined here (all the "rounding-to-best-match-value").
        Additional information like the total number of samples, total number of PulseBlockElements
        and the timebins for digital channel low-to-high transitions get returned as well.

        This method assumes that sanity checking has been already performed on the
        PulseSequence (via _sampling_ensemble_sanity_check). Meaning it assumes that all
        PulseBlocks are actually present in saved blocks and the channel activation matches the
        current pulse settings.

        @param sequence: A PulseSequence object (see logic.pulse_objects.py)
        @return: number_of_samples (int): The total number of samples in a Waveform provided the
                                              current sample_rate and PulseBlockEnsemble object.
                 total_elements (int): The total number of PulseBlockElements (incl. repetitions) in
                                       the provided PulseBlockEnsemble.
                 elements_length_bins (1D numpy.ndarray[int]): Array of number of timebins for each
                                                               PulseBlockElement in chronological
                                                               order (incl. repetitions).
                 digital_rising_bins (dict): Dictionary with keys being the digital channel
                                             descriptor string and items being arrays of
                                             chronological low-to-high transition positions
                                             (in timebins; incl. repetitions) for each digital
                                             channel.
        """
        return self.sequencegeneratorlogic().analyze_sequence(sequence=sequence)

    #######################################################################
    ###             Helper  methods                                     ###
    #######################################################################
    # def _get_asset_parameters(self, asset_obj):
    #     """
    #
    #     @param asset_obj:
    #     @return:
    #     """
    #     if type(asset_obj).__name__ == 'PulseSequence':
    #         self.log.warning('Calculation of measurement sequence parameters not implemented yet '
    #                          'for PulseSequence objects.')
    #         return {'err_code': -1}
    #     # Create return dictionary
    #     return_params = {'err_code': 0}
    #
    #     # Get activation config and name
    #     if asset_obj.activation_config is None:
    #         return_params['activation_config'] = self._generator_logic.activation_config
    #         self.log.warning('No activation config specified in asset "{0}" metadata. Choosing '
    #                          'currently set activation config "{1}" from sequence_generator_logic.'
    #                          ''.format(asset_obj.name, return_params['activation_config']))
    #     else:
    #         return_params['activation_config'] = asset_obj.activation_config
    #     config_name = None
    #     avail_configs = self._measurement_logic.get_pulser_constraints().activation_config
    #     for config in avail_configs:
    #         if return_params['activation_config'] == avail_configs[config]:
    #             config_name = config
    #             break
    #     if config_name is None:
    #         self.log.error('Activation config {0} is not part of the allowed activation '
    #                        'configs in the pulse generator hardware.'
    #                        ''.format(return_params['activation_config']))
    #         return_params['err_code'] = -1
    #         return return_params
    #     else:
    #         return_params['config_name'] = config_name
    #
    #     # Get analogue voltages
    #     if asset_obj.amplitude_dict is None:
    #         return_params['amplitude_dict'] = self._generator_logic.amplitude_dict
    #         self.log.warning('No amplitude dictionary specified in asset "{0}" metadata. Choosing '
    #                          'currently set amplitude dict "{1}" from sequence_generator_logic.'
    #                          ''.format(asset_obj.name, return_params['amplitude_dict']))
    #     else:
    #         return_params['amplitude_dict'] = asset_obj.amplitude_dict
    #
    #     # Get sample rate
    #     if asset_obj.sample_rate is None:
    #         return_params['sample_rate'] = self._generator_logic.sample_rate
    #         self.log.warning('No sample rate specified in asset "{0}" metadata. Choosing '
    #                          'currently set sample rate "{1:.2e}" from sequence_generator_logic.'
    #                          ''.format(asset_obj.name, return_params['sample_rate']))
    #     else:
    #         return_params['sample_rate'] = asset_obj.sample_rate
    #
    #     # Get sequence length
    #     return_params['sequence_length'] = asset_obj.length_s
    #     return_params['sequence_length_bins'] = asset_obj.length_s*self._generator_logic.sample_rate
    #
    #     # Get number of laser pulses and max laser length
    #     if asset_obj.laser_channel is None:
    #         laser_chnl = self._generator_logic.laser_channel
    #         self.log.warning('No laser channel specified in asset "{0}" metadata. Choosing '
    #                          'currently set laser channel "{1}" from sequence_generator_logic.'
    #                          ''.format(asset_obj.name, laser_chnl))
    #     else:
    #         laser_chnl = asset_obj.laser_channel
    #     num_of_lasers = 0
    #     max_laser_length = 0.0
    #     tmp_laser_on = False
    #     tmp_laser_length = 0.0
    #     for block, reps in asset_obj.block_list:
    #         tmp_lasers_num = 0
    #         for element in block.element_list:
    #             if 'd_ch' in laser_chnl:
    #                 d_channels = [ch for ch in return_params['activation_config'] if 'd_ch' in ch]
    #                 chnl_index = d_channels.index(laser_chnl)
    #                 if not tmp_laser_on and element.digital_high[chnl_index]:
    #                     tmp_laser_on = True
    #                     tmp_lasers_num += 1
    #                 elif not element.digital_high[chnl_index]:
    #                     tmp_laser_on = False
    #                 if tmp_laser_on:
    #                     if element.increment_s > 1.0e-15:
    #                         tmp_laser_length += (element.init_length_s + reps * element.increment_s)
    #                     else:
    #                         tmp_laser_length += element.init_length_s
    #                     if tmp_laser_length > max_laser_length:
    #                         max_laser_length = tmp_laser_length
    #                 else:
    #                     tmp_laser_length = 0.0
    #             else:
    #                 self.log.error('Invoke measurement settings from a PulseBlockEnsemble with '
    #                                'analogue laser channel is not implemented yet.')
    #                 return_params['err_code'] = -1
    #                 return
    #         num_of_lasers += (tmp_lasers_num * (reps + 1))
    #     return_params['num_of_lasers'] = num_of_lasers
    #     return_params['max_laser_length'] = max_laser_length
    #
    #     # Get laser ignore list
    #     if asset_obj.laser_ignore_list is None:
    #         return_params['laser_ignore_list'] = []
    #         self.log.warning('No laser ignore list specified in asset "{0}" metadata. '
    #                          'Assuming that no lasers should be ignored.'.format(asset_obj.name))
    #     else:
    #         return_params['laser_ignore_list'] = asset_obj.laser_ignore_list
    #
    #     # Get alternating
    #     if asset_obj.alternating is None:
    #         return_params['is_alternating'] = self._measurement_logic.alternating
    #         self.log.warning('No alternating specified in asset "{0}" metadata. Choosing '
    #                          'currently set state "{1}" from pulsed_measurement_logic.'
    #                          ''.format(asset_obj.name, return_params['is_alternating']))
    #     else:
    #         return_params['is_alternating'] = asset_obj.alternating
    #
    #     # Get controlled variable values
    #     if len(asset_obj.controlled_vals_array) < 1:
    #         ana_lasers = num_of_lasers - len(return_params['laser_ignore_list'])
    #         controlled_vals_array = np.arange(1, ana_lasers + 1)
    #         self.log.warning('No measurement ticks specified in asset "{0}" metadata. Choosing '
    #                          'laser indices instead.'.format(asset_obj.name))
    #         if return_params['is_alternating']:
    #             controlled_vals_array = controlled_vals_array[0:ana_lasers//2]
    #     else:
    #         controlled_vals_array = asset_obj.controlled_vals_array
    #     return_params['controlled_vals_arr'] = controlled_vals_array
    #
    #     # return all parameters
    #     return return_params
