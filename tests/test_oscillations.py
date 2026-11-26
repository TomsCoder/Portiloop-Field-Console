# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Signal, persistence, and responsive-UI checks for the oscillation task."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from tmda_pav.analysis.oscillations import band_amplitude_window, eeg_signal_matrix, eeg_signal_names
from tmda_pav.recording.continuous import ContinuousLSLRecorder


class OscillationSignalTests(unittest.TestCase):
    def test_monitor_recordings_are_excluded_from_mmn_file_selection(self):
        import mne_analysis

        with tempfile.TemporaryDirectory() as root:
            paths = []
            for task in ("activemmn_001_2026-11-02", "oscillations_001_2026-11-02"):
                folder = Path(root) / task
                folder.mkdir()
                path = folder / "P01_S01_raw.fif"
                path.touch()
                paths.append(str(path))
            self.assertEqual(mne_analysis.find_all_fifs(search_dir=root), [paths[0]])
            self.assertEqual(mne_analysis.find_latest_fif(root), paths[0])

    def test_band_amplitudes_are_rms_microvolts_and_track_changed_amplitude(self):
        fs = 250.0
        timestamps = np.arange(0., 12., 1. / fs)
        data = np.column_stack([
            np.where(timestamps < 6., 10., 2.) * np.sin(2 * np.pi * 10 * timestamps),
            4. * np.sin(2 * np.pi * 20 * timestamps),
        ])
        early = band_amplitude_window(data, timestamps, fs, end_lsl=5.5, notch_hz=0.)
        late = band_amplitude_window(data, timestamps, fs, end_lsl=11.9, notch_hz=0.)
        self.assertTrue(early["valid"])
        self.assertAlmostEqual(early["rms_uV"][0][2], 10. / np.sqrt(2), delta=0.05)
        self.assertAlmostEqual(late["rms_uV"][0][2], 2. / np.sqrt(2), delta=0.05)
        self.assertAlmostEqual(late["rms_uV"][1][3], 4. / np.sqrt(2), delta=0.05)

    def test_gap_is_not_interpolated_into_a_clean_band_measurement(self):
        timestamps = np.arange(0., 7., 1. / 250.)
        keep = (timestamps < 3.) | (timestamps > 3.5)
        result = band_amplitude_window(
            np.zeros((keep.sum(), 2)), timestamps[keep], 250., end_lsl=6.9,
        )
        self.assertFalse(result["valid"])
        self.assertIn("gap", result["reason"])
        self.assertTrue(np.isnan(result["rms_uV"]).all())

    def test_calculated_eeg_channels_are_combined_before_spectral_analysis(self):
        montage = {
            "channel_names": ["Fz", "Cz", "EOG1"],
            "channel_types": ["eeg", "eeg", "eog"],
            "derived_channels": [
                {"name": "Cluster", "type": "eeg", "operation": "average", "inputs": ["Fz", "Cz"]},
                {"name": "Difference", "type": "eeg", "operation": "difference", "inputs": ["Fz", "Cz"]},
            ],
        }
        values = np.array([[2., -2., 100.], [4., -4., 100.]])
        signals = eeg_signal_matrix(values, montage)
        self.assertEqual(eeg_signal_names(montage), ["Fz", "Cz", "Cluster", "Difference"])
        np.testing.assert_allclose(signals[:, 2], 0.)
        np.testing.assert_allclose(signals[:, 3], [4., 8.])

    def test_notch_does_not_remove_alpha_and_unsupported_gamma_is_missing(self):
        fs = 100.
        times = np.arange(0., 7., 1. / fs)
        values = 5. * np.sin(2 * np.pi * 10. * times)
        result = band_amplitude_window(values[:, None], times, fs, end_lsl=6.9, notch_hz=50.)
        self.assertTrue(result["valid"])
        self.assertAlmostEqual(result["rms_uV"][0][2], 5. / np.sqrt(2), delta=0.05)
        self.assertTrue(np.isnan(result["rms_uV"][0][4]))

    def test_short_recorder_snapshot_excludes_prior_clock_segment(self):
        recorder = ContinuousLSLRecorder.__new__(ContinuousLSLRecorder)
        recorder.channel_count = 2
        recorder._data_lock = threading.Lock()
        recorder._data_chunks = [np.ones((10, 2)), np.full((10, 2), 2.), np.full((10, 2), 3.)]
        recorder._timestamp_chunks = [np.arange(100., 110.), np.arange(100., 110.), np.arange(110., 120.)]
        data, times = recorder.snapshot_interval(106., 113., first_chunk=1)
        np.testing.assert_allclose(times, np.arange(106., 114.))
        np.testing.assert_allclose(data[:4], 2.)
        np.testing.assert_allclose(data[4:], 3.)


if __name__ == "__main__":
    unittest.main()
