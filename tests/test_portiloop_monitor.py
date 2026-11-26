# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Quick monitor launch and one-second oscillation updates."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

import portiloop_setup as setup
from tmda_pav.config.montage import CONSOLE_MONTAGE_ENV, DEFAULT_FILTER_SETTINGS
from tmda_pav.recording.band_power import spectral_background


class PortiloopMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_worker_measures_one_second_only_and_excludes_non_eeg(self):
        times = np.arange(1000) / 250
        data = np.column_stack([np.sin(2 * np.pi * 10 * times) * 10,
                                np.sin(2 * np.pi * 20 * times) * 40])
        data[times < 2, 0] *= 100
        def calculate(mask):
            return setup.process_signal_snapshot(
                data[mask], times[mask], 250, ["Fz", "EOG"], ["eeg", "eog"], [], [],
                False, DEFAULT_FILTER_SETTINGS, False, oscillation_end=3,
            )["oscillations"]
        names, result = calculate(np.ones(len(times), dtype=bool))
        self.assertEqual(names, ["Fz"])
        self.assertEqual(result["window_start_lsl"], 2.)
        self.assertTrue(result["valid"])
        self.assertAlmostEqual(result["rms_uV"][0][2], 10 / np.sqrt(2), places=2)
        _, gap = calculate(~((times > 2.3) & (times < 2.5)))
        self.assertFalse(gap["valid"])
        self.assertTrue(np.isnan(gap["rms_uV"]).all())

    def test_quick_window_has_no_session_writes_or_guided_checks(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(setup, "LSLReceiver"):
            window = setup.PortiloopSetupWindow(directory, "", "", "", "test", quick=True,
                                               console_settings=os.path.join(directory, "settings.json"))
            try:
                self.assertIsNone(window.session_dir)
                self.assertFalse(window.check_buttons)
                self.assertTrue(window.start_recording_button.isHidden())
                self.assertEqual(window.signal_tabs.tabText(2), "Oscillations")
                window.notch_var.set("50")
                window._apply_filter_values()
                self.assertEqual(window.filter_settings["notch_hz"], 50.)
                self.assertEqual(list(Path(directory).iterdir()), [])
                panel = window.oscillations
                self.assertEqual(panel.channel.itemText(0), "All electrodes")
                self.assertGreaterEqual(panel.channel.minimumWidth(), 175)
                value = {"window_end_lsl": 10., "rms_uV": [[1., 2., 3., 4., 5.]],
                         "reason": "", "sfreq_hz": 250.}
                panel.append(["Fz"], value)
                panel.append(["Fz"], {**value, "window_end_lsl": 12.})
                np.testing.assert_allclose(panel.lines[2].get_ydata(), [3, np.nan, 3], equal_nan=True)
                window.separate_spectra.setChecked(True)
                panel.append(["Fz", "A longer electrode label", "virtual"], {
                    **value, "rms_uV": [[1., 2., 3., 4., 5.]] * 3,
                    "periodic_rms_uV": [[.1, .2, .3, .4, .5], [.3, .4, .5, .6, .7], [10.] * 5],
                    "aperiodic_rms_uV": [[.5, .4, .3, .2, .1]] * 3,
                }, physical_names=["Fz", "A longer electrode label"])
                self.assertEqual(len(panel.panels), 2)
                self.assertEqual(panel.channel.currentText(), "All electrodes")
                np.testing.assert_allclose(panel.lines[2].get_ydata(), [.4])
                self.assertIn("Unmapped: A longer electrode label", panel.topography.status.text())
                self.assertNotIn("virtual", panel.topography.status.text())
                panel.channel.setCurrentIndex(2)
                self.assertEqual(len(panel.panels), 2)
                self.assertEqual(panel.panels[0][0].get_title(), "A longer electrode label\nPeriodic excess")
            finally:
                window.close()

    def test_sparse_topography_uses_standard_positions_without_extrapolation(self):
        from tmda_pav.setup.scalp_map import scalp_grid, standard_positions
        from tmda_pav.setup.oscillation_panel import mean_band_amplitudes

        positions = standard_positions()
        self.assertGreater(positions["fz"][1], positions["pz"][1])
        self.assertLess(positions["fc1"][0], positions["fc2"][0])
        points = np.array([positions[name] for name in ("pz", "fc1", "fc2")])
        center = points.mean(axis=0)
        grid = scalp_grid(points, [2, 3, 4], [center[0], -1.], [center[1], 0.])
        np.testing.assert_allclose(grid, [3, np.nan], equal_nan=True)
        self.assertIsNone(scalp_grid(points[:2], [2, 3], [0], [0]))
        values = np.array([[[1., np.nan], [3., np.nan]], [[np.nan, np.nan], [5., np.nan]]])
        np.testing.assert_allclose(mean_band_amplitudes(values), [[2., np.nan], [5., np.nan]], equal_nan=True)

    def test_background_fit_recovers_known_floor_and_keeps_alpha_excess(self):
        frequencies = np.arange(61.)
        floor = 4 / np.maximum(1, frequencies) ** 1.5
        power = floor + np.exp(-.5 * ((frequencies - 10) / .6) ** 2) * 3
        background, excess = spectral_background(frequencies, np.column_stack([power, np.zeros(len(power))]))
        np.testing.assert_allclose(background[1:56, 0], floor[1:56], rtol=.03)
        self.assertAlmostEqual(excess[10, 0], 3., places=2)
        self.assertTrue(np.isnan(background[:, 1]).all())

    def test_split_worker_returns_both_views(self):
        times = np.arange(250 * 6) / 250
        data = np.random.default_rng(4).normal(size=(len(times), 1))
        result = setup.process_signal_snapshot(
            data, times, 250, ["Fz"], ["eeg"], [], [], False,
            DEFAULT_FILTER_SETTINGS, True, oscillation_end=5, separate_spectra=True,
        )
        self.assertIn("background", result["psd"])
        self.assertIn("excess", result["psd"])
        self.assertTrue(np.isfinite(result["oscillations"][1]["periodic_rms_uV"]).all())

    def test_monitor_montage_editor_updates_shared_file(self):
        from tmda_pav.config.montage import CHANNEL_NAMES, CHANNEL_TYPES

        with tempfile.TemporaryDirectory() as directory, patch.object(setup, "LSLReceiver"):
            path = Path(directory, "settings.json")
            path.write_text(json.dumps({"data_dir": "keep"}))
            window = setup.PortiloopSetupWindow(directory, "", "", "", "test", quick=True, console_settings=path)
            try:
                with patch.object(setup, "MontageEditor") as editor:
                    editor.return_value.exec.return_value = setup.QDialog.DialogCode.Accepted
                    editor.return_value.mapping = {"channel_names": CHANNEL_NAMES[::-1], "channel_types": CHANNEL_TYPES[::-1]}
                    window._edit_console_montage()
                self.assertEqual(window.channel_names, CHANNEL_NAMES[::-1])
                self.assertEqual(json.loads(path.read_text())["data_dir"], "keep")
                self.assertEqual(json.loads(path.read_text())["eeg_montage"]["channel_names"], CHANNEL_NAMES[::-1])
            finally:
                window.close()

    def test_cli_quick_mode_does_not_prompt_for_ids(self):
        with patch.object(setup.sys, "argv", ["portiloop_setup.py", "--quick"]), patch.object(
            setup, "prompt_session_ids", side_effect=AssertionError("ID dialog must not open")
        ), patch.object(setup, "PortiloopSetupWindow") as window, patch.object(QApplication, "exec", return_value=0):
            with self.assertRaises(SystemExit) as exit_status:
                setup.main()
            self.assertEqual(exit_status.exception.code, 0)
            self.assertTrue(window.call_args.kwargs["quick"])

    def test_console_header_button_launches_without_ids(self):
        import experiment_console as console

        with tempfile.TemporaryDirectory() as directory, patch.object(
            console, "CONSOLE_SETTINGS_PATH", os.path.join(directory, "console.json")
        ), patch.object(console.ExperimentConsole, "_load_database_setting", return_value=directory), patch.object(
            console.ExperimentConsole, "_load_shared_setting", return_value=directory
        ), patch.object(console.ExperimentConsole, "_refresh_audio_devices"), patch.object(
            console.subprocess, "Popen"
        ) as launch:
            launch.return_value.poll.return_value = 0
            window = console.ExperimentConsole()
            try:
                self.assertFalse(window.setup_report_warning.isChecked())
                with patch.object(window, "_selected_ids", return_value=("", "", "")):
                    window.eeg_monitor_button.click()
                command = launch.call_args.args[0]
                self.assertIn("--quick", command)
                self.assertNotIn("--subject-id", command)
                self.assertEqual(len(json.loads(launch.call_args.kwargs["env"][CONSOLE_MONTAGE_ENV])["channel_names"]), 8)
                from tmda_pav.config.console_settings import update_console_settings
                from tmda_pav.config.montage import CHANNEL_NAMES, CHANNEL_TYPES
                mapping = {"channel_names": CHANNEL_NAMES[::-1], "channel_types": CHANNEL_TYPES[::-1]}
                update_console_settings(console.CONSOLE_SETTINGS_PATH, eeg_montage=mapping)
                window._poll_processes()
                self.assertEqual(window.console_montage, mapping)
            finally:
                window.close()
