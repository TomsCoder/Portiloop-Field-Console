# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Audio routing, isolation and responsive test-button behavior; no real playback."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tmda_pav.audio.output_test import make_output_test_waveform, play_output_test


class OutputPlaybackTests(unittest.TestCase):
    def test_tone_is_short_ramped_low_level_and_equal_in_both_channels(self):
        wave = make_output_test_waveform(48000, 2, 50)
        self.assertEqual(wave.shape, (28800, 2))
        self.assertEqual(wave.dtype, np.float32)
        np.testing.assert_array_equal(wave[:, 0], wave[:, 1])
        self.assertAlmostEqual(float(np.sqrt(np.mean(wave ** 2))), .02, places=7)
        np.testing.assert_array_equal(wave[[0, -1]], np.zeros((2, 2)))

    def test_sounddevice_uses_exact_device_index_and_owns_only_its_stream(self):
        import sounddevice as sd
        profiles = [{"name": "Speakers", "max_output_channels": 2, "default_samplerate": 48000},
                    {"name": "Headphones", "max_output_channels": 2, "default_samplerate": 44100}]
        with patch.object(sd, "query_devices", return_value=profiles), patch.object(sd, "OutputStream") as stream:
            play_output_test("Headphones", "sounddevice")
        self.assertEqual(stream.call_args.kwargs["device"], 1)
        self.assertEqual(stream.call_args.kwargs["samplerate"], 44100)
        stream.return_value.__enter__.return_value.write.assert_called_once()
        stream.return_value.__exit__.assert_called_once()

    def test_missing_or_ambiguous_outputs_never_fall_back(self):
        import sounddevice as sd
        device = {"name": "Headphones", "max_output_channels": 2, "default_samplerate": 48000}
        for profiles in ([], [device, device]):
            with patch.object(sd, "query_devices", return_value=profiles), patch.object(sd, "OutputStream") as stream:
                with self.assertRaisesRegex(ValueError, "missing or ambiguous"):
                    play_output_test("Headphones", "sounddevice")
                stream.assert_not_called()

    def test_ptb_matches_wasapi_endpoint_and_closes_even_on_error(self):
        device = dict(DeviceName="Headphones", DeviceIndex=7, NrOutputChannels=2, DefaultSampleRate=48000)
        audio = SimpleNamespace(get_devices=Mock(return_value=[device]), Stream=Mock())
        with patch.dict(sys.modules, {"psychtoolbox": SimpleNamespace(audio=audio)}), patch(
            "tmda_pav.audio.output_test.sys.platform", "win32"):
            play_output_test("Headphones", "ptb")
            audio.get_devices.assert_called_once_with(device_type=13)
            self.assertEqual(audio.Stream.call_args.kwargs["device_id"], 7)
            stream = audio.Stream.return_value
            stream.stop.assert_called_once_with(wait_for_end_playback=1, block_until_stopped=1)
            stream.close.assert_called_once()
            stream.reset_mock()
            stream.fill_buffer.side_effect = RuntimeError("Disconnected")
            with self.assertRaisesRegex(RuntimeError, "Disconnected"):
                play_output_test("Headphones", "ptb")
            stream.close.assert_called_once()


class OutputButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_button_is_async_uses_selected_backend_and_recovers_after_failure(self):
        import experiment_console as console
        with tempfile.TemporaryDirectory() as root, patch.object(console, "CONSOLE_SETTINGS_PATH", str(Path(root) / "settings.json")), patch.object(
            console.ExperimentConsole, "_load_database_setting", return_value=root), patch.object(
            console.ExperimentConsole, "_load_shared_setting", return_value=root), patch.object(
            console.ExperimentConsole, "_refresh_audio_devices"), patch.object(
            console.ExperimentConsole, "_apply_target_audio_gain"):
            window = console.ExperimentConsole()
            self.assertFalse(window.audio_test_button.isEnabled())
            window.audio_output_library = "ptb"
            window.audio_output_combo.addItem("Selected headphones", "Headphones")
            window.audio_output_combo.setCurrentIndex(0)
            self.assertTrue(window.audio_test_button.isEnabled())
            worker_thread = []
            release = threading.Event()
            def run(*args, **kwargs):
                worker_thread.append(threading.get_ident())
                release.wait(2)
                return subprocess.CompletedProcess(args[0], 0, "", "")
            with patch.object(console.subprocess, "run", side_effect=run) as runner:
                window.audio_test_button.click()
                self.assertTrue(window.audio_test_running)
                self.assertFalse(window.audio_test_button.isEnabled())
                self.app.processEvents()
                release.set()
                until = time.monotonic() + 5
                while window.audio_test_running and time.monotonic() < until:
                    QTest.qWait(10)
                self.assertFalse(window.audio_test_running)
                command = runner.call_args.args[0]
                self.assertEqual(command[command.index("--audio-device") + 1], "Headphones")
                self.assertEqual(command[command.index("--audio-library") + 1], "ptb")
                self.assertNotEqual(worker_thread[0], threading.get_ident())
                self.assertIn("Confirm you heard", window.status_label.text())
            with patch.object(console.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "Device disconnected")):
                window.audio_test_button.click()
                until = time.monotonic() + 5
                while window.audio_test_running and time.monotonic() < until:
                    QTest.qWait(10)
                self.assertIn("Device disconnected", window.status_label.text())
                self.assertTrue(window.audio_test_button.isEnabled())
            window.task_process = Mock()
            window.task_process.poll.return_value = None
            with patch.object(console.subprocess, "run") as runner:
                window._test_audio_output()
                runner.assert_not_called()
            window.task_process = None
            window.close()
