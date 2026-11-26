# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Task parameter round-trips, launch dispatch, and immutable sequence steps."""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tmda_pav.config.task_protocols import (
    TASK_PARAMETER_KEYS, default_task_protocol, load_task_protocol,
    save_task_protocol, validate_task_protocol,
)
from tmda_pav.config.sequencer import load_sequence_protocol, save_sequence_protocol
from tmda_pav.experiment.parameters import (
    freeze_launch_parameters, oddball_settings, parse_task_arguments,
    preserve_task_parameters, sl_settings,
)
from tmda_pav.experiment.tasks import TASKS, build_task_command


class TaskParameterTests(unittest.TestCase):
    def test_every_paradigm_has_valid_independent_defaults(self):
        for task in TASKS:
            if task.key == "setup":
                continue
            with self.subTest(task=task.key):
                self.assertTrue(task.parameter_kind)
                protocol = validate_task_protocol(task.key, default_task_protocol(task.key))
                self.assertTrue(protocol["name"])
                other = default_task_protocol(task.key)
                protocol["name"] = "Changed"
                self.assertNotEqual(other["name"], protocol["name"])

    def test_all_protocols_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            for key in TASK_PARAMETER_KEYS:
                with self.subTest(task=key):
                    original = validate_task_protocol(key, default_task_protocol(key))
                    path = save_task_protocol(key, os.path.join(root, key + ".json"), original)
                    self.assertEqual(load_task_protocol(key, path), original)

    def test_cross_field_validation_and_wrong_task_are_rejected(self):
        cases = [
            ("audio_latency", {"filter_low_hz": 50, "filter_high_hz": 20}),
            ("sl", {"stimulus_type": "wav", "stimulus_wav": ""}),
            ("active", {"response_start_sec": 2, "response_end_sec": 1}),
        ]
        for key, values in cases:
            with self.subTest(task=key):
                protocol = default_task_protocol(key)
                protocol["parameters"].update(values)
                with self.assertRaises(ValueError):
                    validate_task_protocol(key, protocol)
        with self.assertRaises(ValueError):
            validate_task_protocol("audio_latency", default_task_protocol("rest"))

    def test_explicit_cli_overrides_file_defaults(self):
        from tmda_pav.tasks.audio_latency import build_parser
        with tempfile.TemporaryDirectory() as root:
            protocol = default_task_protocol("audio_latency")
            protocol["parameters"].update(trials=20, trials_per_block=5, timeout_sec=8)
            path = save_task_protocol("audio_latency", os.path.join(root, "audio_latency.json"), protocol)
            args = parse_task_arguments(build_parser(root), "audio_latency", [
                "--parameter-file", path, "--timeout-sec", "3", "--laptop-id", "Laptop",
            ])
            self.assertEqual(args.trials, 20)
            self.assertEqual(args.trials_per_block, 5)
            self.assertEqual(args.timeout_sec, 3)
            self.assertEqual(args.task_protocol["parameters"]["timeout_sec"], 3)

    def test_other_task_parsers_apply_profile_values(self):
        from tmda_pav.tasks import audio_latency
        cases = [
            ("audio_latency", audio_latency, {"trials": 3, "stimulus_duration_sec": .3, "pulse_level_pct": .2}),
        ]
        with tempfile.TemporaryDirectory() as root:
            for key, module, values in cases:
                with self.subTest(task=key):
                    protocol = default_task_protocol(key)
                    protocol["parameters"].update(values)
                    path = save_task_protocol(key, os.path.join(root, key + ".json"), protocol)
                    args = parse_task_arguments(module.build_parser(root), key,
                                                ["--parameter-file", path, "--laptop-id", "Laptop"])
                    for field, value in values.items():
                        self.assertEqual(getattr(args, field), value)

    def test_preservation_and_launch_files_are_snapshots(self):
        with tempfile.TemporaryDirectory() as root:
            protocol = default_task_protocol("rest")
            protocol["parameters"]["duration_sec"] = 60
            preserve_task_parameters(root, "rest", protocol, resumed=False)
            frozen = freeze_launch_parameters("rest", protocol)
            try:
                protocol["parameters"]["duration_sec"] = 200
                self.assertEqual(load_task_protocol("rest", frozen)["parameters"]["duration_sec"], 60)
                restored = preserve_task_parameters(root, "rest", protocol, resumed=True)
                self.assertEqual(restored["parameters"]["duration_sec"], 60)
            finally:
                os.unlink(frozen)
            self.assertIsNone(preserve_task_parameters(os.path.join(root, "old"), "rest", protocol, resumed=True))

    def test_mmn_custom_stimulus_deviance_and_count_reach_engine(self):
        from tmda_pav.audio.multifeature import build_multifeature_waveform
        protocol = default_task_protocol("active")
        mmn = protocol["parameters"]["mmn"]
        mmn.update(sound_type="tones", trial_count=123, soa_ms=800, block_duration_sec=60)
        mmn["standard"]["pitch_hz"] = 300
        mmn["deviants"] = [{"id": "pitchup", "label": "Octave higher",
                            "features": {"pitch": {"semitones": 12}, "intensity": {"delta_db": -6}}}]
        settings = oddball_settings("active", protocol)
        self.assertEqual(settings["DEVIANT_TYPES"], ["pitchup"])
        self.assertEqual(settings["TRIAL_COUNT"], 123)
        self.assertAlmostEqual(settings["DURATION_SEC"], 123 * .8)
        waves = [build_multifeature_waveform(settings["MMN_PROTOCOL"], stimulus,
                 sample_rate=16000, rng=np.random.default_rng(0), calibrated_amplitude=.1)
                 for stimulus in ("standard", "pitchup")]
        peaks = [np.fft.rfftfreq(len(wave), 1 / 16000)[np.argmax(abs(np.fft.rfft(wave)))] for wave in waves]
        self.assertEqual(peaks, [300, 600])
        self.assertAlmostEqual(np.sqrt(np.mean(waves[1] ** 2)) / np.sqrt(np.mean(waves[0] ** 2)), 10 ** (-6 / 20), places=3)

    def test_sl_generation_uses_selected_sound(self):
        from tmda_pav.audio.generation import generate_sound
        protocol = default_task_protocol("sl")
        protocol["parameters"].update(stimulus_type="tone", frequency_hz=500, duration_sec=.4)
        settings = sl_settings(protocol)
        wave = generate_sound(settings["SL_STIMULUS_SPEC"], sample_rate=16000,
                              rng=np.random.default_rng(0), amplitude=.1)
        self.assertEqual(len(wave), 6400)
        self.assertEqual(np.fft.rfftfreq(len(wave), 1 / 16000)[np.argmax(abs(np.fft.rfft(wave)))], 500)

    def test_generic_parameter_file_is_in_every_task_command(self):
        for task in TASKS:
            if not task.parameter_kind:
                continue
            command = build_task_command(task, python_executable="python", script_dir="/scripts",
                database_dir="/data", environment_id="Lab", subject_id="P01", session_id="S01",
                parameter_file="/frozen.json")
            self.assertEqual(command[command.index("--parameter-file") + 1], "/frozen.json")


class SequenceParameterTests(unittest.TestCase):
    def test_steps_keep_distinct_snapshots_after_source_changed_or_removed(self):
        with tempfile.TemporaryDirectory() as root:
            first = default_task_protocol("rest")
            second = deepcopy(first)
            second["parameters"]["duration_sec"] = 90
            preset = save_task_protocol("rest", os.path.join(root, "rest.json"), first)
            sequence_path = save_sequence_protocol(os.path.join(root, "sequence.json"), {
                "name": "Two settings", "steps": [
                    {"task_key": "rest", "suffix": "pre", "parameter_file": preset},
                    {"task_key": "rest", "suffix": "post", "parameters": second},
                ],
            })
            os.unlink(preset)
            steps = load_sequence_protocol(sequence_path)["steps"]
            self.assertEqual([step["parameters"]["parameters"]["duration_sec"] for step in steps], [180, 90])

    def test_wave_references_survive_moving_shared_tree(self):
        from scipy.io.wavfile import write
        with tempfile.TemporaryDirectory() as root:
            old = os.path.join(root, "Shared")
            os.makedirs(os.path.join(old, "sounds"))
            wave = os.path.join(old, "sounds", "da.wav")
            write(wave, 16000, np.zeros(3200, dtype=np.float32))
            protocol = default_task_protocol("active")
            mmn = protocol["parameters"]["mmn"]
            mmn.update(paradigm="speech", sound_type="speech_tokens")
            mmn["standard"]["token_path"] = wave
            path = save_sequence_protocol(os.path.join(old, "sequences", "sequence.json"), {
                "steps": [{"task_key": "active", "parameters": protocol}],
            })
            with open(path) as source:
                self.assertEqual(json.load(source)["steps"][0]["parameters"]["parameters"]["mmn"]["standard"]["token_path"], "../sounds/da.wav")
            new = os.path.join(root, "Moved")
            shutil.move(old, new)
            loaded = load_sequence_protocol(os.path.join(new, "sequences", "sequence.json"))
            self.assertEqual(loaded["steps"][0]["parameters"]["parameters"]["mmn"]["standard"]["token_path"], os.path.join(new, "sounds", "da.wav"))


class ParameterUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        for widget in self.app.topLevelWidgets():
            widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_all_editors_roundtrip(self):
        from tmda_pav.ui.task_protocol_editor import create_protocol_editor
        for key in TASK_PARAMETER_KEYS:
            with self.subTest(task=key):
                protocol = validate_task_protocol(key, default_task_protocol(key))
                editor = create_protocol_editor(key, initial_protocol=protocol, in_memory=True)
                self.assertEqual(validate_task_protocol(key, editor.protocol()), protocol)
                editor.close()

    def test_step_task_switch_does_not_mix_protocols_and_duplicate_is_independent(self):
        from tmda_pav.ui.sequencer import SequenceStepDialog, ExperimentSequenceEditor
        protocol = default_task_protocol("rest")
        protocol["parameters"]["duration_sec"] = 75
        step = {"task_key": "rest", "suffix": "pre", "parameters": protocol}
        dialog = SequenceStepDialog(step=step)
        dialog.task_combo.setCurrentIndex(dialog.task_combo.findData("sl"))
        self.assertEqual(dialog.step()["parameters"]["task_key"], "sl")
        dialog.task_combo.setCurrentIndex(dialog.task_combo.findData("rest"))
        self.assertEqual(dialog.step()["parameters"]["parameters"]["duration_sec"], 75)
        with tempfile.TemporaryDirectory() as root:
            editor = ExperimentSequenceEditor(default_directory=root)
            editor.set_protocol({"name": "Duplicate", "steps": [step]})
            editor.duplicate_step()
            editor.steps[1]["parameters"]["parameters"]["duration_sec"] = 120
            self.assertEqual(editor.steps[0]["parameters"]["parameters"]["duration_sec"], 75)
            editor.close()
        dialog.close()

    def test_console_dispatches_embedded_parameters_and_cleans_temp_file(self):
        import experiment_console
        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            stack.enter_context(mock.patch.object(experiment_console, "CONSOLE_SETTINGS_PATH", os.path.join(root, "console.json")))
            stack.enter_context(mock.patch.object(experiment_console.ExperimentConsole, "_load_database_setting", return_value=root))
            stack.enter_context(mock.patch.object(experiment_console.ExperimentConsole, "_load_shared_setting", return_value=os.path.join(root, "Shared")))
            stack.enter_context(mock.patch.object(experiment_console.ExperimentConsole, "_refresh_audio_devices"))
            window = experiment_console.ExperimentConsole()
            stack.enter_context(mock.patch.object(window, "_has_setup_report", return_value=True))
            stack.enter_context(mock.patch.object(window, "_find_resumable_task_run", return_value=None))
            stack.enter_context(mock.patch.object(experiment_console, "find_environment_baseline", return_value={}))
            process = mock.Mock(pid=12345)
            process.poll.return_value = None
            popen = stack.enter_context(mock.patch.object(experiment_console.subprocess, "Popen", return_value=process))
            protocol = default_task_protocol("sl")
            protocol["parameters"]["step_db"] = 7
            task = next(task for task in TASKS if task.key == "sl")
            self.assertTrue(window._launch(task, parameter_snapshot_override=protocol, launch_context={
                "environment_id": "Lab", "subject_id": "P01", "session_id": "S01",
                "laptop_id": "Laptop", "microphone": "Mic",
                "audio_device": "Headphones", "output_volume_verified": True,
            }))
            command = popen.call_args.args[0]
            snapshot = command[command.index("--parameter-file") + 1]
            protocol["parameters"]["step_db"] = 2
            self.assertEqual(load_task_protocol("sl", snapshot)["parameters"]["step_db"], 7)
            process.poll.return_value = 0
            window._poll_processes()
            self.assertFalse(os.path.exists(snapshot))
            for key in TASK_PARAMETER_KEYS:
                index = next(i for i in range(window.task_combo.count()) if window.task_combo.itemData(i).key == key)
                window.task_combo.setCurrentIndex(index)
                self.assertFalse(window.edit_protocol_button.isHidden())
            window.close()


if __name__ == "__main__":
    unittest.main()
