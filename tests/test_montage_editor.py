# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""EEG input maps across the console, saved data, and interrupted runs."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tmda_pav.config.montage import (
    CHANNEL_NAMES, CHANNEL_TYPES, CONSOLE_MONTAGE_ENV, CONSOLE_VIEW_FILENAME,
    load_recording_montage, load_session_montage, save_session_montage, validate_channel_map,
)
from tmda_pav.experiment.task_session import prepare_task_session
from tmda_pav.recording.montage import SNAPSHOT_NAME, preserve_run_montage


def swapped_map():
    return {"channel_names": CHANNEL_NAMES[::-1], "channel_types": CHANNEL_TYPES[::-1]}


class MontageTests(unittest.TestCase):
    def test_cz_reference_is_frozen_and_changing_reference_prevents_resume(self):
        mapping = {"channel_names": ["TP9" if n == "Cz" else n for n in CHANNEL_NAMES],
                   "channel_types": CHANNEL_TYPES, "hardware_reference": "Cz"}
        with tempfile.TemporaryDirectory() as directory:
            save_session_montage(directory, mapping["channel_names"], CHANNEL_TYPES, hardware_reference="Cz")
            loaded = load_session_montage(directory)
            self.assertEqual(validate_channel_map(loaded), mapping)
            preserve_run_montage(directory, loaded, resumed=False)
            with self.assertRaisesRegex(ValueError, "input mapping differs"):
                preserve_run_montage(directory, {**mapping, "hardware_reference": "TP9"}, resumed=True)

    def test_continuous_fif_uses_frozen_cz_reference_not_global_default(self):
        import mne
        import numpy as np
        from tmda_pav.recording import continuous
        from tmda_pav.recording.reference_metadata import reference_from_info
        mapping = {"channel_names": ["TP9" if n == "Cz" else n for n in CHANNEL_NAMES],
                   "channel_types": CHANNEL_TYPES, "hardware_reference": "Cz"}
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            preserve_run_montage(directory, mapping, resumed=False)
            stack.enter_context(patch.object(continuous, "connect_lsl", return_value=(None, 250., 8, mapping["channel_names"])))
            stack.enter_context(patch.object(continuous, "StreamInfo"))
            stack.enter_context(patch.object(continuous, "StreamOutlet"))
            recorder = continuous.ContinuousLSLRecorder(directory, task_name="test", target_stream="test",
                channel_names=mapping["channel_names"], channel_types=CHANNEL_TYPES)
            recorder._data_chunks.append(np.ones((16, 8)))
            recorder._timestamp_chunks.append(100 + np.arange(16) / 250)
            recorder.save("test", event_codes={})
            info = mne.io.read_info(Path(directory, "test_raw.fif"), verbose=False)
            self.assertEqual(reference_from_info(info)["reference"], "Cz")
            self.assertEqual(recorder.metadata["hardware_reference"], "Cz")

    def test_console_override_keeps_session_mapping_and_view_preferences_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            save_session_montage(directory, CHANNEL_NAMES, CHANNEL_TYPES, hidden_channels=["EOG1"])
            with patch.dict(os.environ, {CONSOLE_MONTAGE_ENV: json.dumps(swapped_map())}):
                active = load_recording_montage(directory)
                self.assertTrue(active["console_override"])
                self.assertEqual(validate_channel_map(active), swapped_map())
                self.assertEqual(active["hidden_channels"], ["EOG1"])
                self.assertEqual(validate_channel_map(load_recording_montage()), swapped_map())
            new = {**swapped_map(), "channel_names": ["Lateral", *CHANNEL_NAMES[::-1][1:]]}
            self.assertEqual(load_recording_montage(directory, console_map=new)["hidden_channels"], [])
            save_session_montage(directory, new["channel_names"], new["channel_types"],
                                 hidden_channels=["Lateral"], filename=CONSOLE_VIEW_FILENAME)
            self.assertEqual(load_recording_montage(directory, console_map=new)["hidden_channels"], ["Lateral"])
            self.assertEqual(load_session_montage(directory)["channel_names"], CHANNEL_NAMES)
            self.assertEqual(load_session_montage(directory)["hidden_channels"], ["EOG1"])

    def test_task_session_records_map_and_refuses_resume_with_different_order(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(database_dir=directory, environment_id="Lab", subject_id="P01",
                                   session_id="Session", laptop_id="Laptop", suffix="", resume=True)
            with patch.dict(os.environ, {CONSOLE_MONTAGE_ENV: json.dumps(swapped_map())}):
                session = prepare_task_session(args, task_key="pvt", prompt_for_ids=lambda _: None)
                snapshot = Path(session.output_dir, SNAPSHOT_NAME)
                self.assertEqual(json.loads(snapshot.read_text()), swapped_map())
                self.assertEqual(validate_channel_map(session.montage), swapped_map())
                self.assertTrue(prepare_task_session(args, task_key="pvt", prompt_for_ids=lambda _: None).resumed)
            with self.assertRaisesRegex(ValueError, "input mapping differs"):
                prepare_task_session(args, task_key="pvt", prompt_for_ids=lambda _: None)
            self.assertEqual(json.loads(snapshot.read_text()), swapped_map())

    def test_legacy_sqlite_montage_is_checked_before_snapshot(self):
        for labels_key in ("channel_labels", "channel_names"):
            with self.subTest(labels_key=labels_key), tempfile.TemporaryDirectory() as directory:
                path = Path(directory, "oddball_eeg_live.sqlite3")
                with sqlite3.connect(path) as connection:
                    connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
                    connection.executemany("INSERT INTO metadata VALUES (?, ?)", [
                        (labels_key, json.dumps(CHANNEL_NAMES)), ("channel_types", json.dumps(CHANNEL_TYPES)),
                    ])
                with self.assertRaisesRegex(ValueError, "input mapping differs"):
                    preserve_run_montage(directory, swapped_map(), resumed=True)
                self.assertFalse(Path(directory, SNAPSHOT_NAME).exists())
                preserve_run_montage(directory, load_session_montage(), resumed=True)
                self.assertTrue(Path(directory, SNAPSHOT_NAME).is_file())

    def test_existing_eeg_without_a_verifiable_map_is_not_relabelled(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoints = Path(directory, "checkpoints")
            checkpoints.mkdir()
            (checkpoints / "previous_raw.fif").touch()
            with self.assertRaisesRegex(ValueError, "Original montage is missing"):
                preserve_run_montage(directory, swapped_map(), resumed=True)

    def test_fif_keeps_input_columns_in_configured_label_and_type_order(self):
        import mne
        import numpy as np
        from tmda_pav.recording import continuous

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch.object(continuous, "connect_lsl", return_value=(None, 250.0, 8, CHANNEL_NAMES)))
            stack.enter_context(patch.object(continuous, "StreamInfo"))
            stack.enter_context(patch.object(continuous, "StreamOutlet"))
            recorder = continuous.ContinuousLSLRecorder(
                directory, task_name="test", target_stream="test", **swapped_map(),
            )
            recorder._data_chunks.append(np.tile(np.arange(1., 9.), (16, 1)))
            recorder._timestamp_chunks.append(100 + np.arange(16) / 250)
            recorder.save("test", event_codes={})
            raw = mne.io.read_raw_fif(Path(directory, "test_raw.fif"), verbose=False)
            self.assertEqual(raw.ch_names[:8], CHANNEL_NAMES[::-1])
            self.assertEqual(raw.get_channel_types()[:8], CHANNEL_TYPES[::-1])
            np.testing.assert_allclose(raw.get_data()[:8, 0], np.arange(1., 9.) * 1e-6)


class MontageUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_editor_moves_type_with_electrode(self):
        from tmda_pav.ui.montage_editor import MontageEditor

        editor = MontageEditor(load_session_montage())
        editor.swap(5, 6)
        editor.save()
        self.assertEqual(editor.mapping["channel_names"][5:7], ["EOG1", "Pz"])
        self.assertEqual(editor.mapping["channel_types"][5:7], ["eog", "eeg"])

    def test_editor_saves_hardware_cz_separately_from_physical_inputs(self):
        from tmda_pav.ui.montage_editor import MontageEditor
        editor = MontageEditor(load_session_montage())
        editor.names[2].setText("TP9")
        editor.reference.setText("Cz")
        editor.save()
        self.assertEqual(editor.mapping["hardware_reference"], "Cz")
        self.assertNotIn("Cz", editor.mapping["channel_names"])

    def test_console_persists_map_and_passes_it_to_setup_launch(self):
        import experiment_console as console
        from tmda_pav.experiment.tasks import TASKS

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            settings = Path(directory, "console.json")
            stack.enter_context(patch.object(console, "CONSOLE_SETTINGS_PATH", str(settings)))
            stack.enter_context(patch.object(console.ExperimentConsole, "_load_database_setting", return_value=directory))
            stack.enter_context(patch.object(console.ExperimentConsole, "_load_shared_setting", return_value=directory))
            stack.enter_context(patch.object(console.ExperimentConsole, "_refresh_audio_devices"))
            window = console.ExperimentConsole()
            window.console_montage = swapped_map()
            self.assertTrue(window._save_database_setting(save_montage=True))
            window.close()
            window = console.ExperimentConsole()
            self.assertEqual(window.console_montage, swapped_map())
            self.assertIn("Console-wide: CH1 EOG2", window.montage_label.text())
            process = Mock()
            process.poll.return_value = 0
            launch = stack.enter_context(patch.object(console.subprocess, "Popen", return_value=process))
            setup = next(task for task in TASKS if task.key == "setup")
            self.assertTrue(window._launch(setup, launch_context={
                "environment_id": "Lab", "subject_id": "P01", "session_id": "Session", "laptop_id": "Laptop",
            }))
            self.assertEqual(json.loads(launch.call_args.kwargs["env"][CONSOLE_MONTAGE_ENV]), swapped_map())
            window.close()
