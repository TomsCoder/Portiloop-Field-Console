# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Headless checks for the PySide6 experimenter console."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    import experiment_console
    from tmda_pav.config.database import IDRegistry
except ImportError:
    experiment_console = None


@unittest.skipIf(experiment_console is None, "PySide6 is not installed")
class ExperimentConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_contextual_id_order_colors_and_button_dispatch(self):
        with tempfile.TemporaryDirectory() as database_dir:
            os.makedirs(os.path.join(database_dir, "Lab", "P02", "S02"))
            registry = IDRegistry(database_dir)
            for level, values in (
                ("environment", ("Lab", "Field")),
                ("subject", ("P01", "P02")),
                ("session", ("S01", "S02")),
            ):
                for value in values:
                    registry.add(level, value)

            settings_path = os.path.join(database_dir, "console_settings.json")
            with mock.patch.object(
                experiment_console, "CONSOLE_SETTINGS_PATH", settings_path
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_database_setting",
                return_value=database_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_shared_setting",
                return_value=database_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_refresh_audio_devices",
                autospec=True,
            ):
                window = experiment_console.ExperimentConsole()

            window.environment_picker.setCurrentText("Lab")
            self.app.processEvents()
            self.assertEqual(
                [window.subject_picker.itemText(index) for index in range(2)],
                ["P02", "P01"],
            )
            existing_brush = window.subject_picker.itemData(
                0, Qt.ItemDataRole.ForegroundRole
            )
            planned_brush = window.subject_picker.itemData(
                1, Qt.ItemDataRole.ForegroundRole
            )
            self.assertEqual(existing_brush.color().name(), "#111827")
            self.assertEqual(planned_brush.color().name(), "#9ca3af")

            click_count = []
            window.refresh_ids_button.clicked.connect(lambda: click_count.append(1))
            QTest.mouseClick(window.refresh_ids_button, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertEqual(click_count, [1])
            passive_index = next(
                index
                for index in range(window.task_combo.count())
                if window.task_combo.itemData(index).key == "passive"
            )
            window.task_combo.setCurrentIndex(passive_index)
            self.assertEqual(window.task_combo.currentText(), "Passive MMN")
            self.assertTrue(window.protocol_label.isVisible() or not window.isVisible())
            self.assertIn("3 deviants", window.protocol_label.text())
            self.assertEqual(window.analysis_combo.count(), len(experiment_console.ANALYSES))
            erp_index = next(index for index in range(window.analysis_combo.count())
                             if window.analysis_combo.itemData(index).key == "mmn_standard_erp")
            window.analysis_combo.setCurrentIndex(erp_index)
            self.assertFalse(window.erp_analysis_parameters_widget.isHidden())
            self.assertEqual(window.main_tabs.count(), 3)
            self.assertEqual(window.main_tabs.tabText(0), "Experiment")
            self.assertEqual(window.main_tabs.tabText(1), "Sequence")
            self.assertEqual(window.main_tabs.tabText(2), "Analysis")
            self.assertEqual(window.manage_database_button.text(), "Manage database...")
            self.assertEqual(
                window.analysis_scope_combo.currentData(),
                experiment_console.ANALYSIS_SCOPE_PICK,
            )
            with mock.patch.object(
                experiment_console,
                "theme_colors",
                return_value=experiment_console.DARK_THEME,
            ):
                window._apply_theme()
                window.audio_output_combo.blockSignals(True)
                window.audio_output_combo.addItem("Headphones", "Headphones")
                window.audio_output_combo.setCurrentIndex(0)
                window.audio_output_combo.blockSignals(False)
                self.assertEqual(window.audio_output_combo.currentText(), "Headphones")
                self.assertIn(
                    experiment_console.DARK_THEME["input"],
                    window.styleSheet(),
                )
            window.close()

    def test_sequence_advances_and_passes_each_step_suffix(self):
        with tempfile.TemporaryDirectory() as database_dir:
            shared_dir = os.path.join(database_dir, "Shared")
            settings_path = os.path.join(database_dir, "console_settings.json")
            with mock.patch.object(
                experiment_console, "CONSOLE_SETTINGS_PATH", settings_path
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_database_setting",
                return_value=database_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_shared_setting",
                return_value=shared_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_refresh_audio_devices",
                autospec=True,
            ):
                window = experiment_console.ExperimentConsole()

            context = {
                "environment_id": "Lab",
                "subject_id": "P01",
                "session_id": "S01",
                "laptop_id": "Laptop_A",
                "audio_device": "Headphones",
                "audio_library": "ptb",
                "microphone": "USB mic",
                "output_volume_verified": True,
            }
            protocol = {
                "name": "Pre post",
                "steps": [
                    {"task_key": "rest", "suffix": "pre", "parameter_file": ""},
                    {"task_key": "sl", "suffix": "post", "parameter_file": ""},
                ],
            }
            sequence_path = experiment_console.save_sequence_protocol(
                os.path.join(shared_dir, "protocols", "sequences", "pre_post.json"),
                protocol,
            )
            window.sequence_editor.protocol_path = sequence_path
            window.sequence_editor.set_protocol(
                experiment_console.load_sequence_protocol(sequence_path)
            )
            window.sequence_editor.name_edit.setText("Pre post updated")
            launched = []
            from tmda_pav.experiment.progress import initialize_task_state, mark_task_completed, mark_task_interrupted
            from tmda_pav.experiment.task_session import build_task_run_name

            session_dir = os.path.join(database_dir, "Lab", "P01", "S01")

            def make_run(key, suffix, number):
                path = os.path.join(session_dir, build_task_run_name(key, suffix=suffix, iteration=number))
                initialize_task_state(path, task_key=key)
                return path

            mark_task_interrupted(make_run("resting_state", "pre", 1))
            mark_task_completed(make_run("resting_state", "pre", 2))

            def record_launch(task, **kwargs):
                launched.append((task.key, kwargs["suffix_override"]))
                if task.key == "rest":
                    # Reproduce a suffixed resting-state run whose state lacks extra.suffix.
                    mark_task_completed(make_run("resting_state", "pre", 3))
                else:
                    mark_task_completed(make_run("sl", "post", 1))
                return True

            with mock.patch.object(
                window, "_capture_sequence_context", return_value=context
            ), mock.patch.object(
                window, "_launch", side_effect=record_launch
            ), mock.patch.object(
                experiment_console.QTimer,
                "singleShot",
                side_effect=lambda _delay, callback: callback(),
            ):
                window.sequence_editor.steps = [dict(step) for step in protocol["steps"]]
                window.sequence_editor._step_states = ["pending", "pending"]
                window.sequence_editor._refresh_steps()
                window._start_sequence(protocol)
                self.assertEqual(launched, [("rest", "pre")])
                window._handle_sequence_task_completion(0)
                self.assertEqual(launched, [("rest", "pre"), ("sl", "post")])
                window._handle_sequence_task_completion(0)

            self.assertIsNone(window.sequence_protocol)
            self.assertEqual(window.sequence_editor._step_states, ["completed", "completed"])
            self.assertEqual(
                experiment_console.session_sequence_path(shared_dir, "S01"),
                sequence_path,
            )
            self.assertEqual(
                experiment_console.load_sequence_protocol(sequence_path)["name"],
                "Pre post updated",
            )
            window.close()

    def test_sequence_can_restart_from_a_selected_step_without_running_earlier_tasks(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(
            experiment_console, "CONSOLE_SETTINGS_PATH", os.path.join(root, "console.json")
        ), mock.patch.object(
            experiment_console.ExperimentConsole, "_load_database_setting", return_value=root
        ), mock.patch.object(
            experiment_console.ExperimentConsole, "_load_shared_setting", return_value=root
        ), mock.patch.object(
            experiment_console.ExperimentConsole, "_refresh_audio_devices"
        ):
            window = experiment_console.ExperimentConsole()
            context = dict(environment_id="Lab", subject_id="P01", session_id="S01", laptop_id="Laptop",
                           audio_device="Headphones", microphone="")
            window.sequence_editor.set_protocol({"name": "Recovery", "steps": [
                {"task_key": "rest", "suffix": "pre"},
                {"task_key": "audio_latency", "suffix": "first",
                 "parameters": experiment_console.default_task_protocol("audio_latency")},
                {"task_key": "audio_latency", "suffix": "second",
                 "parameters": experiment_console.default_task_protocol("audio_latency")},
            ]})
            with mock.patch.object(
                window, "_capture_sequence_context", return_value=context
            ), mock.patch.object(
                window, "_ensure_sequence_association", return_value=True
            ), mock.patch.object(
                window, "_launch", return_value=True
            ) as launch, mock.patch.object(
                experiment_console.QMessageBox, "warning"
            ) as warning, mock.patch.object(
                experiment_console.QMessageBox, "critical", side_effect=AssertionError("Unexpected sequence error")
            ):
                window.sequence_editor.step_list.setCurrentRow(1)
                window.sequence_editor.run_selected_button.click()
                self.assertEqual(launch.call_count, 1)
                self.assertEqual(launch.call_args.kwargs["suffix_override"], "first")
                self.assertEqual(window.sequence_editor._step_states, ["skipped", "running", "pending"])
                self.assertFalse(window.sequence_editor.run_selected_button.isEnabled())

                # A zero exit code alone does not prove a recording was saved.
                window._handle_sequence_task_completion(0)
                self.assertIn("ended before its saved run was complete", warning.call_args.args[-1])
                self.assertEqual(window.sequence_editor._step_states, ["skipped", "stopped", "pending"])
                self.assertEqual(window.sequence_editor.step_list.currentRow(), 1)

                window.sequence_editor.step_list.setCurrentRow(2)
                window.sequence_editor.run_selected_button.click()
                self.assertEqual(launch.call_count, 2)
                self.assertEqual(launch.call_args.kwargs["suffix_override"], "second")
                self.assertEqual(window.sequence_editor._step_states, ["skipped", "skipped", "running"])
                window._stop_sequence_after_current()
                with mock.patch.object(window, "_completed_sequence_step_is_interrupted", return_value=False):
                    window._handle_sequence_task_completion(0)
            self.assertIsNone(window.sequence_protocol)
            window.close()

    def test_synced_id_event_is_reloaded_while_console_is_open(self):
        with tempfile.TemporaryDirectory() as root:
            database_dir = os.path.join(root, "Data")
            shared_dir = os.path.join(root, "Shared")
            settings_path = os.path.join(root, "console_settings.json")
            with mock.patch.object(
                experiment_console, "CONSOLE_SETTINGS_PATH", settings_path
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_database_setting",
                return_value=database_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_shared_setting",
                return_value=shared_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_refresh_audio_devices",
                autospec=True,
            ):
                window = experiment_console.ExperimentConsole()

            self.assertNotIn("RemoteParticipant", window.registry.subjects())
            remote_registry = IDRegistry(shared_dir, database_dir)
            remote_registry.add("subject", "RemoteParticipant")

            window._poll_shared_id_events()

            self.assertIn("RemoteParticipant", window.registry.subjects())
            self.assertGreaterEqual(window.subject_picker.findText("RemoteParticipant"), 0)
            self.assertIn("event file", window.shared_id_status_label.text())
            window.close()

    def test_selecting_session_loads_its_associated_sequence(self):
        with tempfile.TemporaryDirectory() as root:
            database_dir = os.path.join(root, "Data")
            shared_dir = os.path.join(root, "Shared")
            os.makedirs(os.path.join(database_dir, "Lab", "P01", "Study_A"))
            sequence_path = experiment_console.save_sequence_protocol(
                os.path.join(shared_dir, "protocols", "sequences", "study_a.json"),
                {
                    "name": "Study A sequence",
                    "steps": [
                        {"task_key": "sl", "suffix": "", "parameter_file": ""}
                    ],
                },
            )
            experiment_console.associate_session_sequence(
                shared_dir,
                "Study_A",
                sequence_path,
            )
            settings_path = os.path.join(root, "console_settings.json")
            with mock.patch.object(
                experiment_console, "CONSOLE_SETTINGS_PATH", settings_path
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_database_setting",
                return_value=database_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_shared_setting",
                return_value=shared_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_refresh_audio_devices",
                autospec=True,
            ):
                window = experiment_console.ExperimentConsole()
                window.environment_picker.setCurrentText("Lab")
                window.subject_picker.setCurrentText("P01")
                window.session_picker.setCurrentText("Study_A")
                self.app.processEvents()
                self.assertEqual(window.sequence_editor.protocol_path, sequence_path)
                self.assertIn("Study A sequence", window.sequence_editor.association_label.text())
                window.close()

    def test_id_editor_add_control_updates_registry(self):
        with tempfile.TemporaryDirectory() as database_dir:
            registry = IDRegistry(database_dir)
            editor = experiment_console.IDListEditor(
                registry,
                environment_id="",
                subject_id="",
            )
            editor.entries["subject"].setText("P03")
            QTest.mouseClick(editor.add_buttons["subject"], Qt.MouseButton.LeftButton)
            editor.entries["suffix"].setText("post")
            QTest.mouseClick(editor.add_buttons["suffix"], Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertIn("P03", registry.subjects())
            self.assertIn("post", registry.suffixes())
            editor.close()

    def test_participant_generator_assigns_laptop_letter_and_selects_new_id(self):
        with tempfile.TemporaryDirectory() as root:
            database_dir = os.path.join(root, "Data")
            shared_dir = os.path.join(root, "Shared")
            registry = IDRegistry(shared_dir, database_dir)
            registry.add("laptop", "Laptop_A")
            settings_path = os.path.join(root, "console_settings.json")
            with mock.patch.object(
                experiment_console, "CONSOLE_SETTINGS_PATH", settings_path
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_database_setting",
                return_value=database_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_shared_setting",
                return_value=shared_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_refresh_audio_devices",
                autospec=True,
            ), mock.patch.object(
                experiment_console.QInputDialog,
                "getItem",
                return_value=("A", True),
            ), mock.patch.object(
                experiment_console.QMessageBox,
                "information",
            ):
                window = experiment_console.ExperimentConsole()
                window._generate_participant_id()
                participant_id = window.subject_picker.get()
                self.assertRegex(participant_id, r"^A[A-HJ-NP-Z2-9]{4}$")
                self.assertIn(participant_id, window.registry.subjects())
                self.assertEqual(
                    experiment_console.load_laptop_letter_assignments(shared_dir),
                    {"Laptop_A": "A"},
                )
                window.close()

    def test_id_editor_renames_one_and_bulk_removes_selected_ids(self):
        with tempfile.TemporaryDirectory() as database_dir:
            registry = IDRegistry(database_dir)
            for subject_id in ("P01", "P02", "P03"):
                registry.add("subject", subject_id)
            editor = experiment_console.IDListEditor(
                registry,
                environment_id="",
                subject_id="",
            )
            subject_list = editor.list_widgets["subject"]
            self.assertTrue(all(button.text() == "Remove" for button in editor.remove_buttons.values()))

            p01 = subject_list.findItems("P01", Qt.MatchFlag.MatchExactly)[0]
            subject_list.setCurrentItem(p01)
            with mock.patch.object(
                experiment_console.QInputDialog,
                "getText",
                return_value=("Participant01", True),
            ):
                QTest.mouseClick(
                    editor.rename_buttons["subject"],
                    Qt.MouseButton.LeftButton,
                )
            self.assertIn("Participant01", registry.subjects())
            self.assertNotIn("P01", registry.subjects())

            subject_list.clearSelection()
            for value in ("P02", "P03"):
                subject_list.findItems(value, Qt.MatchFlag.MatchExactly)[0].setSelected(True)
            with mock.patch.object(
                experiment_console.QMessageBox,
                "question",
                return_value=experiment_console.QMessageBox.StandardButton.Yes,
            ):
                QTest.mouseClick(
                    editor.remove_buttons["subject"],
                    Qt.MouseButton.LeftButton,
                )
            self.assertEqual(registry.subjects(), ["Participant01"])
            editor.close()

    def test_worker_result_is_delivered_on_ui_thread(self):
        main_thread = threading.get_ident()
        callback_threads = []
        worker_threads = []
        worker = experiment_console.FunctionWorker(threading.get_ident)
        worker.setAutoDelete(False)
        worker.signals.succeeded.connect(
            lambda worker_thread: (
                worker_threads.append(worker_thread),
                callback_threads.append(threading.get_ident()),
            )
        )
        experiment_console.QThreadPool.globalInstance().start(worker)
        deadline = time.monotonic() + 2.0
        while not callback_threads and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(callback_threads)
        self.assertNotEqual(worker_threads[0], main_thread)
        self.assertEqual(callback_threads[0], main_thread)

    def test_analysis_launcher_uses_database_derivatives(self):
        with tempfile.TemporaryDirectory() as database_dir:
            settings_path = os.path.join(database_dir, "console_settings.json")
            with mock.patch.object(
                experiment_console, "CONSOLE_SETTINGS_PATH", settings_path
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_database_setting",
                return_value=database_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_shared_setting",
                return_value=os.path.join(database_dir, "Shared"),
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_refresh_audio_devices",
                autospec=True,
            ):
                window = experiment_console.ExperimentConsole()

            database_scope = window.analysis_scope_combo.findData(
                experiment_console.ANALYSIS_SCOPE_DATABASE
            )
            window.analysis_scope_combo.setCurrentIndex(database_scope)
            process = mock.Mock()
            process.poll.return_value = None
            with mock.patch.object(
                experiment_console.subprocess, "Popen", return_value=process
            ) as popen:
                window._launch_selected_analysis()

            command = popen.call_args.args[0]
            self.assertIn("--all", command)
            self.assertEqual(
                command[command.index("--output-dir") + 1],
                os.path.join(database_dir, "_derivatives"),
            )
            self.assertFalse(window.launch_analysis_button.isEnabled())
            window.process_timer.stop()
            window.analysis_process = None
            window.close()

    def test_audio_latency_analysis_builds_multi_file_laptop_command(self):
        with tempfile.TemporaryDirectory() as database_dir:
            shared_dir = os.path.join(database_dir, "Shared")
            laptop_dir = os.path.join(database_dir, "_laptops", "GAIA")
            os.makedirs(laptop_dir)
            with open(
                os.path.join(laptop_dir, "audio_latency.json"),
                "w",
                encoding="utf-8",
            ) as calibration_file:
                json.dump({
                    "laptop_id": "GAIA",
                    "mean_delay_ms": 23.5,
                    "successful_trials": 50,
                    "range_ms": 4.0,
                }, calibration_file)
            fif_paths = [
                os.path.join(database_dir, "first_raw.fif"),
                os.path.join(database_dir, "second_raw.fif"),
            ]
            for path in fif_paths:
                with open(path, "wb"):
                    pass
            settings_path = os.path.join(database_dir, "console_settings.json")
            with mock.patch.object(
                experiment_console, "CONSOLE_SETTINGS_PATH", settings_path
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_database_setting",
                return_value=database_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_load_shared_setting",
                return_value=shared_dir,
            ), mock.patch.object(
                experiment_console.ExperimentConsole,
                "_refresh_audio_devices",
                autospec=True,
            ):
                window = experiment_console.ExperimentConsole()

            utility_index = next(
                index
                for index in range(window.analysis_combo.count())
                if window.analysis_combo.itemData(index).key == "apply_audio_latency"
            )
            window.analysis_combo.setCurrentIndex(utility_index)
            laptop_index = window.audio_latency_analysis_laptop_combo.findData("GAIA")
            self.assertGreaterEqual(laptop_index, 0)
            window.audio_latency_analysis_laptop_combo.setCurrentIndex(laptop_index)
            window.audio_latency_analysis_files = fif_paths
            process = mock.Mock()
            process.poll.return_value = None
            with mock.patch.object(
                experiment_console.QMessageBox,
                "question",
                return_value=experiment_console.QMessageBox.StandardButton.Yes,
            ), mock.patch.object(
                experiment_console.subprocess,
                "Popen",
                return_value=process,
            ) as popen:
                window._launch_selected_analysis()

            command = popen.call_args.args[0]
            self.assertIn("update_audio_latency.py", command[1])
            self.assertEqual(
                command[command.index("--database-dir") + 1], database_dir
            )
            self.assertEqual(command[command.index("--laptop-id") + 1], "GAIA")
            self.assertIn("--assume-uncorrected", command)
            self.assertTrue(all(path in command for path in fif_paths))
            self.assertFalse(window.launch_analysis_button.isEnabled())
            window.process_timer.stop()
            window.analysis_process = None
            window.close()


if __name__ == "__main__":
    unittest.main()
