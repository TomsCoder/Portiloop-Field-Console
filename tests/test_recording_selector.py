# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shared analysis-source discovery, identity extraction, Qt selection, and dispatch."""

import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import mne
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication

from tmda_pav.analysis.recordings import COLUMNS, SOURCES, discover_paths, discover_recordings
from tmda_pav.experiment.analyses import ANALYSES, build_analysis_command
from tmda_pav.ui.recording_selector import RecordingFilter, RecordingSelection, RecordingSelector, RecordingTableModel


def recording(root, task, filename="test_raw.fif", *, subject="P02", session="S01", environment="Lab"):
    directory = Path(root) / environment / subject / session / task
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.touch()
    return path


def behavior(path, task="pvt", mode=""):
    content = "trial_index,outcome,response_time_ms\n1,response,250\n"
    if task == "mmn":
        content = "stim_type,actual_onset_lsl,outcome,task_mode\nstandard,100,NA," + mode + "\n"
    path.write_text(content)


class DiscoveryTests(unittest.TestCase):
    def test_every_console_analysis_has_a_registered_source(self):
        for analysis in ANALYSES:
            self.assertIn(analysis.key, SOURCES)

    def test_task_specific_discovery_and_folder_ids(self):
        with tempfile.TemporaryDirectory() as root:
            mmn = recording(root, "activemmn_post_004_2026-11-08")
            rest = recording(root, "restingstate_pre_002_2026-11-08")
            # Recordings from tasks outside this release must not leak into MMN or rest selections.
            pvt = recording(root, "pvt_001_2026-11-08")
            behavior(pvt.with_name("pvt_behavior.csv"))
            behavior(recording(root, "cmsit_007_2026-11-08", "cmsit_behavior.csv"), "cmsit")
            recording(root, "ffr_001_2026-11-08")
            recording(root, "oscillations_001_2026-11-08")
            self.assertEqual(discover_paths("mmn", root), [str(mmn)])
            self.assertEqual(discover_paths("rest", root), [str(rest)])
            rows = discover_recordings("mmn", root, search_dir=str(mmn.parent.parent), inspect_latency=False)
            row = rows[0]
            self.assertEqual((row["environment"], row["subject"], row["session"]), ("Lab", "P02", "S01"))
            self.assertEqual(row["suffix"], "post")
            self.assertEqual(row["run_number"], 4)
            self.assertEqual(row["date"], "2026-11-08")

    def test_legacy_mixed_run_and_active_only_behavior(self):
        with tempfile.TemporaryDirectory() as root:
            mmn = recording(root, "run_02", "P02_S01_run02_raw.fif")
            rest = recording(root, "run_02", "P02_S01_run02_rest_pre_raw.fif")
            active = mmn.with_name("oddball_behavior.csv")
            behavior(active, "mmn", "active")
            passive = recording(root, "multifeaturemmn_001_2026-11-08", "multifeature_behavior.csv", subject="P03")
            behavior(passive, "mmn", "passive")
            self.assertEqual(discover_paths("mmn_behavior", root), [str(active)])
            self.assertEqual(discover_paths("rest", root), [str(rest)])
            self.assertIn(str(mmn), discover_paths("mmn", root))

    def test_excludes_derivatives_checkpoints_calibrations_and_split_parts(self):
        with tempfile.TemporaryDirectory() as root:
            original = recording(root, "activemmn_001_2026-11-08")
            for folder in ("checkpoints", "_derivatives", "Shared"):
                (original.parent / folder).mkdir()
                (original.parent / folder / "copied_raw.fif").touch()
            for name in ("test_raw-1.fif", "test_bstfix_raw.fif"):
                original.with_name(name).touch()
            laptop = Path(root) / "_laptops" / "L01" / "run_01"
            laptop.mkdir(parents=True)
            (laptop / "latency_raw.fif").touch()
            self.assertEqual(discover_paths("mmn", root), [str(original)])
            self.assertEqual(discover_paths("apply_audio_latency", root), [str(original)])

    def test_unknown_future_task_not_misclassified_as_mmn(self):
        with tempfile.TemporaryDirectory() as root:
            path = recording(root, "newtask_001_2026-11-08")
            path.with_name("task_state.json").write_text(json.dumps({"task_key": "future_task"}))
            self.assertEqual(discover_paths("mmn", root), [])

    def test_latency_headers_and_progress_status_are_retained(self):
        from tmda_pav.recording.audio_latency_metadata import build_audio_latency_audit, embed_audio_latency_audit
        with tempfile.TemporaryDirectory() as root:
            path = recording(root, "activemmn_post_001_2026-11-08")
            path.unlink()
            info = mne.create_info(["Fz"], 250, "eeg")
            info["description"] = embed_audio_latency_audit("MMN", build_audio_latency_audit(18.5, laptop_id="GAIA", calibration={"path": "calibration.json"}))
            mne.io.RawArray(np.zeros((1, 500)), info, verbose=False).save(path, overwrite=True, verbose=False)
            path.with_name("task_state.json").write_text(json.dumps({"task_key": "oddball_active", "status": "interrupted"}))
            row = discover_recordings("mmn", root)[0]
            self.assertEqual(row["delay_ms"], 18.5)
            self.assertEqual(row["laptop"], "GAIA")
            self.assertEqual(row["status"], "Interrupted")


class SelectorUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        for widget in self.app.topLevelWidgets():
            widget.close()
            widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_natural_sort_checkbox_selection_and_hidden_selection(self):
        with tempfile.TemporaryDirectory() as root:
            p2 = recording(root, "activemmn_post_002_2026-11-08", subject="P2")
            p10 = recording(root, "activemmn_010_2026-11-08", subject="P10")
            rows = discover_recordings("mmn", root, inspect_latency=False)
            dialog = RecordingSelector("mmn", root, auto_scan=False, allow_grand_average=True)
            dialog.model.append_rows(rows)
            dialog.populate_filters()
            dialog.table.sortByColumn(2, Qt.SortOrder.AscendingOrder)
            self.assertEqual(dialog.proxy.index(0, 2).data(), "P2")
            dialog.search.setText("post")
            dialog.select_visible()
            self.assertEqual(dialog.model.checked, {str(p2)})
            dialog.search.setText("P10")
            self.assertIn("1 hidden", dialog.count_label.text())
            dialog.select_visible()
            dialog.search.clear()
            dialog.filters["suffix"].setCurrentIndex(dialog.filters["suffix"].findData("__empty__"))
            self.assertEqual(dialog.proxy.rowCount(), 1)
            dialog.grand_average.setChecked(True)
            dialog.accept_selection()
            self.assertEqual(set(dialog.selection.paths), {str(p2), str(p10)})
            self.assertTrue(dialog.selection.grand_average)

    def test_unavailable_rows_cannot_be_selected(self):
        row = {"path": "/missing_raw.fif", "eligible": False, "issue": "Missing behavior"}
        model = RecordingTableModel([row])
        model.set_checked([row["path"]])
        self.assertEqual(model.checked, set())
        self.assertFalse(model.setData(model.index(0, 0), Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole))

    def test_resting_suffix_pair_is_selectable_and_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as root:
            for suffix in ("pre", "post", "recovery"):
                recording(root, f"restingstate_{suffix}_001_2026-11-08")
            dialog = RecordingSelector("rest", root, auto_scan=False)
            dialog.model.append_rows(discover_recordings("rest", root, inspect_latency=False))
            dialog.populate_filters()
            dialog.select_visible()
            self.assertEqual(dialog.selected_rest_suffix_pair(), ("pre", "post"))
            dialog.rest_comparison.setCurrentIndex(dialog.rest_comparison.findData("recovery"))
            dialog.accept_selection()
            self.assertEqual(dialog.selection.rest_suffix_pair, ("pre", "recovery"))
            dialog.rest_comparison.setCurrentIndex(dialog.rest_comparison.findData("pre"))
            self.assertFalse(dialog.analyze_button.isEnabled())
            dialog.compare_rest.setChecked(False)
            self.assertTrue(dialog.analyze_button.isEnabled())
            dialog.accept_selection()
            self.assertIsNone(dialog.selection.rest_suffix_pair)

    def test_unknown_suffixes_require_explicit_pair_selection(self):
        with tempfile.TemporaryDirectory() as root:
            for suffix in ("baseline", "recovery"):
                recording(root, f"restingstate_{suffix}_001_2026-11-08")
            dialog = RecordingSelector("rest", root, auto_scan=False)
            dialog.model.append_rows(discover_recordings("rest", root, inspect_latency=False))
            dialog.populate_filters()
            dialog.select_visible()
            self.assertFalse(dialog.analyze_button.isEnabled())
            dialog.rest_reference.setCurrentIndex(dialog.rest_reference.findData("baseline"))
            dialog.rest_comparison.setCurrentIndex(dialog.rest_comparison.findData("recovery"))
            self.assertTrue(dialog.analyze_button.isEnabled())
            dialog.accept_selection()
            self.assertEqual(dialog.selection.rest_suffix_pair, ("baseline", "recovery"))

    def test_one_resting_suffix_still_allows_individual_analysis(self):
        with tempfile.TemporaryDirectory() as root:
            recording(root, "restingstate_pre_001_2026-11-08")
            dialog = RecordingSelector("rest", root, auto_scan=False)
            dialog.model.append_rows(discover_recordings("rest", root, inspect_latency=False))
            dialog.populate_filters()
            dialog.select_visible()
            self.assertTrue(dialog.analyze_button.isEnabled())
            self.assertIsNone(dialog.selected_rest_suffix_pair())
            recording(root, "restingstate_post_001_2026-11-08")
            dialog.model.clear()
            dialog.model.append_rows(discover_recordings("rest", root, inspect_latency=False))
            dialog.populate_filters()
            self.assertEqual(dialog.selected_rest_suffix_pair(), ("pre", "post"))

    def test_background_scan_scope_refresh_and_cancel(self):
        with tempfile.TemporaryDirectory() as root:
            path = recording(root, "activemmn_001_2026-11-08", "oddball_behavior.csv")
            behavior(path, "mmn", "active")
            other = recording(root, "activemmn_002_2026-11-08", "oddball_behavior.csv", subject="P03")
            behavior(other, "mmn", "active")
            dialog = RecordingSelector("mmn_behavior", root, search_dir=str(path.parent))
            deadline = time.monotonic() + 5
            while dialog.scanning and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.assertFalse(dialog.scanning)
            self.assertEqual(len(dialog.model.rows), 1)
            self.assertEqual(dialog.model.rows[0]["subject"], "P02")
            dialog.search_all_data()
            deadline = time.monotonic() + 5
            while dialog.scanning and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.assertEqual(len(dialog.model.rows), 2)
            dialog.select_visible()
            dialog.model.set_checked(())
            dialog.refresh()
            deadline = time.monotonic() + 5
            while dialog.scanning and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.assertEqual(dialog.model.checked, set())
            dialog.select_visible()
            dialog.reject()
            self.assertEqual(dialog.selection.paths, ())


class SelectorDispatchTests(unittest.TestCase):
    def test_selected_rest_suffix_pair_reaches_analysis(self):
        import mne_analysis
        with tempfile.TemporaryDirectory() as root, mock.patch(
            "tmda_pav.ui.recording_selector.select_recordings",
            return_value=RecordingSelection(("/recording.fif",), False, root, ("baseline", "followup"))
        ), mock.patch.object(mne_analysis, "run_selected_analyses_with_progress") as run, mock.patch(
            "sys.argv", ["mne_analysis.py", "--rest", "--select", "--database-dir", root]
        ), mock.patch.multiple(mne_analysis, PROTOCOL_DIR=root, DEFAULT_DIR=root, SEARCH_DIR=root,
                              OUTPUT_DIR=root, REST_COMPARISON_SUFFIXES=("pre", "post")):
            mne_analysis.main()
            run.assert_called_once()
            self.assertEqual(mne_analysis.REST_COMPARISON_SUFFIXES, ("baseline", "followup"))

    def test_console_scopes_always_request_selection(self):
        for analysis in ANALYSES:
            if analysis.key == "apply_audio_latency":
                continue
            for scope in ("pick", "session", "database"):
                command = build_analysis_command(analysis, python_executable="python", script_dir="/scripts",
                    database_dir="/Data", output_dir="/derivatives", scope=scope, session_dir="/Data/Lab/P01/S01")
                self.assertIn("--select", command)

    def test_select_overrides_all_and_cancel_runs_nothing(self):
        from tmda_pav.analysis.task_derivatives import run_outcome
        with tempfile.TemporaryDirectory() as root, mock.patch(
            "tmda_pav.ui.recording_selector.select_recordings", return_value=RecordingSelection()
        ) as selector:
            result = run_outcome("mmn_behavior", ["--all", "--select", "--database-dir", root])
            self.assertEqual(result, [])
            self.assertEqual(selector.call_args.args[1], root)

    def test_mmn_uses_same_module_and_cancellation_never_chooses_latest(self):
        import mne_analysis
        with tempfile.TemporaryDirectory() as root, mock.patch(
            "tmda_pav.ui.recording_selector.select_recordings", return_value=RecordingSelection()
        ) as selector, mock.patch.object(mne_analysis, "find_latest_fif") as latest, mock.patch(
            "sys.argv", ["mne_analysis.py", "--database-dir", root, "--select", "--all"]
        ), mock.patch.multiple(mne_analysis, PROTOCOL_DIR=root, DEFAULT_DIR=root, SEARCH_DIR=root
        ):
            mne_analysis.main()
            self.assertTrue(selector.called)
            latest.assert_not_called()

    def test_latency_cli_without_files_uses_selector_and_cancels_safely(self):
        import update_audio_latency
        with mock.patch("tmda_pav.ui.recording_selector.select_recordings", return_value=RecordingSelection()) as selector, mock.patch.object(
            update_audio_latency, "load_laptop_audio_latency"
        ) as calibration:
            update_audio_latency.main(["--database-dir", "/Data", "--laptop-id", "Laptop"])
            selector.assert_called_once()
            calibration.assert_not_called()


if __name__ == "__main__":
    unittest.main()
