# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Reference recovery, provenance, non-destructive output, and Qt inspection."""

import errno
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import mne
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from tmda_pav.analysis.recordings import COLUMNS, discover_recordings, filter_sort_analysis_rows
from tmda_pav.analysis.rereference import inspect_montage, rereference_fif
from tmda_pav.recording.audio_latency_metadata import embed_audio_latency_audit, extract_audio_latency_audit
from tmda_pav.recording.reference_metadata import (
    PREFIX, acquisition_reference_audit, embed_reference_audit, reference_from_info, reference_label,
)


def make_recording(root, *, legacy=False, unknown=False, wrong_reference=False):
    folder = Path(root) / "Lab" / "P01" / "S01" / "activemmn_pre_001_2026-11-19"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "subject_raw.fif"
    timepoints = np.arange(600) / 200
    cz = 5e-6 * np.sin(2 * np.pi * 6 * timepoints)
    left = 3e-6 * np.sin(2 * np.pi * 10 * timepoints)
    right = 2e-6 * np.cos(2 * np.pi * 8 * timepoints)
    frontal = 7e-6 * np.cos(2 * np.pi * 3 * timepoints)
    raw = mne.io.RawArray(np.array([left - cz, right - cz, frontal - cz,
                                    np.ones(600) * 9e-6, np.arange(600) % 7]),
                          mne.create_info(["TP9", "TP10", "Fz", "EOG1", "STI 014"],
                                          200, ["eeg", "eeg", "eeg", "eog", "stim"]),
                          first_samp=200, verbose=False)
    raw.set_montage("standard_1020", on_missing="ignore", verbose=False)
    raw.set_meas_date(datetime(2026, 11, 19, 12, tzinfo=timezone.utc))
    raw.set_annotations(mne.Annotations([.2, 1.], [.1, .5], ["DEV5", "ENV_AUDIO_PLUS_10DB"]))
    raw.info["bads"] = ["Fz"]
    description = "Task: MMN; hardware reference: " + ("TP9" if wrong_reference else "Cz") + "; test data"
    if unknown:
        description = "No reference information"
    elif not legacy:
        description = embed_reference_audit(description, acquisition_reference_audit("Cz"))
    raw.info["description"] = embed_audio_latency_audit(description, {
        "schema_version": 1, "correction_ms": 20., "event_timestamps_corrected": True,
        "application_stage": "recording", "laptop_id": "GAIA"})
    raw.save(path, fmt="double", verbose=False)
    return path, raw, {"Cz": cz, "TP9": left, "TP10": right, "Fz": frontal}


class ReferenceTests(unittest.TestCase):
    def test_cz_recovery_mastoid_average_events_and_other_channels(self):
        with tempfile.TemporaryDirectory() as root:
            path, original, potentials = make_recording(root)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            result = rereference_fif(path, reference_channels=["tp9", "TP10"])
            output = mne.io.read_raw_fif(result["fif_path"], preload=True, verbose=False)
            saved_original = mne.io.read_raw_fif(path, preload=False, verbose=False)
            reference = (potentials["TP9"] + potentials["TP10"]) / 2
            for name in ("Cz", "TP9", "TP10", "Fz"):
                np.testing.assert_allclose(output.get_data(picks=[name])[0], potentials[name] - reference, atol=1e-17)
            np.testing.assert_array_equal(output.get_data(picks=["EOG1", "STI 014"]), original.get_data(picks=["EOG1", "STI 014"]))
            np.testing.assert_array_equal(output.annotations.onset, saved_original.annotations.onset)
            np.testing.assert_array_equal(output.annotations.duration, saved_original.annotations.duration)
            self.assertEqual(list(output.annotations.description), list(original.annotations.description))
            self.assertEqual(output.info["bads"], ["Fz"])
            self.assertEqual(output.first_samp, original.first_samp)
            self.assertEqual(output.info["meas_date"], original.info["meas_date"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            self.assertEqual(extract_audio_latency_audit(output.info["description"]), extract_audio_latency_audit(original.info["description"]))
            summary = inspect_montage(result["fif_path"])
            self.assertEqual(summary["reference"], "mean(TP9, TP10)")
            self.assertEqual(summary["hardware_reference"], "Cz")
            self.assertEqual(result["audit"]["history"][0]["restored_channels"], ["Cz"])
            self.assertEqual(json.loads(Path(result["sidecar_path"]).read_text()), result["audit"])

    def test_roundtrip_to_original_cz_and_history(self):
        with tempfile.TemporaryDirectory() as root:
            path, original, _ = make_recording(root)
            first = rereference_fif(path, reference_channels=["TP9", "TP10"])
            second = rereference_fif(first["fif_path"], reference_channels=["Cz"])
            restored = mne.io.read_raw_fif(second["fif_path"], preload=True, verbose=False)
            np.testing.assert_allclose(restored.get_data(picks=original.ch_names), original.get_data(), atol=1e-17)
            np.testing.assert_allclose(restored.get_data(picks=["Cz"]), 0., atol=1e-17)
            self.assertEqual(len(second["audit"]["history"]), 2)
            self.assertEqual(second["audit"]["hardware_reference"], "Cz")

    def test_average_includes_restored_reference_and_excludes_bads(self):
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root)
            result = rereference_fif(path, reference_channels="average")
            output = mne.io.read_raw_fif(result["fif_path"], preload=True, verbose=False)
            np.testing.assert_allclose(output.get_data(picks=["TP9", "TP10", "Cz"]).mean(axis=0), 0, atol=1e-17)
            self.assertEqual(inspect_montage(result["fif_path"])["reference"], "Average EEG")

    def test_unknown_reference_requires_confirmed_override(self):
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root, unknown=True)
            self.assertEqual(inspect_montage(path)["reference"], "Unknown")
            with self.assertRaisesRegex(ValueError, "unknown"):
                rereference_fif(path, reference_channels=["TP9", "TP10"])
            with self.assertRaisesRegex(ValueError, "confirm"):
                rereference_fif(path, reference_channels=["TP9", "TP10"], source_reference="Cz")
            result = rereference_fif(path, reference_channels=["TP9", "TP10"], source_reference="Cz", confirm_source_reference=True)
            self.assertEqual(result["audit"]["hardware_reference"], "Cz")

    def test_old_incorrect_tp9_label_can_be_corrected_explicitly(self):
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root, legacy=True, wrong_reference=True)
            self.assertEqual(inspect_montage(path)["reference"], "TP9")
            result = rereference_fif(path, reference_channels=["TP9", "TP10"], source_reference="Cz", confirm_source_reference=True)
            self.assertEqual(result["audit"]["history"][0]["stored_reference"], ["TP9"])
            self.assertEqual(inspect_montage(result["fif_path"])["hardware_reference"], "Cz")

    def test_arbitrary_missing_and_bad_reference_are_refused(self):
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root)
            for refs in (["Oz"], ["EOG1"], ["Fz"], ["TP9", "tp9"], []):
                with self.subTest(refs=refs), self.assertRaises(ValueError):
                    rereference_fif(path, reference_channels=refs)
            self.assertEqual(list(path.parent.glob("*_ref-*_raw.fif")), [])

    def test_output_names_are_unique_and_existing_files_are_not_replaced(self):
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root)
            first = rereference_fif(path, reference_channels=["TP9"])
            second = rereference_fif(path, reference_channels=["TP9"])
            self.assertNotEqual(first["fif_path"], second["fif_path"])
            for output in (path, first["fif_path"]):
                with self.assertRaises(FileExistsError):
                    rereference_fif(path, reference_channels=["TP9"], output_path=output)

    def test_export_supports_filesystems_without_hardlinks(self):
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root)
            with patch("tmda_pav.analysis.rereference.os.link", side_effect=OSError(errno.ENOTSUP, "No hardlinks")):
                result = rereference_fif(path, reference_channels=["TP9", "TP10"])
            self.assertTrue(Path(result["fif_path"]).is_file())
            self.assertEqual(inspect_montage(result["fif_path"])["reference"], "mean(TP9, TP10)")

    def test_legacy_software_or_corrupt_audit_are_not_assumed_hardware_referenced(self):
        self.assertEqual(reference_from_info({"description": "Hardware reference: Cz;", "custom_ref_applied": 1})["reference"], "Unknown")
        self.assertEqual(reference_from_info({"description": "Hardware reference: Cz;\n" + PREFIX + "broken"})["reference"], "Unknown")
        self.assertEqual(reference_from_info({"description": "Hardware reference: TP9 (left mastoid);"})["reference"], "TP9")
        self.assertEqual(reference_label(["TP10", "TP9"]), "mean(TP9, TP10)")

    def test_reference_discovery_and_filtering(self):
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root)
            rereference_fif(path, reference_channels=["TP9", "TP10"])
            rows = discover_recordings("eeg_montage", root)
            self.assertEqual({row["reference"] for row in rows}, {"Cz", "mean(TP9, TP10)"})
            filtered = filter_sort_analysis_rows(rows, filters={"reference": "Cz"})
            self.assertEqual([row["path"] for row in filtered], [str(path)])


class ReferenceUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, predicate):
        until = time.monotonic() + 10
        while not predicate() and time.monotonic() < until:
            QTest.qWait(10)
        self.assertTrue(predicate())

    def test_inspector_confirmation_async_save_and_recovery(self):
        from tmda_pav.ui.eeg_reference import EEGReferenceDialog
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root, legacy=True, wrong_reference=True)
            dialog = EEGReferenceDialog([str(path)])
            dialog.show()
            self.wait_for(lambda: dialog.montage is not None and not dialog.busy)
            self.assertFalse(dialog.save.isEnabled())
            dialog.override.setChecked(True)
            dialog.source_reference.setText("Cz")
            dialog.confirm.setChecked(True)
            self.assertTrue(dialog.save.isEnabled())
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                dialog.save_copy()
            self.wait_for(lambda: len(dialog.outputs) == 1 and not dialog.busy)
            self.assertEqual(inspect_montage(dialog.outputs[0]["fif_path"])["reference"], "mean(TP9, TP10)")
            self.assertTrue(dialog.files.isEnabled())
            dialog.reject()
            dialog.pool.waitForDone()

    def test_shared_table_has_filterable_reference_column(self):
        from tmda_pav.ui.recording_selector import RecordingSelector
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = make_recording(root)
            rereference_fif(path, reference_channels=["TP9", "TP10"])
            dialog = RecordingSelector("mmn", root, auto_scan=False)
            dialog.model.append_rows(discover_recordings("mmn", root))
            dialog.populate_filters()
            combo = dialog.filters["reference"]
            combo.setCurrentIndex(combo.findData("Cz"))
            self.assertEqual(dialog.proxy.rowCount(), 1)
            self.assertEqual(dialog.proxy.index(0, COLUMNS.index("reference") + 1).data(), "Cz")
            dialog.reject()


if __name__ == "__main__":
    unittest.main()
