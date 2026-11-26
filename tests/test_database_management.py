# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Tests for collision-safe recording identity corrections."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest

from tmda_pav.config.database_management import (
    HISTORY_FILENAME,
    inspect_recording_folder,
    plan_recording_relocation,
    relocate_recording,
)


class DatabaseManagementTests(unittest.TestCase):
    def _make_recording(self, database_dir: str) -> tuple[str, str]:
        run_name = "pvt_pre_002_2026-10-01"
        run_dir = os.path.join(database_dir, "Lab", "P01", "S01", run_name)
        os.makedirs(run_dir)
        state = {
            "schema_version": 1,
            "task_key": "pvt",
            "status": "completed",
            "extra": {
                "suffix": "pre",
                "run_name": run_name,
                "run_number": 2,
            },
            "checkpoints": [
                {
                    "files": {
                        "fif": os.path.join(
                            run_dir,
                            "P01_S01_pvt_pre_002_2026-10-01_raw.fif",
                        )
                    }
                }
            ],
        }
        with open(os.path.join(run_dir, "task_state.json"), "w", encoding="utf-8") as f:
            json.dump(state, f)
        metadata = {
            "environment_id": "Lab",
            "subject_id": "P01",
            "session_id": "S01",
            "suffix": "pre",
            "run_name": run_name,
            "run_number": 2,
            "nested": {"source_run_directory": run_dir},
        }
        with open(os.path.join(run_dir, "pvt_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f)
        old_stem = "P01_S01_pvt_pre_002_2026-10-01"
        with open(os.path.join(run_dir, f"{old_stem}_raw.fif"), "wb") as f:
            f.write(b"test")

        sqlite_path = os.path.join(run_dir, "pvt_eeg_live.sqlite3")
        with sqlite3.connect(sqlite_path) as connection:
            connection.execute(
                "CREATE TABLE metadata (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)"
            )
            for key, value in metadata.items():
                connection.execute(
                    "INSERT INTO metadata(key, value_json) VALUES (?, ?)",
                    (key, json.dumps(value)),
                )
            connection.execute(
                "CREATE TABLE checkpoints (checkpoint_id INTEGER PRIMARY KEY, extra_json TEXT)"
            )
            connection.execute(
                "INSERT INTO checkpoints(extra_json) VALUES (?)",
                (json.dumps({"path": os.path.join(run_dir, f"{old_stem}_raw.fif")}),),
            )
        return run_dir, run_name

    def test_relocates_run_and_updates_names_json_sqlite_and_history(self):
        with tempfile.TemporaryDirectory() as database_dir:
            source_dir, _run_name = self._make_recording(database_dir)
            inspected = inspect_recording_folder(database_dir, source_dir)
            self.assertEqual(inspected.suffix, "pre")
            self.assertEqual(inspected.iteration, 2)

            plan = plan_recording_relocation(
                database_dir,
                source_dir,
                environment_id="Field",
                subject_id="P02",
                session_id="Followup",
                suffix="post",
            )
            result = relocate_recording(plan)

            destination = os.path.join(
                database_dir,
                "Field",
                "P02",
                "Followup",
                "pvt_post_002_2026-10-01",
            )
            self.assertEqual(result.destination_path, destination)
            self.assertFalse(os.path.exists(source_dir))
            self.assertTrue(os.path.isdir(destination))
            new_stem = "P02_Followup_pvt_post_002_2026-10-01"
            self.assertTrue(os.path.isfile(os.path.join(destination, f"{new_stem}_raw.fif")))

            with open(os.path.join(destination, "pvt_metadata.json"), encoding="utf-8") as f:
                metadata = json.load(f)
            self.assertEqual(metadata["environment_id"], "Field")
            self.assertEqual(metadata["subject_id"], "P02")
            self.assertEqual(metadata["session_id"], "Followup")
            self.assertEqual(metadata["suffix"], "post")
            self.assertEqual(metadata["run_name"], "pvt_post_002_2026-10-01")
            self.assertEqual(metadata["nested"]["source_run_directory"], destination)

            with open(os.path.join(destination, "task_state.json"), encoding="utf-8") as f:
                state = json.load(f)
            self.assertEqual(state["extra"]["suffix"], "post")
            self.assertEqual(state["extra"]["run_name"], "pvt_post_002_2026-10-01")
            self.assertIn(new_stem, state["checkpoints"][0]["files"]["fif"])

            sqlite_path = os.path.join(destination, "pvt_eeg_live.sqlite3")
            with sqlite3.connect(sqlite_path) as connection:
                subject = json.loads(
                    connection.execute(
                        "SELECT value_json FROM metadata WHERE key='subject_id'"
                    ).fetchone()[0]
                )
                checkpoint = json.loads(
                    connection.execute(
                        "SELECT extra_json FROM checkpoints"
                    ).fetchone()[0]
                )
            self.assertEqual(subject, "P02")
            self.assertIn(new_stem, checkpoint["path"])
            self.assertTrue(os.path.isfile(os.path.join(destination, HISTORY_FILENAME)))
            self.assertFalse(result.warnings)

    def test_rejects_session_folder_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as database_dir:
            source_dir, _run_name = self._make_recording(database_dir)
            with self.assertRaisesRegex(ValueError, "task-run folder"):
                inspect_recording_folder(database_dir, os.path.dirname(source_dir))

            destination = os.path.join(
                database_dir,
                "Field",
                "P02",
                "S02",
                "pvt_post_002_2026-10-01",
            )
            os.makedirs(destination)
            with self.assertRaises(FileExistsError):
                plan_recording_relocation(
                    database_dir,
                    source_dir,
                    environment_id="Field",
                    subject_id="P02",
                    session_id="S02",
                    suffix="post",
                )


if __name__ == "__main__":
    unittest.main()
