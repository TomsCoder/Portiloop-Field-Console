# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Block randomization and cross-device balancing for experiment sequences."""

from __future__ import annotations

import collections
import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tmda_pav.config.sequencer import (
    clean_block_label,
    load_order_events,
    load_sequence_protocol,
    randomized_step_order,
    resolve_sequence_order,
    save_sequence_protocol,
    validate_sequence_protocol,
    williams_orders,
)


def _steps():
    return [
        {"task_key": "rest"},
        {"task_key": "active", "block": "A"},
        {"task_key": "passive", "block": "A"},
        {"task_key": "sl", "block": "A"},
        {"task_key": "rest", "suffix": "post"},
    ]


class BlockOrderTests(unittest.TestCase):
    def test_block_labels_are_normalised_and_validated(self):
        self.assertEqual(clean_block_label("  a "), "A")
        self.assertEqual(clean_block_label(""), "")
        with self.assertRaises(ValueError):
            clean_block_label("bad/label")

    def test_williams_square_balances_positions(self):
        for size in (2, 3, 4, 5):
            rows = williams_orders(size)
            self.assertEqual(len(rows), size if size % 2 == 0 else 2 * size)
            for position in range(size):
                counts = collections.Counter(row[position] for row in rows)
                self.assertEqual(len(set(counts.values())), 1)
                self.assertEqual(set(counts), set(range(size)))

    def test_random_mode_is_reproducible_and_keeps_fixed_steps(self):
        steps = _steps()
        first = randomized_step_order(steps, "S01")
        self.assertEqual(first, randomized_step_order(steps, "S01"))
        self.assertEqual((first[0], first[-1]), (0, 4))
        self.assertEqual(sorted(first[1:4]), [1, 2, 3])
        self.assertEqual(randomized_step_order(steps, ""), list(range(5)))

    def test_off_mode_keeps_saved_order(self):
        order, notes = resolve_sequence_order(_steps(), mode="off", session_id="S01")
        self.assertEqual(order, list(range(5)))
        self.assertEqual(notes, [])

    def test_balanced_assignment_is_even_across_devices_and_reused(self):
        steps = _steps()
        with tempfile.TemporaryDirectory() as shared:
            rows = collections.Counter()
            for index in range(12):
                device = f"Laptop{index % 3}"
                with mock.patch("platform.node", return_value=device):
                    _order, notes = resolve_sequence_order(
                        steps, mode="latin", session_id=f"S{index:02d}",
                        sequence_name="Study", shared_dir=shared, commit=True,
                    )
                rows[notes[0]["row"]] += 1
            self.assertEqual(sorted(rows.values()), [2] * 6)
            events = load_order_events(shared)
            self.assertEqual(len(events), 12)
            self.assertEqual(len({event["computer_name"] for event in events}), 3)

            again, notes = resolve_sequence_order(
                steps, mode="latin", session_id="S05",
                sequence_name="Study", shared_dir=shared, commit=True,
            )
            self.assertEqual(notes[0]["source"], "recorded")
            self.assertEqual(len(load_order_events(shared)), 12)
            preview, _ = resolve_sequence_order(
                steps, mode="latin", session_id="S05", sequence_name="Study", shared_dir=shared,
            )
            self.assertEqual(again, preview)

    def test_preview_does_not_record(self):
        with tempfile.TemporaryDirectory() as shared:
            resolve_sequence_order(_steps(), mode="all", session_id="S01",
                                   sequence_name="Study", shared_dir=shared)
            self.assertEqual(load_order_events(shared), [])

    def test_protocol_round_trip_keeps_blocks_and_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sequence.json")
            save_sequence_protocol(path, {
                "name": "Study", "steps": _steps(), "randomization": {"mode": "latin"},
            })
            loaded = load_sequence_protocol(path)
            self.assertEqual(loaded["randomization"], {"mode": "latin"})
            self.assertEqual([step.get("block", "") for step in loaded["steps"]],
                             ["", "A", "A", "A", ""])
            with open(path, encoding="utf-8") as handle:
                self.assertNotIn("block", json.load(handle)["steps"][0])

    def test_all_orders_rejects_large_blocks(self):
        steps = [{"task_key": "sl", "block": "A"} for _ in range(7)]
        with self.assertRaises(ValueError):
            validate_sequence_protocol({"name": "x", "steps": steps, "randomization": {"mode": "all"}})


try:
    from PySide6.QtWidgets import QApplication
    from tmda_pav.ui.sequencer import ExperimentSequenceEditor
except ImportError:
    ExperimentSequenceEditor = None


@unittest.skipIf(ExperimentSequenceEditor is None, "PySide6 is not installed")
class SequenceEditorBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_editor_shows_and_runs_session_order(self):
        with tempfile.TemporaryDirectory() as shared:
            editor = ExperimentSequenceEditor(
                default_directory=os.path.join(shared, "protocols", "sequences"),
                shared_dir_provider=lambda: shared,
            )
            editor.set_protocol({"name": "Study", "steps": _steps(), "randomization": {"mode": "latin"}})
            editor.set_order_session("S07")
            expected, _ = resolve_sequence_order(
                editor.protocol()["steps"], mode="latin", session_id="S07",
                sequence_name="Study", shared_dir=shared,
            )
            run = editor.run_protocol("S07", commit=True)
            self.assertEqual(run["block_order"]["saved_positions"], [index + 1 for index in expected])
            self.assertEqual([step["task_key"] for step in run["steps"]],
                             [_steps()[index]["task_key"] for index in expected])
            self.assertEqual(len(load_order_events(shared)), 1)
            # Row 1 in session view is the step that runs second.
            self.assertEqual(editor._display_to_saved(1), expected[1])
            editor.session_order_check.setChecked(False)
            self.assertEqual(editor._display_to_saved(1), 1)
            self.assertEqual(editor._display_to_run(expected[1]), 1)

    def test_set_block_for_selection_enables_balancing(self):
        with tempfile.TemporaryDirectory() as shared:
            editor = ExperimentSequenceEditor(
                default_directory=os.path.join(shared, "protocols", "sequences"),
                shared_dir_provider=lambda: shared,
            )
            editor.set_protocol({"name": "Study", "steps": [
                {"task_key": "active"}, {"task_key": "passive"},
            ]})
            self.assertEqual(editor.randomization_mode(), "off")
            editor.step_list.selectAll()
            editor.block_combo.setEditText("b")
            editor.set_block_for_selection()
            self.assertEqual([step["block"] for step in editor.steps], ["B", "B"])
            self.assertEqual(editor.randomization_mode(), "latin")

    def test_task_list_grows_with_content(self):
        with tempfile.TemporaryDirectory() as shared:
            editor = ExperimentSequenceEditor(
                default_directory=os.path.join(shared, "protocols", "sequences"),
            )
            editor.set_protocol({"name": "Study", "steps": _steps()[:2]})
            short = editor.step_list.height()
            editor.set_protocol({"name": "Study", "steps": _steps() * 2})
            self.assertGreater(editor.step_list.height(), short)


class FreshAudioScanTests(unittest.TestCase):
    def test_scan_uses_child_process_output(self):
        from tmda_pav.audio import output

        payload = {"outputs": [[{"name": "Earbuds", "label": "Earbuds", "library": "ptb"}], "Psychtoolbox", ""],
                   "inputs": [[], ""]}
        completed = subprocess.CompletedProcess([], 0, stdout="noise\n" + json.dumps(payload) + "\n", stderr="")
        with mock.patch("subprocess.run", return_value=completed) as run:
            outputs, inputs = output.scan_audio_devices_fresh()
        self.assertIn("--scan-devices-json", run.call_args.args[0])
        self.assertEqual(outputs[0][0]["name"], "Earbuds")
        self.assertEqual(inputs, ([], ""))

    def test_scan_falls_back_in_process_when_child_fails(self):
        from tmda_pav.audio import output

        with mock.patch("subprocess.run", side_effect=OSError("no python")), \
                mock.patch.object(output, "query_audio_output_devices", return_value=([], "", "x")), \
                mock.patch.object(output, "query_audio_input_devices", return_value=([], "y")):
            self.assertEqual(output.scan_audio_devices_fresh(), (([], "", "x"), ([], "y")))


if __name__ == "__main__":
    unittest.main()
