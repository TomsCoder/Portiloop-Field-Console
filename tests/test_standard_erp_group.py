# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Participant weighting and condition-aware grand-average P1-N1-P2 traces."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import t

from tmda_pav.analysis.standard_erp_group import group_standard_erp_traces, finalize_standard_erp


def result(subject, value, *, suffix="pre", run=1, reference="TP9", times=None):
    times = np.arange(-200., 601., 4.) if times is None else np.asarray(times, dtype=float)
    return {"subject": subject, "environment": "Lab", "session": "S01", "task_name": "activemmn",
            "mode": "Active", "reference": reference, "suffix": suffix, "summary_metrics": {},
            "source_path": f"/Data/Lab/{subject}/S01/activemmn_{suffix}_{run:03d}_2026-11-23/test_raw.fif",
            "_group_erp": {"times_ms": times,
                           "curves": {"Standards": np.full(len(times), float(value)),
                                      "DEV5": np.full(len(times), float(value + 1)),
                                      "All stimuli pooled": np.full(len(times), float(value + 2))},
                           "retained_trials": {"Standards": 100, "DEV5": 20, "All stimuli pooled": 120},
                           "cluster": ("Fz", "Cz", "FC1", "FC2"),
                           "montage": (("Fz", "eeg"), ("Cz", "eeg"), ("FC1", "eeg"), ("FC2", "eeg")),
                           "windows_ms": {"P1": [30., 80.], "N1": [80., 150.], "P2": [150., 250.]}}}


class StandardGroupTests(unittest.TestCase):
    def test_repeats_are_averaged_before_equal_participant_weighting(self):
        a, repeat, b = result("A", 0), result("A", 2, run=2), result("B", 9)
        repeat["_group_erp"]["retained_trials"]["Standards"] = 10000
        table, subjects, membership, _ = group_standard_erp_traces([a, repeat, b])
        standards = table[table.condition.eq("Standards")]
        np.testing.assert_allclose(standards.mean_uV, 5.)  # mean(mean(0,2),9), not mean(0,2,9).
        self.assertTrue(standards.subjects.eq(2).all())
        self.assertTrue(standards.recordings.eq(3).all())
        expected_margin = t.ppf(.975, 1) * 4
        np.testing.assert_allclose(standards.ci95_low_uV, 5 - expected_margin)
        self.assertTrue(membership.status.eq("included").all())
        self.assertTrue(subjects.loc[subjects.subject.eq("A"), "recordings"].eq(2).all())

    def test_conditions_and_suffixes_keep_their_own_available_participants(self):
        table, _, _, _ = group_standard_erp_traces([result("A", 1), result("B", 3), result("A", 7, suffix="post")])
        self.assertEqual(set(table.condition), {"Standards", "DEV5", "All stimuli pooled"})
        self.assertEqual(set(table.suffix), {"pre", "post"})
        self.assertTrue(table.loc[table.suffix.eq("pre"), "subjects"].eq(2).all())
        post = table[table.suffix.eq("post")]
        self.assertTrue(post.subjects.eq(1).all())
        self.assertTrue(post.ci95_low_uV.isna().all())

    def test_references_modes_and_montages_are_not_pooled(self):
        a, b, c = result("A", 1), result("B", 3, reference="Cz"), result("C", 5)
        c["mode"] = "Passive"
        table, _, _, contexts = group_standard_erp_traces([a, b, c])
        self.assertEqual(len(contexts), 3)
        self.assertTrue(table.subjects.eq(1).all())
        d = result("D", 8)
        d["_group_erp"]["cluster"] = ("Fz", "FC1", "FC2")
        _, _, _, contexts = group_standard_erp_traces([a, d])
        self.assertEqual(len(contexts), 2)

    def test_alignment_uses_common_support_without_extrapolation(self):
        a = result("A", 1)
        b = result("B", 3, times=np.arange(-196, 597, 8))
        table, _, _, _ = group_standard_erp_traces([a, b])
        self.assertEqual(table.time_ms.min(), -196.)
        self.assertEqual(table.time_ms.max(), 596.)
        self.assertEqual(np.diff(table[table.condition.eq("Standards")].time_ms).min(), 8.)

    def test_invalid_curves_duplicates_and_unidentified_participants_are_audited(self):
        a, b, unknown = result("A", 1), result("B", 3), result("unidentified_abc", 1000)
        b["_group_erp"]["curves"]["DEV5"][30] = np.nan
        table, _, membership, _ = group_standard_erp_traces([a, a, b, unknown])
        self.assertTrue(table.loc[table.condition.eq("Standards"), "subjects"].eq(2).all())
        self.assertTrue(table.loc[table.condition.eq("DEV5"), "subjects"].eq(1).all())
        self.assertEqual(set(membership.status), {"included", "duplicate input", "invalid curve/time axis", "unidentified participant"})

    def test_finalizer_exports_png_svg_data_and_provenance(self):
        results = [result("A", 1), result("B", 3), result("A", 2, suffix="post")]
        with tempfile.TemporaryDirectory() as folder:
            finalize_standard_erp(results, folder)
            self.assertEqual(len(list(Path(folder).glob("*.png"))), 1)
            self.assertEqual(len(list(Path(folder).glob("*.svg"))), 1)
            for name in ("group_p1_n1_p2_waveforms.csv", "group_p1_n1_p2_subject_waveforms.csv", "group_p1_n1_p2_membership.csv", "group_p1_n1_p2_contexts.json"):
                self.assertTrue((Path(folder) / name).is_file())
            self.assertTrue(Path(results[0]["group_figure_path"]).is_file())
            self.assertTrue(results[0]["summary_metrics"]["group_average_created"])

    def test_single_recording_does_not_create_redundant_group_figure(self):
        with tempfile.TemporaryDirectory() as folder:
            finalize_standard_erp([result("A", 1)], folder)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_batch_launcher_calls_the_new_finalizer(self):
        from tmda_pav.analysis.task_derivatives import OUTCOMES, run_outcome
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for subject in ("A", "B"):
                path = Path(folder) / "Lab" / subject / "S01" / "activemmn_pre_001_2026-11-23" / "test_raw.fif"
                path.parent.mkdir(parents=True)
                path.touch()
                paths.append(str(path))
            def analyze(path, *args, **kwargs):
                row = result(Path(path).parents[2].name, 1)
                row.update(source_path=path, figure_path="placeholder.png")
                return row
            with patch.dict(OUTCOMES, {"mmn_standard_erp": replace(OUTCOMES["mmn_standard_erp"], analyze=analyze)}):
                results = run_outcome("mmn_standard_erp", [*paths, "--database-dir", folder])
            self.assertEqual(len(results), 2)
            self.assertTrue(Path(results[0]["group_figure_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
