# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Suffix pairing must never infer condition from recording iteration."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from tmda_pav.analysis.rest_comparison import comparison_metrics, pair_rest_recordings, save_rest_suffix_comparison


def result(suffix, iteration, *, subject="P01", session="S01", environment="Lab", power=10.):
    return {"environment": environment, "subject": subject, "session": session,
            "suffix": suffix, "run_number": iteration, "label": f"{subject}_{suffix}_{iteration}",
            "fif_path": f"/Data/{environment}/{subject}/{session}/restingstate_{suffix}_{iteration:03d}_2026-11-08/raw.fif",
            "ratio": power / 10, "ratio_valid": True,
            "summary_metrics": {"Fz__theta_power_uV2": power, "Pz__alpha_power_uV2": 20., "fit_valid": True}}


class RestPairingTests(unittest.TestCase):
    def test_suffixes_override_iteration_numbers_and_input_order(self):
        before, after = result("pre", 9), result("post", 1)
        irrelevant = result("other", 2)
        pairs, audit = pair_rest_recordings([after, irrelevant, before])
        self.assertEqual(pairs, [(before, after)])
        self.assertEqual(audit.iloc[0]["status"], "paired")

    def test_same_iteration_is_allowed_with_different_suffixes(self):
        pairs, _ = pair_rest_recordings([result("pre", 1), result("post", 1)])
        self.assertEqual(len(pairs), 1)

    def test_custom_suffixes_and_direction(self):
        a, b = result("baseline", 4, power=10.), result("recovery", 2, power=15.)
        pairs, _ = pair_rest_recordings([b, a], ("baseline", "recovery"))
        metrics = comparison_metrics(*pairs[0], ("baseline", "recovery"))
        key = "reference_baseline__comparison_recovery__Fz__theta_power_uV2"
        self.assertEqual(metrics[key + "__comparison_minus_reference"], 5.)
        self.assertEqual(metrics[key + "__percent_change"], 50.)
        reversed_metrics = comparison_metrics(b, a, ("recovery", "baseline"))
        self.assertEqual(reversed_metrics[key.replace("reference_baseline__comparison_recovery", "reference_recovery__comparison_baseline") + "__comparison_minus_reference"], -5.)
        self.assertFalse(any("fit_valid" in column for column in metrics))

    def test_does_not_pair_across_subject_environment_or_session(self):
        a = result("pre", 1)
        for different in ({"subject": "P02"}, {"environment": "Field"}, {"session": "S02"}):
            pairs, audit = pair_rest_recordings([a, result("post", 2, **different)])
            self.assertEqual(pairs, [])
            self.assertTrue(audit["status"].str.contains("missing").all())

    def test_legacy_runs_are_not_assumed_to_be_pre_and_post(self):
        pairs, audit = pair_rest_recordings([result("", 1), result("", 2)])
        self.assertEqual(pairs, [])
        self.assertIn("missing_reference", audit.iloc[0]["status"])

    def test_duplicate_suffixes_are_reported_not_silently_picked(self):
        pairs, audit = pair_rest_recordings([result("pre", 1), result("pre", 5), result("post", 3)])
        self.assertEqual(pairs, [])
        self.assertEqual(audit.iloc[0]["status"], "ambiguous_reference")
        self.assertEqual(len(json.loads(audit.iloc[0]["reference_files"])), 2)

    def test_identical_suffixes_rejected_and_missing_or_zero_values_are_nan(self):
        with self.assertRaises(ValueError):
            pair_rest_recordings([], ("pre", "pre"))
        first, second = result("pre", 2, power=0), result("post", 1)
        second["summary_metrics"]["new_measure"] = 3.
        metrics = comparison_metrics(first, second, ("pre", "post"))
        self.assertTrue(np.isnan(metrics["reference_pre__comparison_post__Fz__theta_power_uV2__percent_change"]))
        self.assertTrue(np.isnan(metrics["reference_pre__comparison_post__new_measure__comparison_minus_reference"]))

    def test_exports_are_suffix_named_subject_wide_and_include_failed_pairing(self):
        sources = [result("pre", 8), result("post", 1, power=15), result("pre", 2, subject="P02")]
        with tempfile.TemporaryDirectory() as root:
            plot = save_rest_suffix_comparison(sources, root, ["Fz", "Pz"], {"theta": (4, 8), "alpha": (8, 13)})
            self.assertIn("suffix_pre_vs_suffix_post", plot)
            self.assertTrue(Path(plot).is_file())
            self.assertTrue(Path(plot).with_suffix(".svg").is_file())
            table = pd.read_csv(Path(root) / "all_subjects_rest_suffix_pre_vs_suffix_post_changes_wide.csv")
            self.assertEqual(list(table.subject), ["P01"])
            key = next(key for key in table if key.endswith("Fz__theta_power_uV2__comparison_minus_reference"))
            self.assertEqual(table.iloc[0][key], 5)
            audit = pd.read_csv(Path(root) / "rest_suffix_pre_vs_suffix_post_pairing.csv")
            self.assertEqual(audit.loc[audit.subject.eq("P02"), "status"].iloc[0], "missing_comparison")
            self.assertTrue(any(key.startswith("rest_comparison__") for key in sources[1]["summary_metrics"]))
            again = comparison_metrics(sources[0], sources[1], ("pre", "post"))
            self.assertFalse(any("rest_comparison__" in key for key in again))

    def test_batch_keeps_selected_pair_in_manifest_and_changes_in_canonical_summary(self):
        import mne_analysis
        with tempfile.TemporaryDirectory() as root:
            sources = [result("baseline", 9), result("recovery", 1, power=15.)]
            for row in sources:
                row["fif_path"] = root + row["fif_path"][5:]
            with mock.patch.multiple(mne_analysis, PROTOCOL_DIR=root, OUTPUT_DIR=root + "/out"), mock.patch.object(
                mne_analysis, "run_rest_analysis", side_effect=sources
            ):
                run, _ = mne_analysis.execute_analysis_run([row["fif_path"] for row in sources], rest=True,
                                                          analysis_key="rest", rest_suffix_pair=("baseline", "recovery"))
            self.assertEqual(run.errors, [])
            manifest = json.loads((Path(run.path) / "analysis_run.json").read_text())
            self.assertEqual(manifest["settings"]["rest_comparison_suffixes"], ["baseline", "recovery"])
            table = pd.read_csv(Path(run.path) / "subjects_summary.csv")
            columns = [key for key in table if "rest_comparison__" in key and key.endswith("Fz__theta_power_uV2__comparison_minus_reference")]
            self.assertEqual(len(columns), 1)
            self.assertEqual(table.iloc[0][columns[0]], 5)

    def test_comparison_can_be_disabled(self):
        import mne_analysis
        with tempfile.TemporaryDirectory() as root, mock.patch.object(mne_analysis, "OUTPUT_DIR", root):
            self.assertIsNone(mne_analysis.save_all_rest_comparison([result("pre", 1)], suffix_pair=None))
            self.assertFalse(any("pairing" in path.name for path in Path(root).iterdir()))


if __name__ == "__main__":
    unittest.main()
