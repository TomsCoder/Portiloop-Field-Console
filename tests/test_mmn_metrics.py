# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Known-response MMN behavioral sensitivity and paired-ERP consistency."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import mne
import numpy as np
import pandas as pd
from scipy.stats import norm

from tmda_pav.analysis.mmn_behavior import compute_mmn_behavior, analyze_mmn_behavior
from tmda_pav.analysis.mmn_stability import compute_mmn_stability, save_mmn_stability
from tmda_pav.analysis.mmn_trials import mmn_event_spec, event_blocks
from tmda_pav.analysis.task_derivatives import OUTCOMES, _discover_sources, run_outcome


def behavior_fixture(directory):
    rows = []
    for block in (1, 2):
        start = (block - 1) * 20.
        for i, onset in enumerate(np.arange(5) * .6):
            deviant = i in (1, 3)
            hit = deviant and (i == 1 or block == 2)
            rows.append({"stim_type": "dev5" if deviant else "standard",
                         "is_deviant": str(deviant), "is_habituation": "False",
                         "actual_onset_lsl": start + onset, "block_idx": block,
                         "outcome": "hit" if hit else ("miss" if deviant else "NA"),
                         "rt_sec": .3 if hit else np.nan,
                         "response_time_lsl": start + onset + .3 if hit else np.nan})
    path = os.path.join(directory, "oddball_behavior.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame({"false_alarm_time_lsl": [.25, .3, 5.]}).to_csv(os.path.join(directory, "oddball_false_alarms.csv"), index=False)
    return path


def erp_fixture(n_pairs=48):
    fs = 250.
    times = np.arange(201) / fs - .2
    shape = -np.exp(-.5 * ((times - .2) / .025) ** 2) + .5 * np.exp(-.5 * ((times - .3) / .025) ** 2)
    rng = np.random.default_rng(7)
    waveforms, events, blocks = [], [], []
    for pair in range(n_pairs):
        block = 1 if pair < n_pairs // 2 else 2
        for code in (1, 4):
            values = rng.normal(0, .3, (4, len(times)))
            if code == 4:
                values += shape * (3 if block == 1 else 1)
            waveforms.append(values * 1e-6)
            events.append([len(events) * 300 + 100, 0, code])
            blocks.append(block)
    info = mne.create_info(["Fz", "Cz", "FC1", "FC2"], fs, "eeg")
    ids = {"STANDARD": 1, "DEV5": 4}
    events = np.asarray(events)
    epochs = mne.EpochsArray(np.asarray(waveforms), info, events, tmin=-.2, event_id=ids, baseline=(-.2, 0), verbose=False)
    return epochs, events, ids, np.asarray(blocks)


class MMNBehaviorTests(unittest.TestCase):
    def test_trial_based_false_alarms_dprime_and_per_block_scores(self):
        with tempfile.TemporaryDirectory() as root:
            table = compute_mmn_behavior(behavior_fixture(root))
        overall = table[(table["scope"] == "overall") & (table["condition"] == "all_deviants")].iloc[0]
        self.assertEqual(overall["hits"], 3)
        self.assertEqual(overall["deviant_trials"], 4)
        self.assertEqual(overall["standard_trials"], 6)
        self.assertEqual(overall["false_alarm_trials"], 1)
        self.assertEqual(overall["false_alarm_presses"], 3)
        self.assertEqual(overall["unassigned_false_alarm_presses"], 1)
        self.assertAlmostEqual(overall["d_prime"], norm.ppf(3.5 / 5) - norm.ppf(1.5 / 7))
        self.assertAlmostEqual(overall["mean_hit_rt_ms"], 300)
        blocks = table[(table["scope"] == "block") & (table["condition"] == "all_deviants")]
        np.testing.assert_allclose(blocks["hit_rate"], [.5, 1.])
        self.assertTrue(np.isfinite(blocks["d_prime"]).all())

    def test_missing_false_alarm_log_does_not_assume_zero(self):
        with tempfile.TemporaryDirectory() as root:
            path = behavior_fixture(root)
            os.unlink(os.path.join(root, "oddball_false_alarms.csv"))
            table = compute_mmn_behavior(path)
        self.assertTrue(table["d_prime"].isna().all())
        self.assertTrue(table["false_alarm_rate"].isna().all())
        self.assertTrue(table["hit_rate"].notna().all())

    def test_keypress_fallback_removes_hits_and_ignores_repeated_false_presses(self):
        with tempfile.TemporaryDirectory() as root:
            path = behavior_fixture(root)
            os.unlink(os.path.join(root, "oddball_false_alarms.csv"))
            frame = pd.read_csv(path)
            presses = list(frame.loc[frame["outcome"].eq("hit"), "response_time_lsl"]) + [.25, .3, 5.]
            pd.DataFrame({"press_time_lsl": presses}).to_csv(os.path.join(root, "oddball_keypresses.csv"), index=False)
            table = compute_mmn_behavior(path)
            row = table[table["scope"].eq("overall")].iloc[0]
            self.assertEqual(row["false_alarm_trials"], 1)
            self.assertEqual(row["false_alarm_presses"], 3)
            self.assertTrue(row["dprime_valid"])

    def test_zero_false_alarms_and_all_hits_stay_finite(self):
        with tempfile.TemporaryDirectory() as root:
            path = behavior_fixture(root)
            frame = pd.read_csv(path)
            frame.loc[frame["is_deviant"], "outcome"] = "hit"
            frame.to_csv(path, index=False)
            pd.DataFrame({"time": []}).to_csv(os.path.join(root, "oddball_false_alarms.csv"), index=False)
            table = compute_mmn_behavior(path)
        self.assertTrue(np.isfinite(table["d_prime"]).all())
        self.assertTrue(table["false_alarm_rate"].eq(0).all())

    def test_habituation_unscored_and_passive_not_scored_as_misses(self):
        with tempfile.TemporaryDirectory() as root:
            path = behavior_fixture(root)
            frame = pd.read_csv(path)
            frame.loc[0, "is_habituation"] = True
            frame.loc[1, "outcome"] = "unfinished"
            frame.to_csv(path, index=False)
            table = compute_mmn_behavior(path)
            overall = table[table["scope"].eq("overall")].iloc[0]
            self.assertEqual(overall["standard_trials"], 5)
            self.assertEqual(overall["scored_deviant_trials"], 3)
            self.assertFalse(overall["dprime_valid"])
            frame["task_mode"] = "passive"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "passive"):
                compute_mmn_behavior(path)
            self.assertEqual(_discover_sources(OUTCOMES["mmn_behavior"], root), [])

    def test_report_cli_and_context_columns(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "Lab" / "P01" / "S01" / "activemmn_post_001_2026-11-07"
            directory.mkdir(parents=True)
            behavior_fixture(str(directory))
            output = Path(root) / "derivatives"
            results = run_outcome("mmn_behavior", ["--database-dir", root, "--all", "--output-dir", str(output)])
            self.assertEqual(len(results), 1)
            for key in ("figure_path", "figure_svg_path", "metrics_path"):
                self.assertTrue(os.path.isfile(results[0][key]))
            exported = pd.read_csv(results[0]["metrics_path"])
            self.assertIn("session_S01__suffix_post__d_prime", exported)


class MMNStabilityTests(unittest.TestCase):
    def test_half_change_and_sme_detect_known_signal(self):
        epochs, events, ids, blocks = erp_fixture()
        table, groups, channels = compute_mmn_stability(epochs, events, ids, blocks=blocks, repetitions=80)
        row = table[table["scope"].eq("overall")].iloc[0]
        self.assertEqual(row["accepted_deviants"], 48)
        self.assertGreater(row["second_minus_first_mean_uV"], .8)
        self.assertGreater(row["change_bootstrap_ci95_low_uV"], .8)
        self.assertGreater(row["random_split_waveform_r_median"], .95)
        self.assertLess(row["MMN_SME_uV"], .1)
        self.assertEqual(channels, ["Fz", "Cz", "FC1", "FC2"])
        self.assertEqual(len(groups["DEV5"]["first"]), 24)

    def test_rejected_standard_changes_the_reference_not_deviant_counts(self):
        epochs, events, ids, blocks = erp_fixture()
        epochs.drop([0], reason="synthetic rejection", verbose=False)
        table, _, _ = compute_mmn_stability(epochs, events, ids, blocks=blocks, repetitions=20)
        overall = table[table["scope"].eq("overall")].iloc[0]
        self.assertEqual(overall["accepted_deviants"], 48)
        self.assertEqual(overall["reference_trials"], 47)
        halves = table[table["scope"].isin(["first_half", "second_half"])]
        self.assertEqual(list(halves["accepted_deviants"]), [24, 24])

    def test_no_false_precision_with_too_few_trials(self):
        epochs, events, ids, blocks = erp_fixture(n_pairs=2)
        table, _, _ = compute_mmn_stability(epochs, events, ids, blocks=blocks, repetitions=20)
        self.assertTrue(table["random_split_waveform_r_median"].isna().all())
        self.assertTrue(table["small_sample_warning"].all())
        self.assertTrue(table.loc[table["accepted_deviants"].eq(1), "MMN_SME_uV"].isna().all())

    def test_exports_figures_tables_and_block_provenance(self):
        epochs, events, ids, _ = erp_fixture()
        with tempfile.TemporaryDirectory() as root:
            result = save_mmn_stability(epochs, events, ids, os.path.join(root, "test_raw.fif"), os.path.join(root, "result"),
                                        {"session": "S01", "suffix": "post"}, repetitions=20)
            self.assertTrue(os.path.isfile(result["figure_path"]))
            self.assertTrue(os.path.isfile(result["figure_svg_path"]))
            frame = pd.read_csv(result["metrics_path"])
            self.assertIn("session_S01__suffix_post__MMN_SME_uV", frame)

    def test_custom_deviant_names_from_snapshot(self):
        raw = mne.io.RawArray(np.zeros((1, 1000)), mne.create_info(["Fz"], 250, "eeg"), verbose=False)
        raw.set_annotations(mne.Annotations([1, 2], [0, 0], ["STANDARD", "PITCHUP"]))
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "task_parameters.json"), "w") as output:
                json.dump({"parameters": {"mmn": {"deviants": [{"id": "pitchup"}]}}}, output)
            ids, conditions, differences = mmn_event_spec(raw, os.path.join(root, "test_raw.fif"), {"STANDARD": 1, "STANDARD_PRE": 2})
        self.assertIn("PITCHUP", ids)
        self.assertIn("PITCHUP", conditions)
        self.assertEqual(differences[0][2], "ALL_STANDARDS")

    def test_block_ids_are_aligned_by_stimulus_order_not_lsl_absolute_time(self):
        events = np.array([[index * 150, 0, 1 if index % 2 == 0 else 4] for index in range(10)])
        with tempfile.TemporaryDirectory() as root:
            path = behavior_fixture(root)
            # The fixture's independent LSL origin and long break do not alter sample mapping.
            frame = pd.read_csv(path)
            frame["stim_type"] = ["standard" if index % 2 == 0 else "dev5" for index in range(10)]
            frame.to_csv(path, index=False)
            blocks, source = event_blocks(events, {"STANDARD": 1, "DEV5": 4}, os.path.join(root, "data_raw.fif"))
        np.testing.assert_array_equal(blocks, [1] * 5 + [2] * 5)
        self.assertEqual(source, "recorded")

    def test_complete_mmn_analysis_and_standalone_selector_outcome(self):
        import mne_analysis
        fs = 250.
        n_trials = 80
        duration = n_trials * .6 + 3
        values = np.random.default_rng(3).normal(0, .2e-6, (4, int(duration * fs)))
        onsets = np.arange(n_trials) * .6 + 1
        labels = ["STANDARD_PRE" if i % 2 == 0 else "DEV5" for i in range(n_trials)]
        time = np.arange(int(.5 * fs)) / fs
        response = (-5 * np.exp(-.5 * ((time - .2) / .025) ** 2)
                    + 2 * np.exp(-.5 * ((time - .3) / .025) ** 2)) * 1e-6
        for onset, label in zip(onsets, labels):
            if label == "DEV5":
                sample = round(onset * fs)
                values[:, sample:sample + len(response)] += response
        raw = mne.io.RawArray(values, mne.create_info(["Fz", "Cz", "FC1", "FC2"], fs, "eeg"), verbose=False)
        raw.set_annotations(mne.Annotations(onsets, np.zeros(n_trials), labels))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "Lab" / "P01" / "S01" / "activemmn_post_001_2026-11-07" / "P01_S01_raw.fif"
            path.parent.mkdir(parents=True)
            raw.save(path, overwrite=True, verbose=False)
            output = os.path.join(root, "out")
            with mock.patch.object(mne_analysis, "OUTPUT_DIR", output), mock.patch.object(mne_analysis, "PROTOCOL_DIR", root):
                result = mne_analysis.run_mmn_analysis(str(path), show_plots=False)
            self.assertTrue(os.path.isfile(result["mmn_stability_png"]))
            self.assertTrue(os.path.isfile(result["mmn_permutation_csv"]))
            self.assertIn("All deviants pooled - all standards", result["mmn_compare_waveforms_uV"])
            self.assertTrue(any(key.endswith("MMN_signed_auc_uV_ms") for key in result["summary_metrics"]))
            self.assertTrue(any(key.endswith("MMN_SME_uV") for key in result["summary_metrics"]))


if __name__ == "__main__":
    unittest.main()
