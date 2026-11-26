# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Analysis-batch isolation and suffix-labelled, one-row-per-subject exports."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from tmda_pav.analysis.runs import AnalysisRun, subject_summary, table_summary_metrics


def source(root, subject="P01", suffix="pre", iteration=1, environment="Lab", session="S01", filename="pvt_behavior.csv", task="pvt"):
    prefix = task + ("_" + suffix if suffix else "")
    path = Path(root) / environment / subject / session / f"{prefix}_{iteration:03d}_2026-11-08" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("trial_index,outcome,response_time_ms\n1,response,250\n2,response,300\n")
    return str(path)


def mmn_behavior_source(root, subject, suffix, iteration):
    """Minimal active-MMN behavior run: two blocks with hits, misses and false alarms."""
    directory = Path(root) / "Lab" / subject / "S01" / f"activemmn_{suffix}_{iteration:03d}_2026-11-08"
    directory.mkdir(parents=True)
    rows = []
    for block in (1, 2):
        for index in range(5):
            deviant = index in (1, 3)
            hit = deviant and (index == 1 or block == 2)
            onset = (block - 1) * 20. + index * .6
            rows.append({"stim_type": "dev5" if deviant else "standard", "is_deviant": str(deviant),
                         "is_habituation": "False", "actual_onset_lsl": onset, "block_idx": block,
                         "outcome": "hit" if hit else ("miss" if deviant else "NA"),
                         "rt_sec": .3 if hit else np.nan, "response_time_lsl": onset + .3 if hit else np.nan})
    pd.DataFrame(rows).to_csv(directory / "oddball_behavior.csv", index=False)
    pd.DataFrame({"false_alarm_time_lsl": [.25, .3, 5.]}).to_csv(directory / "oddball_false_alarms.csv", index=False)
    return str(directory / "oddball_behavior.csv")


def measure_column(table, suffix, metric, *, repeat=None, environment=None):
    matches = [column for column in table if column.startswith("suffix_" + suffix + "__") and column.endswith("__" + metric)]
    if repeat is None:
        matches = [column for column in matches if "__repeat_" not in column]
    else:
        matches = [column for column in matches if f"__repeat_{repeat:02d}__" in column]
    if environment:
        matches = [column for column in matches if "__environment_" + environment + "__" in column]
    if len(matches) != 1:
        raise AssertionError(matches)
    return matches[0]


class AnalysisRunTests(unittest.TestCase):
    def test_one_subject_row_and_suffix_columns_align_across_people(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [source(root), source(root, suffix="post", iteration=2), source(root, subject="P02", suffix="post", iteration=7)]
            run = AnalysisRun(os.path.join(root, "_derivatives"), "pvt_reaction_time", paths, root)
            for index, value in enumerate((250., 300., 400.)):
                run.record_result(index, {"summary_metrics": {"mean_rt_ms": value}})
            run.finish()
            table = pd.read_csv(os.path.join(run.path, "subjects_summary.csv"))
            self.assertEqual(list(table["subject"]), ["P01", "P02"])
            pre = measure_column(table, "pre", "mean_rt_ms")
            post = measure_column(table, "post", "mean_rt_ms")
            self.assertEqual(table.iloc[0][pre], 250.)
            self.assertEqual(table.iloc[0][post], 300.)
            self.assertEqual(table.iloc[1][post], 400.)
            self.assertTrue(pd.isna(table.iloc[1][pre]))

    def test_same_subject_across_environments_is_still_one_row(self):
        with tempfile.TemporaryDirectory() as root:
            run = AnalysisRun(root + "/_derivatives", "rest", [source(root), source(root, environment="Field")], root)
            run.record_result(0, {"summary_metrics": {"alpha": 10}})
            run.record_result(1, {"summary_metrics": {"alpha": 20}})
            table, _ = subject_summary(run.records, "rest")
            self.assertEqual(len(table), 1)
            self.assertEqual(table.iloc[0][measure_column(table, "pre", "alpha", environment="Lab")], 10)
            self.assertEqual(table.iloc[0][measure_column(table, "pre", "alpha", environment="Field")], 20)

    def test_repeats_never_overwrite_and_do_not_depend_on_selection_order(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [source(root, iteration=3), source(root, iteration=1), source(root, iteration=2)]
            run = AnalysisRun(root + "/_derivatives", "mmn", paths, root)
            for index, value in enumerate((30., 10., 20.)):
                run.record_result(index, {"summary_metrics": {"amplitude": value}})
            table, _ = subject_summary(run.records, "mmn")
            self.assertEqual(table.iloc[0][measure_column(table, "pre", "amplitude")], 10.)
            self.assertEqual(table.iloc[0][measure_column(table, "pre", "amplitude", repeat=2)], 20.)
            self.assertEqual(table.iloc[0][measure_column(table, "pre", "amplitude", repeat=3)], 30.)

    def test_missing_suffix_and_literal_none_are_not_conflated(self):
        with tempfile.TemporaryDirectory() as root:
            run = AnalysisRun(root + "/_derivatives", "pvt", [source(root, suffix=""), source(root, suffix="none")], root)
            for index in range(2):
                run.record_result(index, {"summary_metrics": {"score": index}})
            table, _ = subject_summary(run.records, "pvt")
            self.assertEqual(len([key for key in table if key.endswith("__score")]), 2)

    def test_unique_run_folders_and_per_recording_paths(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [source(root), source(root, subject="P02")]
            first = AnalysisRun(root + "/out", "pvt", paths, root)
            second = AnalysisRun(root + "/out", "pvt", paths, root)
            self.assertNotEqual(first.path, second.path)
            self.assertNotEqual(first.recording_directory(0), first.recording_directory(1))
            (Path(first.path) / "keep.txt").write_text("original")
            second.finish()
            self.assertEqual((Path(first.path) / "keep.txt").read_text(), "original")

    def test_partial_failures_and_missing_metrics_are_explicit(self):
        with tempfile.TemporaryDirectory() as root:
            run = AnalysisRun(root + "/out", "rest", [source(root), source(root, subject="P02")], root)
            run.record_result(0, {"summary_metrics": {"power": np.float64(np.nan), "valid": np.bool_(False)}})
            run.record_failure(1, ValueError("No clean epochs"))
            run.finish()
            manifest = json.loads((Path(run.path) / "analysis_run.json").read_text())
            self.assertEqual(manifest["status"], "completed_with_errors")
            self.assertIsNone(manifest["records"][0]["metrics"]["power"])
            table = pd.read_csv(Path(run.path) / "subjects_summary.csv")
            self.assertEqual(len(table), 2)
            error = [column for column in table if column.endswith("__analysis_error")][0]
            self.assertEqual(table.iloc[1][error], "No clean epochs")
            self.assertTrue((Path(run.path) / "analysis_failures.csv").is_file())

    def test_table_metrics_preserve_conditions_blocks_and_reject_duplicates(self):
        table = pd.DataFrame({"block": [1, 2], "condition": ["A", "A"], "hit_rate": [.5, .8]})
        metrics = table_summary_metrics(table, dimensions=("block", "condition"))
        self.assertEqual(metrics["block_1__condition_A__hit_rate"], .5)
        self.assertEqual(metrics["block_2__condition_A__hit_rate"], .8)
        with self.assertRaises(ValueError):
            table_summary_metrics(pd.concat([table, table]), dimensions=("block", "condition"))


class AnalysisRunIntegrationTests(unittest.TestCase):
    def test_behavior_batch_exports_all_subjects_and_separate_runs(self):
        from tmda_pav.analysis.task_derivatives import run_outcome
        with tempfile.TemporaryDirectory() as root:
            sources = [mmn_behavior_source(root, "P01", "pre", 1), mmn_behavior_source(root, "P01", "post", 2),
                       mmn_behavior_source(root, "P02", "post", 1)]
            argv = [*sources, "--database-dir", root]
            first = run_outcome("mmn_behavior", argv)
            second = run_outcome("mmn_behavior", argv)
            directory = Path(first[0]["analysis_run_dir"])
            self.assertNotEqual(str(directory), second[0]["analysis_run_dir"])
            table = pd.read_csv(directory / "subjects_summary.csv")
            self.assertEqual(len(table), 2)
            self.assertTrue(any(column.endswith("__d_prime") for column in table))
            self.assertTrue(all(Path(item["figure_path"]).is_relative_to(directory / "recordings") for item in first))

    def test_mne_batch_keeps_same_named_sources_separate_and_restores_root(self):
        import mne_analysis
        with tempfile.TemporaryDirectory() as root:
            paths = [source(root, filename="same_raw.fif", task="activemmn"),
                     source(root, subject="P02", filename="same_raw.fif", task="activemmn")]
            output = root + "/out"
            def analyze(path, show_plots=False):
                destination = Path(mne_analysis.OUTPUT_DIR) / "same.png"
                destination.write_text("figure")
                return {"summary_metrics": {"amplitude": -3.}, "raw_qc_png": str(destination)}
            with mock.patch.multiple(mne_analysis, PROTOCOL_DIR=root, OUTPUT_DIR=output), mock.patch.object(
                mne_analysis, "run_mmn_analysis", side_effect=analyze
            ), mock.patch.object(mne_analysis, "save_all_mmn_comparison"):
                run, results = mne_analysis.execute_analysis_run(paths)
                self.assertEqual(mne_analysis.OUTPUT_DIR, output)
            self.assertNotEqual(results[0]["raw_qc_png"], results[1]["raw_qc_png"])
            self.assertEqual(len(pd.read_csv(Path(run.path) / "subjects_summary.csv")), 2)

    def test_failed_batch_still_exports_requested_subjects(self):
        import mne_analysis
        with tempfile.TemporaryDirectory() as root:
            paths = [source(root, filename="same_raw.fif", task="activemmn"),
                     source(root, subject="P02", filename="same_raw.fif", task="activemmn")]
            with mock.patch.multiple(mne_analysis, PROTOCOL_DIR=root, OUTPUT_DIR=root + "/out"), mock.patch.object(
                mne_analysis, "run_mmn_analysis", side_effect=ValueError("Bad signal")
            ):
                run, _ = mne_analysis.execute_analysis_run(paths)
            self.assertEqual(len(pd.read_csv(Path(run.path) / "subjects_summary.csv")), 2)
            self.assertEqual(run.status, "completed_with_errors")

    def test_latency_utility_exports_batch_report_without_moving_corrected_eeg(self):
        import update_audio_latency
        with tempfile.TemporaryDirectory() as root:
            paths = [source(root, filename="raw_raw.fif", task="activemmn"),
                     source(root, subject="P02", filename="raw_raw.fif", task="activemmn")]
            def correction(path, **kwargs):
                self.assertNotIn("output_path", kwargs)
                return {"fif_path": path + "_corrected.fif", "sidecar_path": path + ".json", "audit": {
                    "correction_ms": 20., "previous_correction_ms": 0., "correction_delta_ms": 20.,
                    "corrected_annotation_count": 20, "moved_stim_samples": 20,
                }}
            with mock.patch.object(update_audio_latency, "load_laptop_audio_latency", return_value={"mean_delay_ms": 20.}), mock.patch.object(
                update_audio_latency, "apply_audio_latency_to_fif", side_effect=correction
            ):
                update_audio_latency.main([*paths, "--database-dir", root, "--laptop-id", "Laptop"])
            tables = list((Path(root) / "_derivatives").glob("apply_audio_latency/*/subjects_summary.csv"))
            self.assertEqual(len(tables), 1)
            self.assertEqual(len(pd.read_csv(tables[0])), 2)


if __name__ == "__main__":
    unittest.main()
