# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Resting-state rolling spectra, ROI provenance, and analysis integration."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock
from xml.etree import ElementTree

import mne
import numpy as np
import pandas as pd

from tmda_pav.analysis.rest_timecourse import compute_rest_timecourse, save_rest_timecourse


def synthetic_rest(duration=12.0, posterior="Oz", first_samp=0):
    fs = 250.0
    times = np.arange(int(duration * fs)) / fs
    values = np.array([
        10 * np.sin(2 * np.pi * 10 * times) + 3 * np.sin(2 * np.pi * 6 * times),
        2 * np.sin(2 * np.pi * 6 * times) + 5 * np.sin(2 * np.pi * 10 * times),
    ]) * 1e-6
    return mne.io.RawArray(
        values, mne.create_info(["Fz", posterior], fs, ["eeg", "eeg"]),
        first_samp=first_samp, verbose=False,
    )


class RestTimecourseTests(unittest.TestCase):
    def test_rms_power_and_ratio_direction_with_true_occipital_electrode(self):
        result = compute_rest_timecourse(synthetic_rest())
        self.assertEqual(result.frontal_channels, ("Fz",))
        self.assertEqual(result.posterior_channels, ("Oz",))
        self.assertEqual(result.posterior_region, "Occipital")
        self.assertEqual(len(result.table), 12)
        row = result.table.iloc[0]
        self.assertTrue(result.table["valid"].all())
        self.assertAlmostEqual(row["frontal_rms_uV"], 3 / np.sqrt(2), delta=.02)
        self.assertAlmostEqual(row["posterior_rms_uV"], 5 / np.sqrt(2), delta=.02)
        self.assertAlmostEqual(row["frontal_over_posterior_power_ratio"], 9 / 25, delta=.01)
        self.assertEqual(row["window_start_sec"], 0)
        self.assertEqual(row["window_end_sec"], 1)
        self.assertEqual(row["window_center_sec"], .5)
        np.testing.assert_allclose(result.table["window_start_sec"], np.arange(12))
        np.testing.assert_allclose(result.table["window_end_sec"], np.arange(1, 13))

    def test_roi_averages_powers_not_opposite_phase_voltages(self):
        raw = synthetic_rest()
        frontal = -raw.get_data(picks=["Fz"])
        raw.add_channels([mne.io.RawArray(
            frontal, mne.create_info(["F3"], 250, ["eeg"]), verbose=False,
        )])
        result = compute_rest_timecourse(raw)
        self.assertEqual(result.frontal_channels, ("Fz", "F3"))
        self.assertAlmostEqual(result.table.iloc[0]["frontal_power_uV2"], 4.5, delta=.1)

    def test_roi_band_choices_are_configurable(self):
        result = compute_rest_timecourse(
            synthetic_rest(posterior="Pz"), frontal_band="alpha", posterior_band="theta",
        )
        self.assertAlmostEqual(
            result.table.iloc[0]["frontal_over_posterior_power_ratio"], 25, delta=.1,
        )
        self.assertIn("Frontal alpha", result.frontal_label)
        self.assertIn("Parietal proxy theta", result.posterior_label)

    def test_parietal_proxy_is_explicit_and_optional(self):
        raw = synthetic_rest(posterior="Pz")
        proxy = compute_rest_timecourse(raw)
        self.assertEqual(proxy.posterior_channels, ("Pz",))
        self.assertIn("Parietal proxy", proxy.posterior_label)
        strict = compute_rest_timecourse(raw, allow_parietal_proxy=False)
        self.assertEqual(strict.posterior_channels, ())
        self.assertTrue(strict.table["frontal_over_posterior_power_ratio"].isna().all())
        self.assertTrue(strict.table["ratio_reason"].eq("Missing posterior ROI electrodes").all())
        raw.rename_channels({"Fz": "Cz"})
        missing_frontal = compute_rest_timecourse(raw)
        self.assertEqual(missing_frontal.frontal_channels, ())
        self.assertTrue(missing_frontal.table["frontal_over_posterior_power_ratio"].isna().all())
        self.assertTrue(missing_frontal.table["ratio_reason"].eq("Missing frontal ROI electrodes").all())

    def test_real_occipital_is_preferred_and_marked_bad_electrodes_are_omitted(self):
        raw = synthetic_rest()
        raw.add_channels([mne.io.RawArray(
            raw.get_data(picks=["Oz"]), mne.create_info(["Pz"], 250, ["eeg"]), verbose=False,
        )])
        self.assertEqual(compute_rest_timecourse(raw).posterior_channels, ("Oz",))
        raw.info["bads"] = ["Oz"]
        result = compute_rest_timecourse(raw)
        self.assertEqual(result.posterior_channels, ("Pz",))
        self.assertNotIn("Oz", result.channels)

    def test_transitions_follow_one_second_window_without_extra_smoothing(self):
        raw = synthetic_rest(duration=16)
        raw._data[0, 8 * 250:] *= .2
        result = compute_rest_timecourse(raw)
        amplitudes = result.table["frontal_rms_uV"].to_numpy()
        np.testing.assert_allclose(amplitudes[:8], amplitudes[0], rtol=.005)
        np.testing.assert_allclose(amplitudes[8:], .2 * amplitudes[0], rtol=.005)

    def test_artifact_rows_remain_at_original_times(self):
        raw = synthetic_rest(duration=16)
        raw._data[0, 8 * 250] = 1000e-6
        result = compute_rest_timecourse(raw)
        rejected = result.table[~result.table["valid"]]
        np.testing.assert_allclose(rejected["window_start_sec"], [8])
        self.assertTrue(rejected["frontal_over_posterior_power_ratio"].isna().all())
        self.assertTrue(rejected["reason"].str.contains("peak-to-peak").all())
        self.assertTrue(rejected["ratio_reason"].eq(rejected["reason"]).all())
        self.assertFalse(rejected["ratio_valid"].any())
        self.assertTrue(result.table.iloc[-1]["valid"])
        self.assertEqual(result.table.iloc[-1]["window_end_sec"], 16)

    def test_annotations_use_recording_relative_time_after_crop(self):
        raw = synthetic_rest(duration=22, first_samp=2500)
        raw.set_annotations(mne.Annotations([12], [1], ["BAD movement"]))
        raw.crop(tmin=5)
        result = compute_rest_timecourse(raw)
        rejected = result.table[~result.table["valid"]]
        np.testing.assert_allclose(rejected["window_start_sec"], [7])
        self.assertTrue(rejected["reason"].eq("BAD movement").all())

    def test_no_complete_window_and_zero_denominator_do_not_fabricate_values(self):
        short = compute_rest_timecourse(synthetic_rest(duration=.5))
        self.assertTrue(short.table.empty)
        raw = synthetic_rest()
        raw._data[1] = 0
        result = compute_rest_timecourse(raw)
        self.assertTrue(result.table["frontal_over_posterior_power_ratio"].isna().all())
        self.assertTrue(result.table["valid"].all())
        self.assertFalse(result.table["ratio_valid"].any())
        self.assertTrue(result.table["ratio_reason"].eq("Posterior alpha power is zero").all())
        with self.assertRaises(ValueError):
            compute_rest_timecourse(raw, step_sec=0)

    def test_missing_roi_band_is_distinguished_from_a_rejected_window(self):
        raw = synthetic_rest().resample(50, verbose=False)
        result = compute_rest_timecourse(raw, frontal_band="gamma")
        self.assertTrue(result.table["valid"].all())
        self.assertTrue(result.table["reason"].str.contains("Above Nyquist").all())
        self.assertFalse(result.table["ratio_valid"].any())
        self.assertTrue(result.table["ratio_reason"].eq("Frontal gamma band unavailable").all())

    def test_nonfinite_window_has_explicit_rejection_and_ratio_reasons(self):
        raw = synthetic_rest()
        raw._data[0, 4 * 250] = np.nan
        result = compute_rest_timecourse(raw)
        rejected = result.table[~result.table["valid"]]
        np.testing.assert_allclose(rejected["window_start_sec"], [4])
        self.assertTrue(rejected["reason"].eq("Non-finite EEG samples").all())
        self.assertTrue(rejected["ratio_reason"].eq(rejected["reason"]).all())

    def test_exports_are_vectorial_contextualized_and_identify_proxy(self):
        result = compute_rest_timecourse(synthetic_rest(posterior="Pz"))
        with tempfile.TemporaryDirectory() as directory:
            paths = save_rest_timecourse(result, str(Path(directory) / "rest"), {
                "session": "S01", "suffix": "post", "subject": "P01",
            })
            self.assertTrue(all(Path(path).is_file() for path in paths.values()))
            ElementTree.parse(paths["band_timecourse_svg"])
            table = pd.read_csv(paths["band_timecourse_csv"])
            self.assertIn("session_S01__suffix_post__Fz__alpha__rms_uV", table)
            self.assertIn("session_S01__suffix_post__frontal_over_posterior_power_ratio", table)
            self.assertIn("window_center_sec", table)
            self.assertEqual(table.iloc[0]["posterior_region"], "Parietal proxy")
            self.assertEqual(table.iloc[0]["posterior_channels"], "Pz")
            self.assertEqual(table.iloc[0]["frontal_band"], "theta")
            self.assertEqual(table.iloc[0]["posterior_band"], "alpha")
            self.assertTrue(table["window_sec"].eq(1).all())
            self.assertTrue(table["step_sec"].eq(1).all())
            svg = Path(paths["band_timecourse_svg"]).read_text()
            self.assertIn("Frontal theta (Fz)", svg)
            self.assertIn("Parietal proxy alpha (Pz)", svg)
            self.assertIn("Power ratio (unitless; log scale)", svg)
            self.assertIn("Equal power (1)", svg)
            self.assertIn("Stacked band RMS (uV)", svg)
            self.assertIn("ratio_reason", table)
            self.assertTrue(table["ratio_valid"].all())
            self.assertIn("1s windows, 1s step", svg)

    def test_empty_recording_export_has_headers_and_explains_missing_windows(self):
        result = compute_rest_timecourse(synthetic_rest(duration=.5))
        with tempfile.TemporaryDirectory() as directory:
            paths = save_rest_timecourse(result, str(Path(directory) / "short"), {})
            self.assertTrue(pd.read_csv(paths["band_timecourse_csv"]).empty)
            self.assertIn("No complete usable windows", Path(paths["band_timecourse_svg"]).read_text())

    def test_all_rejected_windows_still_export_with_reasons(self):
        raw = synthetic_rest()
        raw.set_annotations(mne.Annotations([0], [12], ["BAD recording"]))
        result = compute_rest_timecourse(raw)
        with tempfile.TemporaryDirectory() as directory:
            paths = save_rest_timecourse(result, str(Path(directory) / "bad"), {})
            table = pd.read_csv(paths["band_timecourse_csv"])
            self.assertEqual(len(table), 12)
            self.assertFalse(table["valid"].any())
            self.assertTrue(table["reason"].eq("BAD recording").all())


class RestAnalysisIntegrationTests(unittest.TestCase):
    def test_rest_analysis_exports_timecourse_and_preserves_old_summary_ratio(self):
        import mne_analysis

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "rest_pre_raw.fif"
            synthetic_rest(duration=32, posterior="Pz").save(path, overwrite=True, verbose=False)
            metadata = {"session": "S01", "suffix": "pre", "subject": "P01"}
            with mock.patch.object(mne_analysis, "OUTPUT_DIR", directory), mock.patch.object(
                mne_analysis, "parse_protocol_metadata", return_value=metadata,
            ), mock.patch.object(mne_analysis, "save_raw_qc_plot", return_value=("qc.png", "qc.csv")):
                result = mne_analysis.run_rest_analysis(str(path), show_plots=False)
            self.assertAlmostEqual(result["ratio"], 9 / 25, delta=.02)
            self.assertTrue(result["ratio_valid"])
            self.assertTrue(Path(result["periodic_band_power_png"]).is_file())
            self.assertTrue(Path(result["spectral_components_svg"]).is_file())
            self.assertIn("Fz__aperiodic_exponent", result["summary_metrics"])
            table = pd.read_csv(result["band_timecourse_csv"])
            self.assertEqual(len(table), 32)
            ratio = table["session_S01__suffix_pre__frontal_over_posterior_power_ratio"].median()
            self.assertAlmostEqual(ratio, 9 / 25, delta=.01)

    def test_short_rest_still_exports_one_second_timecourse(self):
        import mne_analysis

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short_rest_pre_raw.fif"
            synthetic_rest(duration=12, posterior="Pz").save(path, overwrite=True, verbose=False)
            with mock.patch.object(mne_analysis, "OUTPUT_DIR", directory), mock.patch.object(
                mne_analysis, "save_raw_qc_plot", return_value=("qc.png", "qc.csv"),
            ):
                result = mne_analysis.run_rest_analysis(str(path), show_plots=False)
            self.assertFalse(result["ratio_valid"])
            self.assertEqual(len(pd.read_csv(result["band_timecourse_csv"])), 12)


if __name__ == "__main__":
    unittest.main()
