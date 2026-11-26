# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""All-standard contrast, shared-reference uncertainty, and rejection semantics."""

import unittest
from unittest.mock import patch

import numpy as np

from tmda_pav.analysis.erp_permutation import component_difference_permutations
from tmda_pav.analysis.rapid_mmn import compute_rapid_mmn_qc


class MeanStandardReferenceTests(unittest.TestCase):
    def test_permutations_use_independent_raw_conditions(self):
        times = np.arange(201) / 250 - .2
        rng = np.random.default_rng(4)
        deviations = rng.normal(-3., .2, (20, len(times)))
        standards = rng.normal(0, .2, (50, len(times)))
        result = component_difference_permutations({"DEV5": deviations}, standards, times,
                                                  {"MMN": (.15, .25)}, n_resamples=199)
        self.assertLessEqual(result.iloc[0].permutation_p, .02)
        self.assertEqual(result.iloc[0].reference_trials, 50)

    def test_rapid_qc_does_not_discard_deviant_after_bad_standard(self):
        fs = 250.
        times = np.arange(0, 9, 1 / fs)
        data = np.random.default_rng(4).normal(0, .01, (len(times), 1))
        rows = []
        for onset in (1., 3., 5.):
            rows.append({"stim_type": "standard", "actual_onset_lsl": onset})
            rows.append({"stim_type": "DEV5", "actual_onset_lsl": onset + 1})
            data[:, 0] -= 3 * np.exp(-.5 * ((times - onset - 1.2) / .03) ** 2)
        data[round(1.1 * fs), 0] = 1000  # Reject only the first standard.
        with patch("tmda_pav.analysis.rapid_mmn.sosfiltfilt", side_effect=lambda sos, x, axis: x):
            qc = compute_rapid_mmn_qc(data, times, rows, ["Fz"], ["eeg"], fs,
                                      deviant_types=["DEV5"], cluster=("Fz",), minimum_accepted_per_deviant=2)
        result = qc["deviants"]["DEV5"]
        self.assertEqual(result["candidate_deviants"], 3)
        self.assertEqual(result["accepted_deviants"], 3)
        self.assertEqual(result["accepted_standards"], 2)
        self.assertTrue(result["available"])


if __name__ == "__main__":
    unittest.main()
