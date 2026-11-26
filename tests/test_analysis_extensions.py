# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Numerical and export checks for pooled ERP, spectra and cMSIT time courses."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from tmda_pav.analysis.erp_metrics import signed_area_uv_ms
from tmda_pav.analysis.erp_permutation import component_permutations
from tmda_pav.analysis.mmn_group import paired_traces, save_pre_post_mmn


class AnalysisExtensionsTests(unittest.TestCase):
    def test_signed_auc_interpolates_edges_and_requires_coverage(self):
        t = np.array([0., .1, .2, .3])
        self.assertAlmostEqual(signed_area_uv_ms(-10 * t, t, (.05, .25)), -300)
        self.assertTrue(np.isnan(signed_area_uv_ms(t, t, (.05, .35))))

    def test_sign_flip_uses_trial_scores_not_time_samples(self):
        t = np.linspace(0, .4, 81)
        waves = np.full((8, len(t)), -2.)
        table = component_permutations({"deviant": waves, "short": waves[:2]}, t,
                                       {"MMN": (.15, .25)}, contrast="paired")
        self.assertAlmostEqual(table.loc[0, "permutation_p"], 2 / 256)
        self.assertEqual(table.loc[0, "observations"], 8)
        self.assertTrue(np.isnan(table.loc[1, "permutation_p"]))

    def test_paired_traces_weight_people_and_not_repeats(self):
        def row(subject, phase, amplitude):
            return dict(subject=subject, suffix=phase, session="S1", environment="Lab",
                        times_ms=np.linspace(-200, 600, 201),
                        mmn_compare_waveforms_uV={"D": np.full(201, amplitude)})
        results = [row("A", "pre", 1), row("A", "pre", 3), row("A", "post", 4),
                   row("B", "pre", 6), row("B", "post", 8), row("C", "pre", 100)]
        _, _, _, matrices, subjects = next(paired_traces(results))
        self.assertEqual(subjects, ("A", "B"))
        np.testing.assert_allclose(matrices["Pooled pre/post"].mean(axis=0), 5)
        with TemporaryDirectory() as directory:
            save_pre_post_mmn(results, directory)
            table = pd.read_csv(Path(directory) / "mmn_pre_post_ci95.csv")
            self.assertTrue((table["subjects"] == 2).all())
            self.assertTrue((table["ci95_low_uV"] < table["mean_uV"]).all())
            self.assertTrue((Path(directory) / "mmn_pre_post_permutation.csv").exists())

