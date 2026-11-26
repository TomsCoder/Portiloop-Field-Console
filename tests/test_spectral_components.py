# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Recover a known 1/f slope and separate fitted oscillatory band power."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from tmda_pav.analysis.spectral_components import decompose_spectra, save_spectral_components


BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 55)}


def model_spectrum():
    f = np.arange(1, 55.01, .25)
    ap = 10 ** (2 - 1.5 * np.log10(f))
    peaks = .8 * np.exp(-.5 * ((f - 10) / 1.2) ** 2)
    return f, ap * 10 ** peaks, ap


class SpectralComponentTests(unittest.TestCase):
    def test_known_exponent_peak_and_linear_power_identity(self):
        f, spectrum, ap = model_spectrum()
        fits, bands, curves = decompose_spectra(f, spectrum[None], ["Fz"], BANDS)
        self.assertTrue(fits.iloc[0]["fit_valid"])
        self.assertAlmostEqual(fits.iloc[0]["aperiodic_exponent"], 1.5, delta=.02)
        self.assertAlmostEqual(fits.iloc[0]["aperiodic_offset_log10_uV2_per_hz"], 2, delta=.02)
        self.assertGreater(fits.iloc[0]["fit_r_squared"], .99)
        np.testing.assert_allclose(curves["full_model_psd_uV2_per_hz"], curves["aperiodic_psd_uV2_per_hz"] + curves["periodic_excess_psd_uV2_per_hz"], rtol=1e-8)
        alpha = bands[bands["band"].eq("alpha")].iloc[0]
        self.assertGreater(alpha["periodic_band_power_uV2"], 10)
        self.assertLess(alpha["periodic_band_power_uV2"], alpha["raw_band_power_uV2"])

    def test_pure_aperiodic_has_no_fitted_oscillation(self):
        f, _, ap = model_spectrum()
        fits, bands, _ = decompose_spectra(f, ap[None], ["Pz"], BANDS)
        self.assertTrue(fits.iloc[0]["fit_valid"])
        self.assertLess(bands["periodic_band_power_uV2"].max(), 1e-5)

    def test_invalid_electrode_is_nan_not_zero_and_does_not_break_others(self):
        f, power, _ = model_spectrum()
        fits, bands, _ = decompose_spectra(f, np.stack([power, np.zeros_like(power)]), ["Fz", "Cz"], BANDS)
        self.assertEqual(list(fits["fit_valid"]), [True, False])
        self.assertTrue(bands[bands["channel"].eq("Cz")]["periodic_band_power_uV2"].isna().all())

    def test_partial_band_is_missing_not_silently_integrated(self):
        f, power, _ = model_spectrum()
        fits, bands, _ = decompose_spectra(f, power[None], ["Fz"], BANDS, fit_range=(2, 40))
        self.assertTrue(bands[bands["band"].isin(["delta", "gamma"])]["periodic_band_power_uV2"].isna().all())
        self.assertEqual(fits.iloc[0]["fit_min_hz"], 2)

    def test_exports_periodic_and_aperiodic_tables_vector_figures(self):
        f, power, _ = model_spectrum()
        with tempfile.TemporaryDirectory() as root:
            paths, metrics = save_spectral_components(f, np.stack([power, power]), ["Fz", "Pz"], BANDS,
                os.path.join(root, "rest"), {"session": "S01", "suffix": "pre"})
            for path in paths.values():
                self.assertTrue(os.path.isfile(path))
            table = pd.read_csv(paths["aperiodic_fits_csv"])
            self.assertIn("session_S01__suffix_pre__aperiodic_exponent", table)
            self.assertIn("Fz__alpha_periodic_power_uV2", metrics)


if __name__ == "__main__":
    unittest.main()
