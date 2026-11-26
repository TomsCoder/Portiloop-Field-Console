# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""ABR gating, sub-millisecond timing, normalization, and export invariants."""

from dataclasses import replace
import unittest

import numpy as np

from tmda_pav.audio.abr import click, tone_burst, tone_burst_duration
from tmda_pav.audio.generation import SoundSpec, assert_playable, generate_sound


class ABRGenerationTests(unittest.TestCase):
    def test_100us_click_sample_rounding_and_rms(self):
        for rate, count in ((8000, 1), (44100, 4), (48000, 5), (96000, 10), (192000, 19)):
            wave = generate_sound(SoundSpec(kind="abr_click", duration_sec=.0001), sample_rate=rate)
            np.testing.assert_array_equal(wave, np.full(count, .1))
            self.assertLessEqual(abs(len(wave) / rate - .0001), .5 / rate)
            assert_playable(wave)

    def test_exact_100us_at_100khz_and_single_sample_click(self):
        self.assertEqual(len(generate_sound(SoundSpec(kind="abr_click", duration_sec=.0001), sample_rate=100000)), 10)
        np.testing.assert_array_equal(click(1 / 48000, 48000), [1.])
        with self.assertRaises(ValueError):
            click(.1 / 48000, 48000)

    def test_reference_blackman_bursts(self):
        for rate in (48000, 96000):
            for frequency in (500, 1000, 2000, 4000):
                count = round(rate * 5 / frequency)
                expected = np.sin(2 * np.pi * frequency * (np.arange(count) / rate)) * np.blackman(count)
                expected /= np.max(abs(expected))
                wave, gate = tone_burst(frequency, rate)
                self.assertEqual(len(wave), count)
                np.testing.assert_allclose(wave, expected, atol=1e-13)
                np.testing.assert_array_equal(gate, np.blackman(count))

    def test_reference_linear_2_1_2_bursts(self):
        for frequency in (500, 1000, 4000):
            rate = 48000
            count = round(rate * 5 / frequency)
            rise = round(rate * 2 / frequency)
            expected_gate = np.r_[np.linspace(0, 1, rise, endpoint=False),
                                  np.ones(count - 2 * rise), np.linspace(1, 0, rise)]
            expected = np.sin(2 * np.pi * frequency * np.arange(count) / rate) * expected_gate
            expected /= max(abs(expected))
            wave, gate = tone_burst(frequency, rate, n_cycles=99, envelope="linear")
            np.testing.assert_array_equal(gate, expected_gate)
            np.testing.assert_array_equal(wave, expected)
            self.assertEqual(tone_burst_duration(frequency, 99, "linear"), 5 / frequency)

    def test_linear_zero_rise_is_valid_rectangular_gate(self):
        wave, gate = tone_burst(1000, 48000, envelope="linear", rise_cycles=0, plateau_cycles=5)
        self.assertEqual(len(wave), 240)
        np.testing.assert_array_equal(gate, np.ones(240))

    def test_burst_duration_tracks_cycles_pitch_and_not_generic_duration(self):
        spec = SoundSpec(kind="abr_tone_burst", duration_sec=.2, frequency_hz=4000)
        wave = generate_sound(spec)
        self.assertEqual(len(wave), 60)
        self.assertEqual(len(generate_sound(replace(spec, pitch_semitones=12))), 30)
        self.assertAlmostEqual(np.sqrt(np.mean(wave ** 2)), .1, places=12)
        # 100 us tone bursts are also possible when the requested cycle count fits.
        self.assertEqual(len(generate_sound(replace(spec, frequency_hz=10000, burst_cycles=1), sample_rate=100000)), 10)

    def test_polarity_peak_rms_and_own_gating(self):
        for spec in (SoundSpec(kind="abr_click", duration_sec=.0001), SoundSpec(kind="abr_tone_burst")):
            base = generate_sound(spec)
            np.testing.assert_array_equal(generate_sound(replace(spec, polarity=-1)), -base)
            np.testing.assert_array_equal(generate_sound(replace(spec, onset_ramp_ms=100, offset_ramp_ms=100)), base)
            peak = generate_sound(spec, normalization="peak", target_peak=.9, amplitude=.5)
            self.assertAlmostEqual(max(abs(peak)), .45, places=12)

    def test_gap_uses_derived_burst_duration_and_no_post_gap_normalization(self):
        spec = SoundSpec(kind="abr_tone_burst", gap_onset_sec=.001, gap_duration_sec=.001, gap_ramp_ms=0)
        wave = generate_sound(spec)
        base = generate_sound(replace(spec, gap_onset_sec=None, gap_duration_sec=0))
        np.testing.assert_array_equal(wave[:48], base[:48])
        np.testing.assert_array_equal(wave[48:96], np.zeros(48))
        with self.assertRaises(ValueError):
            generate_sound(replace(spec, gap_onset_sec=.006))

    def test_invalid_and_undersampled_bursts_are_rejected(self):
        for kwargs in (dict(freq=0), dict(freq=24000), dict(n_cycles=0),
                       dict(n_cycles=float("nan")), dict(envelope="unknown"),
                       dict(rise_cycles=-1), dict(fs=48000.5),
                       dict(freq=23000, n_cycles=.1),
                       dict(envelope="linear", rise_cycles=0, plateau_cycles=0),
                       dict(freq=.1, n_cycles=5)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                tone_burst(**dict(dict(freq=1000, fs=48000), **kwargs))

if __name__ == "__main__":
    unittest.main()
