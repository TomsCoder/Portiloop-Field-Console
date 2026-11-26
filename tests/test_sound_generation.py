# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Waveform invariants, reproducibility, mixing, and export contracts."""

from dataclasses import replace
import unittest
from unittest import mock

import numpy as np
from scipy.signal import welch
from scipy.ndimage import uniform_filter1d

from tmda_pav.audio.generation import SoundSpec, generate_sound, music_note_to_hz
from tmda_pav.audio.stimuli import make_noise_burst, _apply_outer_ramp, _generate_pink_noise


class SoundGenerationTests(unittest.TestCase):
    def test_tone_pitch_and_duration_are_independent(self):
        spec = SoundSpec(duration_sec=.2, frequency_hz=500, pitch_semitones=12, onset_ramp_ms=0, offset_ramp_ms=0)
        wave = generate_sound(spec)
        frequency = np.fft.rfftfreq(len(wave), 1 / 48000)
        self.assertEqual(len(wave), 9600)
        self.assertEqual(frequency[np.argmax(abs(np.fft.rfft(wave)))], 1000)
        self.assertAlmostEqual(np.sqrt(np.mean(wave ** 2)), .1, places=12)

    def test_music_harmonic_levels(self):
        wave = generate_sound(SoundSpec(kind="music", duration_sec=1, frequency_hz=400,
                                       harmonics_db=(0, -6, -12), onset_ramp_ms=0, offset_ramp_ms=0))
        spectrum = abs(np.fft.rfft(wave))
        np.testing.assert_allclose(20 * np.log10(spectrum[[400, 800, 1200]] / spectrum[400]), [0, -6, -12], atol=1e-10)

    def test_harmonics_above_nyquist_are_omitted(self):
        spec = SoundSpec(kind="music", frequency_hz=4000, duration_sec=.1, harmonics_db=(0, 12, 20))
        high = generate_sound(spec, sample_rate=10000)
        only_f0 = generate_sound(replace(spec, harmonics_db=(0,)), sample_rate=10000)
        np.testing.assert_array_equal(high, only_f0)

    def test_noise_seed_polarity_and_gap(self):
        spec = SoundSpec(kind="noise", duration_sec=.2, random_seed=7)
        wave = generate_sound(spec)
        np.testing.assert_array_equal(wave, generate_sound(spec))
        np.testing.assert_array_equal(-wave, generate_sound(replace(spec, polarity=-1)))
        gap = generate_sound(replace(spec, gap_onset_sec=.05, gap_duration_sec=.01, gap_ramp_ms=0))
        np.testing.assert_array_equal(wave[:2400], gap[:2400])
        np.testing.assert_array_equal(wave[2880:], gap[2880:])
        self.assertTrue(np.all(gap[2400:2880] == 0))

    def test_legacy_noise_levels_and_samples_are_preserved(self):
        raw = _generate_pink_noise(9600, 48000, np.random.default_rng(33))
        raw = _apply_outer_ramp(raw, 48000, 1)
        expected = raw * (.2 / np.sqrt(np.mean(raw ** 2))) * .25
        actual = make_noise_burst(noise_type="pink", duration_sec=.2, sample_rate=48000,
                                  rng=np.random.default_rng(33), target_rms=.2, amplitude=.25)
        np.testing.assert_array_equal(expected, actual)

    def test_narrowband_and_pink_noise_spectra(self):
        for color in ("pink", "white"):
            wave = generate_sound(SoundSpec(kind="noise", noise_color=color, duration_sec=2,
                                           frequency_hz=1000, bandwidth_hz=300))
            f, p = welch(wave, 48000, nperseg=8192)
            self.assertGreater(np.sum(p[(f > 750) & (f < 1250)]) / np.sum(p), .97)
        pink = generate_sound(SoundSpec(kind="noise", noise_color="pink", duration_sec=4))
        f, p = welch(pink, 48000, nperseg=8192)
        selected = (f > 100) & (f < 10000)
        slope = np.polyfit(np.log10(f[selected]), np.log10(p[selected]), 1)[0]
        self.assertAlmostEqual(slope, -1, delta=.1)

    def test_speech_variants_duration_pitch_and_polarity(self):
        from tmda_pav.audio.speech import CONSONANTS
        spec = SoundSpec(kind="speech", frequency_hz=98, duration_sec=.12)
        for consonant in ("", *CONSONANTS):
            wave = generate_sound(replace(spec, consonant=consonant))
            self.assertEqual(len(wave), 5760)
            self.assertAlmostEqual(np.sqrt(np.mean(wave ** 2)), .1, places=12)
            self.assertTrue(np.all(np.isfinite(wave)))
        for frequency in (98, 160):
            current = replace(spec, frequency_hz=frequency)
            wave = generate_sound(current)
            np.testing.assert_array_equal(-wave, generate_sound(replace(current, polarity=-1)))
            f = np.fft.rfftfreq(65536, 1 / 48000)
            selected = (f > frequency - 15) & (f < frequency + 15)
            peak = f[selected][np.argmax(abs(np.fft.rfft(wave, 65536))[selected])]
            self.assertAlmostEqual(peak, frequency, delta=2.)
        self.assertFalse(np.allclose(generate_sound(spec), generate_sound(replace(spec, vowel="i"))))

    def test_praat_amplitude_fades_are_smooth_in_linear_gain_not_log_gain(self):
        from tmda_pav.audio.speech import _amplitude_fade
        points = []
        _amplitude_fade(lambda grid, command, time, level: points.append((time, level)),
                        object(), "voicing", .01, .012, -300., 80.)
        self.assertEqual(len(points), 17)
        self.assertAlmostEqual(points[8][0], .011)
        self.assertAlmostEqual(points[8][1], 80 + 20 * np.log10(.5))
        self.assertTrue(np.all(np.diff([time for time, _ in points]) > 0))

    def test_praat_release_uses_active_f2_not_ignored_f1(self):
        from parselmouth.praat import call
        from tmda_pav.audio.speech import _synthesize_syllable
        _synthesize_syllable.cache_clear()
        with mock.patch("parselmouth.praat.call", wraps=call) as tracked:
            generate_sound(SoundSpec(kind="speech", duration_sec=.12, frequency_hz=98))
        creation = next(item.args for item in tracked.call_args_list if item.args[0] == "Create KlattGrid")
        self.assertEqual(creation[7], 2)
        formants = [item.args for item in tracked.call_args_list
                    if len(item.args) > 1 and isinstance(item.args[1], str) and item.args[1].startswith("Add frication formant")]
        self.assertEqual(len(formants), 3)
        self.assertTrue(all(item[2] == 2 for item in formants))

    def test_praat_d_release_has_attack_shorter_plateau_and_continuous_tail(self):
        from parselmouth.praat import call
        from tmda_pav.audio.speech import _synthesize_syllable
        _synthesize_syllable.cache_clear()
        with mock.patch("parselmouth.praat.call", wraps=call) as tracked:
            generate_sound(SoundSpec(kind="speech", duration_sec=.12, frequency_hz=98))
        points = [(item.args[2], item.args[3]) for item in tracked.call_args_list
                  if len(item.args) > 1 and item.args[1] == "Add frication amplitude point"]
        self.assertEqual(points[0], (0., -300.))
        self.assertEqual(points[16], (.0005, 70.))
        self.assertEqual(points[17], (.004, 70.))
        self.assertEqual(points[-1], (.014, -300.))
        self.assertTrue(any(.010 < time < .014 and level > -100 for time, level in points))

    def test_praat_d_release_has_no_unshaped_high_frequency_hiss(self):
        from tmda_pav.audio.speech import _synthesize_syllable
        rate = 48000
        # Fresh stochastic exemplars check the spectrum, not an exact noise draw.
        for _ in range(8):
            _synthesize_syllable.cache_clear()
            wave = generate_sound(SoundSpec(kind="speech", duration_sec=.12, frequency_hz=98), sample_rate=rate)
            onset = wave[:round(.006 * rate)]
            spectrum = abs(np.fft.rfft((onset - onset.mean()) * np.hanning(len(onset)), 8192)) ** 2
            frequencies = np.fft.rfftfreq(8192, 1 / rate)
            self.assertLess(float(spectrum[frequencies > 8000].sum() / spectrum.sum()), .025)

    def test_praat_voiced_stop_transition_has_no_inserted_quiet_interval(self):
        # Locally centred RMS ignores the small DC offset introduced by global
        # centring. Test the CV boundary, not ordinary troughs between periods.
        rate = 48000
        times = np.arange(round(.12 * rate)) / rate
        window = round(.0015 * rate)
        for consonant in ("b", "d", "g"):
            for frequency in (70, 98, 160):
                spec = SoundSpec(kind="speech", consonant=consonant, duration_sec=.12, frequency_hz=frequency)
                wave = generate_sound(spec, sample_rate=rate)
                variance = uniform_filter1d(wave * wave, window) - uniform_filter1d(wave, window) ** 2
                local_rms = np.sqrt(np.maximum(variance, 0))
                voiced_rms = np.sqrt(np.mean(wave[(times >= .03) & (times <= .10)] ** 2))
                quiet = local_rms[(times >= .005) & (times <= .022)] < voiced_rms * .01
                edges = np.diff(np.r_[False, quiet, False].astype(int))
                lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
                self.assertLess(float(np.max(lengths, initial=0)) / rate, .001,
                                f"Unexpected quiet interval in /{consonant}a/ at {frequency} Hz")

    def test_praat_short_tokens_all_presets_and_output_rates_are_finite(self):
        from tmda_pav.audio.speech import CONSONANTS
        for rate in (22050, 44100, 48000):
            for consonant in ("", *CONSONANTS):
                wave = generate_sound(SoundSpec(kind="speech", consonant=consonant, duration_sec=.05, frequency_hz=120), sample_rate=rate)
                self.assertEqual(len(wave), round(.05 * rate))
                self.assertTrue(np.all(np.isfinite(wave)))
                self.assertAlmostEqual(np.sqrt(np.mean(wave ** 2)), .1, places=12)

    def test_invalid_parameters_fail_explicitly(self):
        invalid = [dict(kind="unknown"), dict(duration_sec=-1), dict(frequency_hz=24000),
                   dict(polarity=0), dict(target_rms=float("nan")), dict(onset_ramp_ms=300),
                   dict(kind="noise", bandwidth_hz=3000), dict(gap_onset_sec=.195, gap_duration_sec=.01),
                   dict(gap_duration_sec=.01), dict(kind="music", harmonics_db=(6, 0)),
                   dict(kind="noise", pitch_semitones=2)]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                generate_sound(replace(SoundSpec(), **values))

    def test_notes(self):
        self.assertEqual(music_note_to_hz("A4"), 440)
        self.assertEqual(music_note_to_hz("Bb3"), music_note_to_hz("A#3"))
        self.assertGreater(music_note_to_hz("C-1"), 0)


if __name__ == "__main__":
    unittest.main()
