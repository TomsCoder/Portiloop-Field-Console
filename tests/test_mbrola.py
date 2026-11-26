# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""MBROLA controls, native-process boundary, provenance, and real voice checks."""

from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate

from tmda_pav.audio.generation import SoundSpec, generate_sound
from tmda_pav.audio.mbrola import phoneme_controls, resolve_resources


class MbrolaTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.engine = self.root / "engine with spaces"
        self.engine.write_text("Test executable")
        self.engine.chmod(0o755)
        self.voice = self.root / "fr1"
        self.voice.write_bytes(b"Test voice database")
        self.spec = SoundSpec(kind="speech_mbrola", frequency_hz=98, duration_sec=.12,
                              mbrola_executable=str(self.engine), mbrola_voice_path=str(self.voice))

    def fake_run(self, command, **kwargs):
        rate = 16000
        times = np.arange(round(.12 * rate)) / rate
        token = np.round(10000 * np.sin(2 * np.pi * 98 * times)).astype(np.int16)
        guard = np.full(round(.05 * rate), 30000, dtype=np.int16)
        wavfile.write(command[-1], rate, np.r_[guard, token, guard])
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    def test_score_uses_phoneme_duration_and_constant_f0_without_custom_formants(self):
        score = phoneme_controls(consonant="d", vowel="a", fundamental_hz=98,
                                  duration_sec=.12, consonant_duration_ms=20)
        self.assertEqual(score.splitlines(), ["_ 50 0 98 100 98", "d 20 0 98 100 98",
                                             "a 100 0 98 100 98", "_ 50 0 98 100 98"])
        vowel_only = phoneme_controls(consonant="", vowel="i", fundamental_hz=160,
                                      duration_sec=.12, consonant_duration_ms=20)
        self.assertIn("i 120 0 160 100 160", vowel_only)

    def test_native_call_trims_known_guards_and_retains_requested_level_and_polarity(self):
        with patch("tmda_pav.audio.mbrola.subprocess.run", side_effect=self.fake_run) as run:
            wave = generate_sound(self.spec)
            inverse = generate_sound(replace(self.spec, polarity=-1))
        self.assertEqual(len(wave), 5760)
        self.assertAlmostEqual(np.sqrt(np.mean(wave ** 2)), .1, places=12)
        np.testing.assert_array_equal(wave, -inverse)
        command = run.call_args.args[0]
        self.assertEqual(command[:3], [str(self.engine.resolve()), str(self.voice.resolve()), "-"])
        self.assertNotIn("-e", command)  # Missing diphones must never become silent output.
        self.assertIn("d 20", run.call_args.kwargs["input"])
        self.assertLess(abs(np.mean(wave)), .001)

    def test_invalid_controls_and_resource_failures_are_explicit(self):
        for changes in ({"consonant_duration_ms": 120}, {"frequency_hz": 10}, {"vowel": "unknown"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                generate_sound(replace(self.spec, **changes))
        with self.assertRaises(FileNotFoundError):
            generate_sound(replace(self.spec, mbrola_executable=str(self.root / "missing")))
        with patch("tmda_pav.audio.mbrola.subprocess.run", return_value=SimpleNamespace(returncode=1, stderr="unknown diphone", stdout="")):
            with self.assertRaisesRegex(RuntimeError, "unknown diphone"):
                generate_sound(self.spec)
        with patch("tmda_pav.audio.mbrola.subprocess.run", side_effect=subprocess.TimeoutExpired("mbrola", 30)):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                generate_sound(self.spec)

class NativeMbrolaTests(unittest.TestCase):
    def test_installed_fr1_produces_cv_and_vowels_at_requested_pitch_and_duration(self):
        try:
            resolve_resources()
        except FileNotFoundError:
            self.skipTest("Optional MBROLA/FR1 is not installed on this computer")
        for frequency in (98, 160):
            spec = SoundSpec(kind="speech_mbrola", frequency_hz=frequency, duration_sec=.12)
            wave = generate_sound(spec)
            self.assertEqual(len(wave), 5760)
            self.assertAlmostEqual(np.sqrt(np.mean(wave ** 2)), .1, places=12)
            np.testing.assert_array_equal(wave, -generate_sound(replace(spec, polarity=-1)))
            vowel = wave[round(.04 * 48000):-round(.01 * 48000)]
            correlation = correlate(vowel, vowel, mode="full")[len(vowel) - 1:]
            first, last = round(48000 / (frequency + 15)), round(48000 / (frequency - 15))
            lag = first + np.argmax(correlation[first:last])
            self.assertAlmostEqual(48000 / lag, frequency, delta=2)
        for consonant in ("", "b", "d", "g", "p", "t", "k", "s", "f"):
            for vowel in ("a", "e", "i", "o", "u"):
                wave = generate_sound(SoundSpec(kind="speech_mbrola", frequency_hz=98, duration_sec=.12,
                                                consonant=consonant, vowel=vowel))
                self.assertTrue(np.isfinite(wave).all())
                self.assertEqual(len(wave), 5760)


if __name__ == "__main__":
    unittest.main()
