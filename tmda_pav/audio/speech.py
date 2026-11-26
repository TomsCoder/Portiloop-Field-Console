# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Controlled vowel/CV synthesis using Praat's published KlattGrid model.

The engine implements Klatt & Klatt (1990); these phoneme presets are our own
approximations, not recordings or validated replicas of a published FFR token.
"""

from __future__ import annotations

from threading import Lock
from functools import lru_cache

import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction


VOWEL_FORMANTS = {
    "a": (730., 1240., 2500.),
    "e": (530., 1840., 2480.),
    "i": (270., 2290., 3010.),
    "o": (570., 840., 2410.),
    "u": (300., 870., 2240.),
}
# Initial F2 locus, release-noise centre, release-noise bandwidth, voicing delay.
CONSONANTS = {
    "b": (800., 1200., 600., .010),
    "d": (1700., 4000., 1000., .010),
    "g": (2200., 2500., 800., .010),
    "p": (800., 1200., 600., .025),
    "t": (1700., 4500., 1200., .025),
    "k": (2200., 2500., 800., .025),
    "s": (1700., 6000., 1800., .040),
    "f": (1000., 3500., 2500., .040),
}
SPEECH_METHOD = "Praat KlattGrid; tmda-pav CV presets v3 (filtered stop release)"
SPEECH_REFERENCES = [
    "Klatt & Klatt (1990), JASA 87, 820-857. doi:10.1121/1.398894",
    "Jadoul, Thompson & de Boer (2018), Journal of Phonetics 71, 1-15. doi:10.1016/j.wocn.2018.07.001",
    "https://www.fon.hum.uva.nl/praat/manual/KlattGrid.html",
]
_PRAAT_LOCK = Lock()
# Praat's parallel frication filters begin at F2. A single F1 tier leaves
# this section unfiltered, irrespective of its frequency/bandwidth settings.
FRICATION_FORMANT = 2


def _amplitude_fade(call, grid, tier, start, end, start_db, end_db):
    """Raised-cosine gain fade expressed as dB points for Praat's amplitude tiers.

    A straight dB ramp to/from -300 concentrates nearly the entire audible
    transition at one edge. Interpolating linear gain avoids that dead interval.
    """
    levels = 10 ** (np.array([start_db, end_db]) / 20)
    for fraction in np.linspace(0., 1., 17):
        blend = .5 * (1 - np.cos(np.pi * fraction))
        gain = levels[0] * (1 - blend) + levels[1] * blend
        call(grid, f"Add {tier} amplitude point", float(start + fraction * (end - start)),
             float(20 * np.log10(max(gain, 1e-15))))


def synthesize_syllable(**parameters) -> np.ndarray:
    """Return a writable copy of a cached base token for modifier/polarity pairs."""
    return _synthesize_syllable(**parameters).copy()


@lru_cache(maxsize=8)
def _synthesize_syllable(*, consonant: str, vowel: str, fundamental_hz: float,
                        duration_sec: float, sample_rate: float) -> np.ndarray:
    """Synthesize a vowel or CV, with fixed voiced F0 and independent duration.

    Praat's frication source is stochastic and is not controlled by the NumPy
    seed. Reuse the exported WAV for identical exemplars and polarity pairs.
    Calls are serialized because Praat uses process-global internal state.
    """
    try:
        from parselmouth.praat import call
    except ImportError as exc:
        raise RuntimeError("Speech synthesis requires: python -m pip install praat-parselmouth") from exc
    if vowel not in VOWEL_FORMANTS or (consonant and consonant not in CONSONANTS):
        raise ValueError("Choose vowel a/e/i/o/u and consonant b/d/g/p/t/k/s/f or none.")
    if not .05 <= duration_sec <= 30 or not 40 <= fundamental_hz <= 1000:
        raise ValueError("Speech requires duration >= 50 ms and voiced F0 between 40 and 1000 Hz.")
    with _PRAAT_LOCK:
        grid = call("Create KlattGrid", consonant + vowel, 0, duration_sec, 6, 0, 0,
                    FRICATION_FORMANT, 0, 0, 0)
        call(grid, "Add pitch point", 0, fundamental_hz)
        end_formants = (*VOWEL_FORMANTS[vowel], 3300., 3750., 4900.)
        start_formants = list(end_formants)
        voice_start = 0.
        if consonant:
            locus, centre, bandwidth, voice_start = CONSONANTS[consonant]
            voice_start = min(voice_start, duration_sec * .25)
            start_formants[:2] = [350., locus]
            # Release/frication overlaps the first audible voiced cycle rather
            # than switching off before the phonation source has started.
            release_hold = voice_start * .8 if consonant in {"s", "f"} else min(.008, voice_start * .8)
            if consonant == "d":
                # A brief main burst, followed by a quieter release-to-voicing
                # bridge, avoids sustaining a harsh noise plateau for 8 ms.
                release_hold = min(.004, release_hold)
            release_end = min(voice_start + .004, duration_sec * .8)
            if consonant in {"p", "t", "k"}:
                release_end = min(.012, release_end)
            if consonant == "d":
                _amplitude_fade(call, grid, "frication", 0., .0005, -300., 70.)
            else:
                call(grid, "Add frication amplitude point", 0., 70.)
            _amplitude_fade(call, grid, "frication", release_hold, release_end, 70., -300.)
            call(grid, "Add frication formant frequency point", FRICATION_FORMANT, 0, centre)
            call(grid, "Add frication formant bandwidth point", FRICATION_FORMANT, 0, bandwidth)
            call(grid, "Add frication formant amplitude point", FRICATION_FORMANT, 0, 0)
            call(grid, "Add voicing amplitude point", 0, -300.)
            if consonant in {"p", "t", "k"}:
                # Aspiration bridges the release and the deliberately delayed
                # voicing of voiceless stops; it is filtered by the vocal tract.
                call(grid, "Add aspiration amplitude point", 0., -300.)
                aspiration_start = min(.004, voice_start * .25)
                _amplitude_fade(call, grid, "aspiration", aspiration_start,
                                min(.008, voice_start * .5), -300., 60.)
                _amplitude_fade(call, grid, "aspiration", voice_start,
                                min(voice_start + .004, duration_sec * .8), 60., -300.)
        _amplitude_fade(call, grid, "voicing", voice_start,
                        min(voice_start + .002, duration_sec * .8), -300., 80.)
        transition_end = min(voice_start + .030, duration_sec * .75)
        for index, (start, end, bw) in enumerate(zip(
            start_formants, end_formants, (80., 110., 140., 190., 250., 300.)
        ), 1):
            call(grid, "Add oral formant frequency point", index, voice_start, start)
            call(grid, "Add oral formant frequency point", index, transition_end, end)
            call(grid, "Add oral formant bandwidth point", index, 0, bw)
        sound = call(grid, "To Sound")  # Praat's default 44.1 kHz synthesis.
        samples = sound.values[0].copy()
        source_rate = sound.sampling_frequency
    ratio = Fraction(float(sample_rate) / source_rate).limit_denominator(10000)
    samples = resample_poly(samples, ratio.numerator, ratio.denominator)
    count = round(duration_sec * sample_rate)
    samples = np.pad(samples, (0, max(0, count - len(samples))))[:count]
    return samples - np.mean(samples)
