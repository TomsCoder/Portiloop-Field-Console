# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Digital ABR sources, adapted from the supplied make_tone_burst.py.

These arrays describe electrical samples, not calibrated acoustic pressure.
Clicks use a rectangular pulse; tone bursts use cycle-based sine gating.
"""

from __future__ import annotations

import numpy as np


def tone_burst_duration(freq, n_cycles=5., envelope="blackman",
                        rise_cycles=2., plateau_cycles=1.) -> float:
    """Requested seconds, using rise + plateau + fall for linear gating."""
    if not np.all(np.isfinite([freq, n_cycles, rise_cycles, plateau_cycles])):
        raise ValueError("Tone-burst parameters must be finite.")
    if freq <= 0 or n_cycles <= 0 or min(rise_cycles, plateau_cycles) < 0:
        raise ValueError("Frequency/cycles must be positive; rise/plateau cycles non-negative.")
    if envelope == "linear":
        n_cycles = 2 * rise_cycles + plateau_cycles
    elif envelope != "blackman":
        raise ValueError("Burst envelope must be blackman or linear.")
    duration = n_cycles / freq
    if not 0 < duration <= 30:
        raise ValueError("Burst duration must be positive and at most 30 s.")
    return duration


def _sample_count(duration_sec, fs, *, minimum):
    if not np.isfinite(fs) or fs != int(fs) or not 1 <= fs <= 192000:
        raise ValueError("Sample rate must be an integer from 1 to 192000 Hz.")
    if not np.isfinite(duration_sec) or not 0 < duration_sec <= 30:
        raise ValueError("Burst duration must be positive and at most 30 s.")
    count = round(fs * duration_sec)
    if count < minimum:
        raise ValueError(f"Burst must contain at least {minimum} sample(s); increase duration or sample rate.")
    return count


def click(duration_sec, fs) -> np.ndarray:
    """Unit-height positive pulse; polarity/level are applied by generate_sound."""
    return np.ones(_sample_count(duration_sec, fs, minimum=1))


def tone_burst(freq, fs, n_cycles=5., envelope="blackman",
               rise_cycles=2., plateau_cycles=1.) -> tuple[np.ndarray, np.ndarray]:
    """Peak-one sine burst and envelope; same gating as the supplied script.

    Durations and linear rise lengths are rounded to whole output samples.
    Reject undersampled/degenerate gates instead of dividing by zero.
    """
    duration = tone_burst_duration(freq, n_cycles, envelope, rise_cycles, plateau_cycles)
    count = _sample_count(duration, fs, minimum=4)
    if freq >= fs / 2:
        raise ValueError("Burst carrier must be below Nyquist.")
    if envelope == "blackman":
        gate = np.blackman(count)
    else:
        rise = round(fs * rise_cycles / freq)
        plateau = count - 2 * rise
        if plateau < 0:
            raise ValueError("Rounded rise/fall lengths exceed the burst; increase sample rate or plateau.")
        gate = np.concatenate([
            np.linspace(0., 1., rise, endpoint=False),
            np.ones(plateau),
            np.linspace(1., 0., rise),
        ])
    wave = np.sin(2 * np.pi * freq * np.arange(count) / fs) * gate
    peak = np.max(np.abs(wave))
    if peak <= np.finfo(float).eps:
        raise ValueError("Burst gate produced silence; increase cycles or sample rate.")
    return wave / peak, gate
