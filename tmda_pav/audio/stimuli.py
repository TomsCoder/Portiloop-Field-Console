# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compatibility adapters and low-level amplitude/envelope helpers.

New code uses audio.generation.generate_sound. Existing task imports remain
supported and delegate to that same generator without changing calibrated
noise levels. Device opening remains the runnable task's responsibility.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample


def _generate_pink_noise(
    sample_count: int,
    sample_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate pink noise using the experiment's established FFT shaping."""
    white = rng.standard_normal(sample_count)
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / sample_rate)
    frequencies = frequencies.copy()
    frequencies[0] = frequencies[1] if len(frequencies) > 1 else 1.0
    return np.fft.irfft(spectrum / np.sqrt(frequencies), sample_count)


def _normalize_rms(waveform: np.ndarray, target_rms: float) -> np.ndarray:
    """Scale a non-silent waveform to an exact unweighted RMS."""
    values = np.asarray(waveform, dtype=float)
    rms = float(np.sqrt(np.mean(values ** 2)))
    if not np.isfinite(rms) or rms <= np.finfo(float).eps:
        raise ValueError("Cannot RMS-normalize a silent or invalid waveform.")
    return values * (float(target_rms) / rms)


def _normalize_peak(waveform: np.ndarray, target_peak: float) -> np.ndarray:
    """Peak-normalize a waveform for legacy timing diagnostics."""
    values = np.asarray(waveform, dtype=float)
    peak = float(np.max(np.abs(values)))
    if not np.isfinite(peak) or peak <= np.finfo(float).eps:
        raise ValueError("Cannot peak-normalize a silent or invalid waveform.")
    return values * (float(target_peak) / peak)


def _apply_outer_ramp(
    waveform: np.ndarray,
    sample_rate: float,
    ramp_ms: float,
) -> np.ndarray:
    """Apply a raised-cosine onset and offset ramp to prevent clicks."""
    ramp_samples = int(round(ramp_ms / 1000.0 * sample_rate))
    if ramp_samples <= 0 or 2 * ramp_samples >= len(waveform):
        return waveform
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp_samples)))
    result = np.asarray(waveform, dtype=float).copy()
    result[:ramp_samples] *= ramp
    result[-ramp_samples:] *= ramp[::-1]
    return result


def _insert_gap(
    waveform: np.ndarray,
    sample_rate: float,
    onset_sec: float,
    duration_sec: float,
    ramp_ms: float,
) -> np.ndarray:
    """Insert a silent, linearly ramped gap without renormalizing afterward.

    Linear ramps retain the established MMN stimuli. Zero disables gap ramps.
    """
    result = np.asarray(waveform, dtype=float).copy()
    start = int(round(onset_sec * sample_rate))
    stop = min(start + int(round(duration_sec * sample_rate)), len(result))
    ramp_samples = max(0, int(round(ramp_ms / 1000.0 * sample_rate)))
    if start < 0 or start >= len(result) or stop <= start:
        raise ValueError("The requested gap must fall inside the waveform.")
    if ramp_samples and start - ramp_samples >= 0:
        result[start - ramp_samples:start] *= np.linspace(1.0, 0.0, ramp_samples)
    result[start:stop] = 0.0
    if ramp_samples and stop + ramp_samples <= len(result):
        result[stop:stop + ramp_samples] *= np.linspace(0.0, 1.0, ramp_samples)
    return result


def make_noise_burst(
    *,
    noise_type: str,
    duration_sec: float,
    sample_rate: float,
    rng: np.random.Generator,
    target_rms: float | None = None,
    normalization: str = "rms",
    target_peak: float = 1.0,
    amplitude: float = 1.0,
    outer_ramp_ms: float = 1.0,
    gap_onset_sec: float | None = None,
    gap_duration_sec: float = 0.0,
    gap_ramp_ms: float = 1.0,
) -> np.ndarray:
    """Build one normalized white- or pink-noise stimulus.

    RMS mode generates noise, ramps the outside edges, normalizes RMS, inserts
    any deviant gap, then applies calibrated amplitude. Peak mode preserves the
    older delay-diagnostic behavior. Gaps are never renormalized because doing
    so would introduce an additional level cue.
    """
    from .generation import SoundSpec, generate_sound

    if normalization == "rms" and target_rms is None:
        raise ValueError("target_rms is required for RMS normalization.")
    return generate_sound(
        SoundSpec(kind="noise", noise_color=noise_type, duration_sec=duration_sec,
                  target_rms=target_rms if target_rms is not None else .1,
                  onset_ramp_ms=outer_ramp_ms, offset_ramp_ms=outer_ramp_ms,
                  gap_onset_sec=gap_onset_sec, gap_duration_sec=gap_duration_sec,
                  gap_ramp_ms=gap_ramp_ms),
        sample_rate=sample_rate, rng=rng, normalization=normalization,
        target_peak=target_peak, amplitude=amplitude,
    )


def make_latency_pulse(
    *,
    sample_rate: float,
    amplitude: float,
    frequency_hz: float = 1000.0,
    duration_sec: float = 0.020,
    ramp_ms: float = 0.25,
) -> np.ndarray:
    """Create the short tone pulse used by electrical audio-loopback checks."""
    sample_count = int(round(float(duration_sec) * float(sample_rate)))
    if sample_count < 4:
        raise ValueError("The latency pulse must contain at least four samples.")
    if not 0.0 < float(amplitude) <= 1.0:
        raise ValueError("Latency pulse amplitude must be greater than zero and at most one.")
    from .generation import SoundSpec, generate_sound

    return generate_sound(
        SoundSpec(kind="tone", duration_sec=duration_sec, frequency_hz=frequency_hz,
                  onset_ramp_ms=ramp_ms, offset_ramp_ms=ramp_ms),
        sample_rate=sample_rate, normalization="none", amplitude=amplitude,
    )


def load_normalized_wav(
    path: str,
    target_peak: float,
    *,
    target_sample_rate: float | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, float]:
    """Load a WAV, remove DC, peak-normalize, and optionally resample it."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Audio file not found: {path}")
    sample_rate, samples = wavfile.read(path)
    original_dtype = samples.dtype
    samples = np.asarray(samples, dtype=np.float64)
    if np.issubdtype(original_dtype, np.unsignedinteger):
        midpoint = (np.iinfo(original_dtype).max + 1) / 2.0
        samples = (samples - midpoint) / midpoint
    elif np.issubdtype(original_dtype, np.signedinteger):
        samples /= max(abs(np.iinfo(original_dtype).min), np.iinfo(original_dtype).max)

    samples -= np.mean(samples, axis=0, keepdims=True)
    peak = float(np.max(np.abs(samples)))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f"The WAV contains no usable audio: {path}")
    samples = samples / peak * float(np.clip(target_peak, 0.0, 1.0))
    if mono and samples.ndim == 2:
        samples = samples.mean(axis=1)
    if target_sample_rate is not None and float(sample_rate) != float(target_sample_rate):
        new_length = int(round(len(samples) * target_sample_rate / sample_rate))
        samples = resample(samples, new_length)
        sample_rate = float(target_sample_rate)
    return samples, float(sample_rate)
