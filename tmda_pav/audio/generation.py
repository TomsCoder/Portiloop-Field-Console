# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One typed waveform API for tasks and the sound-design console.

SoundSpec is JSON-serializable with dataclasses.asdict. All levels are digital,
not acoustic dB SPL. RMS matching precedes gaps, polarity, and playback gain.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from scipy.signal import butter, resample, sosfiltfilt

from .stimuli import (
    _generate_pink_noise, _insert_gap, _normalize_peak, _normalize_rms,
    load_normalized_wav,
)


@dataclass
class SoundSpec:
    kind: str = "tone"
    duration_sec: float = .2
    frequency_hz: float = 1000.
    pitch_semitones: float = 0.
    target_rms: float = .1
    onset_ramp_ms: float = 2.
    offset_ramp_ms: float = 2.
    gap_onset_sec: float | None = None
    gap_duration_sec: float = 0.
    gap_ramp_ms: float = 1.
    polarity: int = 1
    noise_color: str = "pink"
    bandwidth_hz: float = 0.  # Zero means broadband.
    timbre: str = "sine"
    harmonics_db: tuple[float, ...] | None = None  # H1 must be 0 dB.
    consonant: str = "d"
    vowel: str = "a"
    token_path: str = ""
    random_seed: int = 42
    mbrola_executable: str = ""
    mbrola_voice_path: str = ""
    consonant_duration_ms: float = 20.
    burst_envelope: str = "blackman"
    burst_cycles: float = 5.
    burst_rise_cycles: float = 2.
    burst_plateau_cycles: float = 1.


def sound_duration_sec(spec: SoundSpec) -> float:
    """Resolve cycle-defined ABR duration; other sources use duration_sec."""
    if spec.kind == "abr_tone_burst":
        from .abr import tone_burst_duration
        return tone_burst_duration(
            spec.frequency_hz * 2 ** (spec.pitch_semitones / 12), spec.burst_cycles,
            spec.burst_envelope, spec.burst_rise_cycles, spec.burst_plateau_cycles)
    return spec.duration_sec


def music_note_to_hz(note: str) -> float:
    """Scientific pitch notation, including flats and negative octaves (A4=440)."""
    note = str(note).strip().replace("\N{MUSIC FLAT SIGN}", "b").replace("\N{MUSIC SHARP SIGN}", "#")
    match = re.fullmatch(r"([A-Ga-g])([#bB]?)(-?\d+)", note)
    if not match:
        raise ValueError(f"Invalid musical note: {note}")
    letter, accidental, octave = match.groups()
    semitone = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[letter.upper()]
    semitone += {"": 0, "#": 1, "b": -1, "B": -1}[accidental]
    return float(440 * 2 ** ((12 * (int(octave) + 1) + semitone - 69) / 12))


def _harmonic_wave(count, sample_rate, frequency, timbre, harmonics_db):
    """Add only harmonics below Nyquist; never alias a square/saw oscillator."""
    phase = 2 * np.pi * frequency * np.arange(count) / sample_rate
    maximum = int(np.ceil(sample_rate / (2 * frequency))) - 1
    if harmonics_db is not None:
        levels = np.asarray(harmonics_db, dtype=float)
        if levels.ndim != 1 or not 1 <= len(levels) <= 256 or not np.all(np.isfinite(levels)):
            raise ValueError("Supply 1-256 finite harmonic levels in dB relative to F0.")
        if levels[0] != 0 or np.any(np.abs(levels) > 120):
            raise ValueError("H1 must be 0 dB; harmonic levels must be between -120 and +120 dB.")
        weights = 10 ** (levels / 20.)
    elif timbre == "sine":
        weights = [1.]
    elif timbre == "soft":
        weights = [1., .22, .08]
    elif timbre == "bright":
        weights = 1 / np.arange(1, 7)
    elif timbre in {"triangle", "square", "sawtooth"}:
        n = np.arange(1, min(maximum, 4096) + 1)
        if timbre == "triangle":
            weights = np.where(n % 2, (-1.) ** ((n - 1) // 2) / n ** 2, 0.)
        elif timbre == "square":
            weights = np.where(n % 2, 1. / n, 0.)
        else:
            weights = -1. / n
    else:
        raise ValueError(f"Unknown timbre: {timbre}")
    result = np.zeros(count)
    for harmonic, weight in enumerate(weights[:maximum], 1):
        if weight:
            result += weight * np.sin(harmonic * phase)
    return result


def generate_sound(spec: SoundSpec | dict, *, sample_rate: float = 48000,
                   rng: np.random.Generator | None = None,
                   normalization: str = "rms", target_peak: float = 1.,
                   amplitude: float = 1.) -> np.ndarray:
    """Generate mono floating-point audio without opening a playback device.

    Order: source -> ramps -> RMS -> gap -> polarity/gain. Legacy peak mode
    instead peak-normalizes before ramps. There is no automatic limiting or
    post-gap renormalization. Call assert_playable before writing/playing audio.
    ABR clicks/bursts use their own gating, not the generic outer ramps.
    Tone-burst duration is derived from cycles and the pitch-shifted carrier.
    NumPy seeds control noise; Praat's speech frication is stochastic.
    """
    if isinstance(spec, dict):
        spec = SoundSpec(**spec)
    numbers = [sample_rate, spec.duration_sec, spec.frequency_hz, spec.pitch_semitones,
               spec.target_rms, spec.onset_ramp_ms, spec.offset_ramp_ms,
               spec.gap_duration_sec, spec.gap_ramp_ms, spec.bandwidth_hz, amplitude, target_peak]
    if not np.all(np.isfinite(numbers)):
        raise ValueError("Sound parameters must be finite numbers.")
    if not 1 <= sample_rate <= 192000 or sample_rate != int(sample_rate):
        raise ValueError("Sample rate must be a positive integer no greater than 192000 Hz.")
    if spec.target_rms <= 0 or target_peak <= 0 or amplitude < 0:
        raise ValueError("RMS/peak must be positive and amplitude non-negative.")
    if spec.polarity not in (-1, 1) or abs(spec.pitch_semitones) > 96:
        raise ValueError("Polarity must be +1/-1; pitch shift must be within +/-96 semitones.")
    duration = sound_duration_sec(spec)
    minimum = 1 if spec.kind == "abr_click" else 4
    if not 0 < duration <= 30 or round(duration * sample_rate) < minimum:
        raise ValueError(f"Duration must produce at least {minimum} sample(s) and be at most 30 s.")
    count = round(duration * sample_rate)
    abr = spec.kind in {"abr_click", "abr_tone_burst"}
    ramp_lengths = ([0, 0] if abr else
                    [round(ms * sample_rate / 1000) for ms in (spec.onset_ramp_ms, spec.offset_ramp_ms)])
    if min(spec.onset_ramp_ms, spec.offset_ramp_ms, spec.gap_duration_sec,
           spec.gap_ramp_ms, spec.bandwidth_hz) < 0 or sum(ramp_lengths) > count:
        raise ValueError("Ramps/gaps/bandwidth must be non-negative; outer ramps must fit the sound.")
    if spec.gap_onset_sec is not None:
        if not np.isfinite(spec.gap_onset_sec) or spec.gap_onset_sec < 0 or spec.gap_onset_sec + spec.gap_duration_sec > duration + 1e-12:
            raise ValueError("The complete gap must be inside the sound.")
        if spec.gap_duration_sec and round(spec.gap_duration_sec * sample_rate) == 0:
            raise ValueError("Gap must contain at least one sample.")
    elif spec.gap_duration_sec:
        raise ValueError("Set a gap onset when requesting a gap.")
    frequency = spec.frequency_hz * 2 ** (spec.pitch_semitones / 12)
    pitched = spec.kind in {"tone", "music", "speech", "speech_mbrola", "abr_tone_burst"} or (spec.kind == "noise" and spec.bandwidth_hz)
    if pitched and not 0 < frequency < sample_rate / 2:
        raise ValueError("Frequency after pitch shift must be positive and below Nyquist.")
    rng = np.random.default_rng(spec.random_seed) if rng is None else rng
    if spec.kind == "abr_click":
        from .abr import click
        waveform = click(duration, sample_rate)
    elif spec.kind == "abr_tone_burst":
        from .abr import tone_burst
        waveform, _ = tone_burst(frequency, sample_rate, spec.burst_cycles,
                                 spec.burst_envelope, spec.burst_rise_cycles,
                                 spec.burst_plateau_cycles)
    elif spec.kind in {"tone", "music"}:
        waveform = _harmonic_wave(count, sample_rate, frequency, spec.timbre, spec.harmonics_db)
    elif spec.kind == "noise":
        if spec.noise_color not in {"white", "pink"}:
            raise ValueError("Noise color must be white or pink.")
        # Generate padding before narrow-band filtering, then keep the middle.
        padding = max(round(.1 * sample_rate), round(8 * sample_rate / spec.bandwidth_hz)) if spec.bandwidth_hz else 0
        if padding > 30 * sample_rate:
            raise ValueError("Noise bandwidth is too narrow (minimum practical bandwidth: 0.27 Hz).")
        size = count + 2 * padding
        waveform = rng.standard_normal(size) if spec.noise_color == "white" else _generate_pink_noise(size, sample_rate, rng)
        if spec.bandwidth_hz:
            low, high = frequency - spec.bandwidth_hz / 2, frequency + spec.bandwidth_hz / 2
            if not 0 < low < high < sample_rate / 2:
                raise ValueError("The entire noise band must lie between 0 Hz and Nyquist.")
            sos = butter(4, [low, high], btype="bandpass", fs=sample_rate, output="sos")
            waveform = sosfiltfilt(sos, waveform)[padding:padding + count]
        elif spec.pitch_semitones:
            raise ValueError("Broadband noise has no fundamental pitch; select a bandwidth to shift its centre.")
    elif spec.kind == "speech":
        from .speech import synthesize_syllable
        waveform = synthesize_syllable(consonant=spec.consonant, vowel=spec.vowel,
                                      fundamental_hz=frequency, duration_sec=spec.duration_sec,
                                      sample_rate=sample_rate)
    elif spec.kind == "speech_mbrola":
        from .mbrola import synthesize_syllable
        waveform = synthesize_syllable(
            consonant=spec.consonant, vowel=spec.vowel, fundamental_hz=frequency,
            duration_sec=spec.duration_sec, sample_rate=sample_rate,
            consonant_duration_ms=spec.consonant_duration_ms,
            executable=spec.mbrola_executable, voice_path=spec.mbrola_voice_path,
        )
    elif spec.kind == "wav":
        waveform, _ = load_normalized_wav(spec.token_path, 1., target_sample_rate=sample_rate)
        if spec.pitch_semitones:
            # Preserve the existing external-token pitch/crop behavior.
            waveform = resample(waveform, max(2, round(len(waveform) / 2 ** (spec.pitch_semitones / 12))))
        waveform = np.pad(waveform, (0, max(0, count - len(waveform))))[:count]
    else:
        raise ValueError(f"Unknown sound type: {spec.kind}")
    if normalization == "peak":
        waveform = _normalize_peak(waveform, target_peak)
    elif normalization not in {"rms", "none"}:
        raise ValueError("Normalization must be rms, peak, or none.")
    for length, is_offset in zip(ramp_lengths, (False, True)):
        if length:
            ramp = .5 * (1 - np.cos(np.linspace(0, np.pi, length)))
            if is_offset:
                waveform[-length:] *= ramp[::-1]
            else:
                waveform[:length] *= ramp
    if normalization == "rms":
        waveform = _normalize_rms(waveform, spec.target_rms)
    if spec.gap_onset_sec is not None and spec.gap_duration_sec > 0:
        waveform = _insert_gap(waveform, sample_rate, spec.gap_onset_sec,
                               spec.gap_duration_sec, spec.gap_ramp_ms)
    return waveform * spec.polarity * amplitude


def assert_playable(waveform: np.ndarray) -> None:
    """Reject invalid/clipping audio rather than silently changing its level."""
    values = np.asarray(waveform)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("Audio must be a nonempty finite mono waveform.")
    peak = float(np.max(np.abs(values)))
    if peak > 1 + 1e-12:
        raise ValueError(f"Audio would clip (peak {peak:.3f}). Reduce RMS or layer/master gain.")
