# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Translate multi-feature MMN protocols into shared sound specifications."""

from __future__ import annotations

import numpy as np

from .generation import SoundSpec, assert_playable, generate_sound, music_note_to_hz


def deviant_timing_offset_sec(protocol: dict, stimulus_id: str) -> float:
    """Return the configured temporal displacement for one deviant."""
    if stimulus_id == "standard":
        return 0.0
    deviant = next(item for item in protocol["deviants"] if item["id"] == stimulus_id)
    features = deviant["features"]
    jitter = float(features.get("jitter", {}).get("offset_ms", 0.0))
    rhythm = float(features.get("rhythm", {}).get("soa_delta_ms", 0.0))
    return (jitter + rhythm) / 1000.0


def build_multifeature_waveform(protocol: dict, stimulus_id: str, *, sample_rate: float,
                               rng: np.random.Generator, calibrated_amplitude: float) -> np.ndarray:
    """Build a token; gaps/omissions/intensity never cause renormalization."""
    standard = protocol["standard"]
    features = {} if stimulus_id == "standard" else next(
        item["features"] for item in protocol["deviants"] if item["id"] == stimulus_id
    )
    sound_type = protocol["sound_type"]
    kind = {"broadband_noise": "noise", "narrowband_noise": "noise", "tones": "tone",
            "music_notes": "music", "speech_tokens": "wav"}[sound_type]
    timbre = features.get("timbre", {})
    duration = (float(standard["duration_ms"]) + float(features.get("duration", {}).get("delta_ms", 0))) / 1000
    if features.get("omission", {}).get("enabled"):
        return np.zeros(round(duration * sample_rate))
    gap = features.get("gap", {})
    semitones = float(features.get("pitch", {}).get("semitones", 0.))
    if sound_type == "broadband_noise":
        semitones = 0.  # Broadband noise has no fundamental pitch.
    spec = SoundSpec(
        kind=kind, duration_sec=duration,
        frequency_hz=music_note_to_hz(standard["music_note"]) if kind == "music" else float(standard["pitch_hz"]),
        pitch_semitones=semitones,
        target_rms=float(standard["target_rms"]),
        noise_color=standard["noise_color"],
        bandwidth_hz=float(standard["bandwidth_hz"]) if sound_type == "narrowband_noise" else 0.,
        timbre=str(timbre.get("value", standard["timbre"])),
        token_path=timbre.get("token_path", standard["token_path"]),
        onset_ramp_ms=float(standard["outer_ramp_ms"]),
        offset_ramp_ms=float(standard["outer_ramp_ms"]),
        gap_onset_sec=float(gap["onset_ms"]) / 1000 if gap else None,
        gap_duration_sec=float(gap.get("duration_ms", 0)) / 1000,
        gap_ramp_ms=min(1., float(gap.get("duration_ms", 0)) / 4),
    )
    gain = float(calibrated_amplitude) * 10 ** (float(features.get("intensity", {}).get("delta_db", 0)) / 20)
    waveform = generate_sound(spec, sample_rate=sample_rate, rng=rng, amplitude=gain)
    assert_playable(waveform)
    return waveform
