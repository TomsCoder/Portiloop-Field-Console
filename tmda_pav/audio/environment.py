# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Record and describe a quiet environmental microphone baseline."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
from scipy.io import wavfile


def record_environment_baseline(
    environment_dir: str,
    *,
    duration_sec: float,
    microphone_name: str,
    sample_rate: float | None = None,
) -> dict:
    """Record mono audio and save a WAV plus digital-level (dBFS) metrics."""
    import sounddevice

    duration_sec = float(duration_sec)
    if not 1.0 <= duration_sec <= 300.0:
        raise ValueError("Environment baseline duration must be between 1 and 300 seconds.")
    if not microphone_name:
        raise ValueError("Select a microphone before recording the environment baseline.")

    device_info = sounddevice.query_devices(microphone_name, "input")
    recording_rate = float(sample_rate or device_info["default_samplerate"])
    if recording_rate <= 0:
        raise RuntimeError("The selected microphone does not report a usable sample rate.")

    n_samples = int(round(duration_sec * recording_rate))
    samples = sounddevice.rec(
        n_samples,
        samplerate=recording_rate,
        channels=1,
        dtype="float32",
        device=microphone_name,
        blocking=True,
    ).reshape(-1)

    finite = samples[np.isfinite(samples)]
    if not finite.size:
        raise RuntimeError("The microphone recording did not contain valid samples.")
    rms = float(np.sqrt(np.mean(finite ** 2)))
    peak = float(np.max(np.abs(finite)))
    floor = np.finfo(float).tiny
    rms_dbfs = float(20.0 * np.log10(max(rms, floor)))
    peak_dbfs = float(20.0 * np.log10(max(peak, floor)))

    os.makedirs(environment_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    stem = f"environment_baseline_{timestamp.strftime('%Y%m%dT%H%M%SZ')}"
    wav_path = os.path.join(environment_dir, f"{stem}.wav")
    json_path = os.path.join(environment_dir, f"{stem}.json")
    wavfile.write(wav_path, int(round(recording_rate)), samples.astype(np.float32))

    result = {
        "recorded_at_utc": timestamp.isoformat(),
        "duration_sec": duration_sec,
        "sample_rate_hz": recording_rate,
        "microphone": microphone_name,
        "microphone_input_channels": int(device_info.get("max_input_channels", 0) or 0),
        "microphone_gain": "not_exposed_by_sounddevice",
        "rms_linear_full_scale": rms,
        "peak_linear_full_scale": peak,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "level_reference": "dBFS",
        "level_note": (
            "Digital microphone level only. Convert to dB SPL only with a separately "
            "measured calibration for this microphone and input-gain setting."
        ),
        "audio_file": os.path.basename(wav_path),
        "metrics_file": os.path.basename(json_path),
    }
    temporary_path = f"{json_path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as metrics_file:
        json.dump(result, metrics_file, indent=2)
    os.replace(temporary_path, json_path)
    result["wav_path"] = wav_path
    result["json_path"] = json_path
    return result
