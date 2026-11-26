# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shared audio-output discovery and PsychoPy startup configuration."""

from __future__ import annotations

import argparse
import os
import sys


AUDIO_DEVICE_ENV = "FATIGUEMMN_AUDIO_DEVICE"
AUDIO_LIBRARY_ENV = "FATIGUEMMN_AUDIO_LIBRARY"
AUDIO_VOLUME_ENV = "FATIGUEMMN_AUDIO_VOLUME_PCT"
AUDIO_LIBRARIES = ["ptb", "sounddevice", "pyo", "pygame"]
VALID_AUDIO_LIBRARIES = tuple(AUDIO_LIBRARIES)
DEFAULT_AUDIO_VOLUME_PCT = 50.0


def requested_audio_device(argv=None) -> str:
    """Read the requested output before psychopy.sound imports its backend."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--audio-device",
        default=os.environ.get(AUDIO_DEVICE_ENV, ""),
    )
    args, _unknown = parser.parse_known_args(argv)
    return str(args.audio_device or "").strip()


def requested_audio_volume_pct(argv=None) -> float:
    """Read and validate the shared PsychoPy stream gain percentage."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--audio-volume-pct",
        default=os.environ.get(AUDIO_VOLUME_ENV, DEFAULT_AUDIO_VOLUME_PCT),
        type=float,
    )
    args, _unknown = parser.parse_known_args(argv)
    value = float(args.audio_volume_pct)
    if not 0.0 < value <= 100.0:
        raise ValueError("Audio stream gain must be greater than 0 and at most 100 percent.")
    return value


def requested_audio_library(argv=None) -> str:
    """Read the output backend selected by the experiment console."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--audio-library",
        default=os.environ.get(AUDIO_LIBRARY_ENV, ""),
    )
    args, _unknown = parser.parse_known_args(argv)
    library = str(args.audio_library or "").strip().lower()
    if library and library not in VALID_AUDIO_LIBRARIES:
        raise ValueError(
            f"Audio library must be one of: {', '.join(VALID_AUDIO_LIBRARIES)}."
        )
    return library


def audio_volume_factor(volume_pct: float) -> float:
    """Convert a validated percentage into PsychoPy's 0-1 volume scale."""
    value = float(volume_pct)
    if not 0.0 < value <= 100.0:
        raise ValueError("Audio stream gain must be greater than 0 and at most 100 percent.")
    return value / 100.0


def configure_psychopy_audio(
    prefs,
    device_name: str,
    audio_library: str = "",
) -> None:
    """Configure PsychoPy with the same backend used to discover the endpoint."""
    library = str(audio_library or "").strip().lower()
    if library and library not in VALID_AUDIO_LIBRARIES:
        raise ValueError(
            f"Audio library must be one of: {', '.join(VALID_AUDIO_LIBRARIES)}."
        )
    prefs.hardware["audioLib"] = (
        [library] + [item for item in AUDIO_LIBRARIES if item != library]
        if library else list(AUDIO_LIBRARIES)
    )
    if library == "ptb" and sys.platform == "win32":
        # Device discovery uses the same WASAPI-only view below. Without this,
        # PortAudio names from MME/WDM-KS can be offered but rejected at playback.
        prefs.hardware["audioWASAPIOnly"] = True
    if device_name:
        prefs.hardware["audioDevice"] = device_name
        backend = f" via {library}" if library else ""
        print(f"[audio] Requested output: {device_name}{backend}")


def query_audio_output_devices() -> tuple[list[dict], str, str]:
    """Return available outputs without opening or retaining an audio stream."""
    errors = []
    profiles = []
    backend = ""

    try:
        import psychtoolbox.audio as ptb_audio

        query_options = {}
        wasapi_only = sys.platform == "win32"
        if wasapi_only:
            query_options["device_type"] = 13
        profiles = [
            {
                "name": str(profile.get("DeviceName", "")).strip(),
                "channels": int(profile.get("NrOutputChannels", 0) or 0),
                "sample_rate": float(profile.get("DefaultSampleRate", 0) or 0),
            }
            for profile in ptb_audio.get_devices(**query_options)
            if int(profile.get("NrOutputChannels", 0) or 0) > 0
        ]
        backend = "Psychtoolbox/WASAPI" if wasapi_only else "Psychtoolbox"
    except Exception as exc:
        errors.append(f"Psychtoolbox: {exc}")

    if not profiles:
        try:
            import sounddevice

            profiles = [
                {
                    "name": str(profile.get("name", "")).strip(),
                    "channels": int(profile.get("max_output_channels", 0) or 0),
                    "sample_rate": float(profile.get("default_samplerate", 0) or 0),
                }
                for profile in sounddevice.query_devices()
                if int(profile.get("max_output_channels", 0) or 0) > 0
            ]
            backend = "sounddevice"
        except Exception as exc:
            errors.append(f"sounddevice: {exc}")

    devices = []
    seen_names = set()
    for profile in profiles:
        name = profile["name"]
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        details = [f"{profile['channels']} out"]
        if profile["sample_rate"] > 0:
            details.append(f"{profile['sample_rate'] / 1000.0:g} kHz")
        devices.append({
            "name": name,
            "label": f"{name}  ({', '.join(details)})",
            "library": "ptb" if backend.startswith("Psychtoolbox") else "sounddevice",
        })

    return devices, backend, "; ".join(errors)


def query_audio_input_devices() -> tuple[list[dict], str]:
    """Return microphone devices available through sounddevice."""
    try:
        import sounddevice

        profiles = [
            {
                "name": str(profile.get("name", "")).strip(),
                "channels": int(profile.get("max_input_channels", 0) or 0),
                "sample_rate": float(profile.get("default_samplerate", 0) or 0),
            }
            for profile in sounddevice.query_devices()
            if int(profile.get("max_input_channels", 0) or 0) > 0
        ]
    except Exception as exc:
        return [], str(exc)

    devices = []
    seen_names = set()
    for profile in profiles:
        name = profile["name"]
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        details = [f"{profile['channels']} in"]
        if profile["sample_rate"] > 0:
            details.append(f"{profile['sample_rate'] / 1000.0:g} kHz")
        devices.append({
            "name": name,
            "label": f"{name}  ({', '.join(details)})",
            "sample_rate": profile["sample_rate"],
        })
    return devices, ""


_SCAN_TIMEOUT_S = 20.0


def scan_audio_devices_fresh() -> tuple[tuple[list[dict], str, str], tuple[list[dict], str]]:
    """Scan outputs and microphones in a new process.

    PortAudio (used by both Psychtoolbox and sounddevice) reads the device list
    once per process, so earphones plugged in after the first scan stay
    invisible in-process. A short-lived child process always sees the current
    hardware. Falls back to an in-process scan if the child fails.
    """
    import json
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(root), env.get("PYTHONPATH", "")) if part
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "tmda_pav.audio.output", "--scan-devices-json"],
            capture_output=True,
            text=True,
            timeout=_SCAN_TIMEOUT_S,
            cwd=str(root),
            env=env,
        )
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        if completed.returncode == 0 and lines:
            payload = json.loads(lines[-1])
            outputs = payload["outputs"]
            inputs = payload["inputs"]
            return (
                (list(outputs[0]), str(outputs[1]), str(outputs[2])),
                (list(inputs[0]), str(inputs[1])),
            )
    except Exception:
        pass
    return query_audio_output_devices(), query_audio_input_devices()


def _scan_devices_main() -> None:
    import json

    print(json.dumps({
        "outputs": list(query_audio_output_devices()),
        "inputs": list(query_audio_input_devices()),
    }), flush=True)


if __name__ == "__main__" and "--scan-devices-json" in sys.argv:
    _scan_devices_main()
