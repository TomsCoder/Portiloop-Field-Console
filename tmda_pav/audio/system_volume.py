# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Best-effort operating-system output-volume setup and verification."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class OutputVolumeStatus:
    verified: bool
    actual_pct: float | None
    message: str


def _run(command: list[str]) -> str:
    result = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=8,
    )
    return result.stdout.strip()


def _macos_volume(target_pct: float) -> float:
    _run(["osascript", "-e", f"set volume output volume {round(target_pct)}"])
    output = _run([
        "osascript",
        "-e",
        "output volume of (get volume settings)",
    ])
    return float(output)


def _windows_volume(target_pct: float) -> float:
    from ctypes import POINTER, cast

    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    speakers = AudioUtilities.GetSpeakers()
    interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    endpoint = cast(interface, POINTER(IAudioEndpointVolume))
    endpoint.SetMasterVolumeLevelScalar(float(target_pct) / 100.0, None)
    return float(endpoint.GetMasterVolumeLevelScalar()) * 100.0


def _linux_volume(target_pct: float) -> float:
    if shutil.which("pactl"):
        _run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{target_pct:g}%"])
        output = _run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])  # read back
        match = re.search(r"(\d+)%", output)
        if match:
            return float(match.group(1))
    if shutil.which("wpctl"):
        _run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{target_pct / 100.0:g}"])
        output = _run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])  # read back
        match = re.search(r"([0-9.]+)", output)
        if match:
            return float(match.group(1)) * 100.0
    raise RuntimeError("Neither pactl nor wpctl is available")


def set_and_verify_output_volume(target_pct: float) -> OutputVolumeStatus:
    """Set the current system output and report whether it reads back correctly."""
    target_pct = float(target_pct)
    try:
        system = platform.system()
        if system == "Darwin":
            actual = _macos_volume(target_pct)
        elif system == "Windows":
            actual = _windows_volume(target_pct)
        elif system == "Linux":
            actual = _linux_volume(target_pct)
        else:
            raise RuntimeError(f"Unsupported operating system: {system}")
    except Exception as exc:
        return OutputVolumeStatus(
            False,
            None,
            f"Computer output level could not be verified ({exc}). Set it to {target_pct:g}% manually.",
        )

    verified = abs(actual - target_pct) <= 1.0
    if verified:
        message = f"Computer output level verified at {actual:g}%."
    else:
        message = (
            f"Computer output reads {actual:g}%, not {target_pct:g}%. "
            f"Set it to {target_pct:g}% manually."
        )
    return OutputVolumeStatus(verified, actual, message)
