# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Laptop-specific audio-latency calibration paths and validation."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

from tmda_pav.experiment.session import clean_identifier


LAPTOP_DIRECTORY_NAME = "_laptops"
LATENCY_FILENAME = "audio_latency.json"


def laptop_directory(database_dir: str, laptop_id: str) -> str:
    return os.path.join(
        os.path.abspath(os.path.expanduser(database_dir)),
        LAPTOP_DIRECTORY_NAME,
        clean_identifier(laptop_id),
    )


def laptop_latency_file(database_dir: str, laptop_id: str) -> str:
    return os.path.join(laptop_directory(database_dir, laptop_id), LATENCY_FILENAME)


def laptop_latency_runs_directory(database_dir: str, laptop_id: str) -> str:
    return os.path.join(laptop_directory(database_dir, laptop_id), "latency_runs")


def laptop_latency_run_summaries(database_dir: str, laptop_id: str) -> list[dict]:
    """Return saved run summaries, including the short-lived legacy layout."""
    root = Path(laptop_directory(database_dir, laptop_id))
    patterns = (
        "latency_runs/*/audio_latency_summary.json",
        "audiolatency_*/audio_latency_summary.json",
        "audio_latency_*/audio_latency_summary.json",
    )
    summaries = []
    paths = sorted(
        {path for pattern in patterns for path in root.glob(pattern)},
        key=lambda path: path.stat().st_mtime if path.exists() else 0.0,
        reverse=True,
    )
    for path in paths:
        try:
            with path.open(encoding="utf-8") as summary_file:
                summary = json.load(summary_file)
        except (OSError, TypeError, ValueError):
            continue
        if isinstance(summary, dict):
            summary = dict(summary)
            summary["path"] = str(path)
            run_dir = path.parent
            trials_path = run_dir / "audio_latency_trials.csv"
            try:
                with trials_path.open(encoding="utf-8-sig", newline="") as trials_file:
                    delays = []
                    for row in csv.DictReader(trials_file):
                        value = str(row.get("delay_ms", "")).strip()
                        if not value:
                            continue
                        delay = float(value)
                        if math.isfinite(delay):
                            delays.append(delay)
            except (OSError, TypeError, ValueError):
                delays = []
            if len(delays) > int(summary.get("successful_trials") or 0):
                summary["summary_outdated"] = True
                summary["successful_trials"] = len(delays)
                summary["mean_delay_ms"] = sum(delays) / len(delays)
                summary["minimum_delay_ms"] = min(delays)
                summary["maximum_delay_ms"] = max(delays)
                summary["range_ms"] = max(delays) - min(delays)
            state_path = run_dir / "task_state.json"
            try:
                with state_path.open(encoding="utf-8") as state_file:
                    state = json.load(state_file)
                summary["run_status"] = str(state.get("status", "unknown"))
            except (OSError, TypeError, ValueError):
                summary["run_status"] = "unknown"
            summaries.append(summary)
    return summaries


def _missing_calibration_message(database_dir: str, laptop_id: str) -> str:
    summaries = laptop_latency_run_summaries(database_dir, laptop_id)
    if not summaries:
        return f"No audio-latency calibration run exists for laptop '{laptop_id}'."
    latest = summaries[0]
    successes = int(latest.get("successful_trials") or 0)
    attempts = int(latest.get("attempt_count") or latest.get("completed_trials") or 0)
    run_name = Path(str(latest["path"])).parent.name
    if successes <= 0:
        detail = f"0 electrical onsets were detected in {attempts} attempts"
    elif successes >= 10:
        run_status = str(latest.get("run_status", "unknown"))
        delay_range = latest.get("range_ms")
        range_detail = ""
        if delay_range is not None and float(delay_range) > 10.0:
            range_detail = f"; its delay range is {float(delay_range):.2f} ms"
        detail = (
            f"it was not finalized and promoted as the current calibration "
            f"(run status: {run_status}; {successes} detected onsets{range_detail})"
        )
    else:
        detail = (
            f"only {successes} usable electrical onsets were detected; at least 10 "
            "are required"
        )
    return (
        f"Laptop '{laptop_id}' has a saved latency run ({run_name}), but it was not "
        f"accepted as a calibration because {detail}. Resume and complete that run, "
        "or review it before promoting any latency value."
    )


def load_laptop_audio_latency(
    database_dir: str,
    laptop_id: str,
    *,
    audio_device: str = "",
    audio_library: str = "",
    audio_volume_pct: float | None = None,
) -> dict:
    """Load a usable laptop calibration and reject playback-setting mismatches."""
    path = laptop_latency_file(database_dir, laptop_id)
    try:
        with open(path, encoding="utf-8") as calibration_file:
            calibration = json.load(calibration_file)
        mean_delay_ms = float(calibration["mean_delay_ms"])
        successful_trials = int(calibration["successful_trials"])
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            _missing_calibration_message(database_dir, laptop_id)
        ) from exc
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(
            f"The audio-latency calibration for laptop '{laptop_id}' is not usable."
        ) from exc
    if not 0.0 <= mean_delay_ms <= 10000.0 or successful_trials <= 0:
        raise ValueError(
            f"The audio-latency calibration for laptop '{laptop_id}' has invalid results."
        )

    saved_device = str(calibration.get("audio_device", "")).strip()
    if audio_device and saved_device and saved_device != audio_device:
        raise ValueError(
            "The laptop latency calibration used a different sound output: "
            f"saved='{saved_device}', selected='{audio_device}'."
        )
    saved_library = str(calibration.get("audio_library", "")).strip()
    if audio_library and saved_library and saved_library != audio_library:
        raise ValueError(
            "The laptop latency calibration used a different audio backend: "
            f"saved='{saved_library}', selected='{audio_library}'."
        )
    if audio_volume_pct is not None:
        saved_volume = float(calibration.get("audio_volume_pct", -1.0))
        if abs(saved_volume - float(audio_volume_pct)) > 0.5:
            raise ValueError(
                "The laptop latency calibration used a different stream gain: "
                f"saved={saved_volume:g}%, selected={float(audio_volume_pct):g}%."
            )
    result = dict(calibration)
    result["path"] = path
    return result
