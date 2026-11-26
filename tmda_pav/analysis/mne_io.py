# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shared MNE loading helpers for recorded FatigueMMN data."""

from __future__ import annotations

import glob
import os

import mne
import numpy as np


def timestamp_derived_sfreq(fif_path: str) -> float | None:
    """Calculate the real sample rate from preserved LSL timestamps, when available."""
    directory = os.path.dirname(fif_path)
    filename = os.path.basename(fif_path)
    matching_name = (
        f"{filename[:-8]}_eeg_raw.npz"
        if filename.endswith("_raw.fif")
        else f"{os.path.splitext(filename)[0]}_eeg_raw.npz"
    )
    candidates = [
        os.path.join(directory, matching_name),
        os.path.join(directory, "oddball_eeg_raw.npz"),
    ]
    available = [path for path in candidates if os.path.isfile(path)]
    if not available:
        backups = sorted(glob.glob(os.path.join(directory, "*_eeg_raw.npz")))
        if len(backups) == 1:
            available = backups
    if not available:
        return None
    try:
        with np.load(available[0]) as backup:
            timestamps = np.asarray(backup["timestamps"], dtype=float)
    except (OSError, KeyError, ValueError):
        return None
    if len(timestamps) < 2:
        return None
    span = float(timestamps[-1] - timestamps[0])
    return float((len(timestamps) - 1) / span) if span > 0 else None


def correct_legacy_timebase(raw: mne.io.BaseRaw, fif_path: str) -> mne.io.BaseRaw:
    """Rebuild a legacy FIF in memory when LSL advertised the wrong rate."""
    effective_sfreq = timestamp_derived_sfreq(fif_path)
    declared_sfreq = float(raw.info["sfreq"])
    if (
        effective_sfreq is None
        or effective_sfreq <= 0
        or abs(effective_sfreq - declared_sfreq) / declared_sfreq <= 0.005
    ):
        return raw
    time_scale = declared_sfreq / effective_sfreq
    annotations = raw.annotations.copy()
    corrected_info = mne.create_info(
        ch_names=raw.ch_names,
        sfreq=effective_sfreq,
        ch_types=raw.get_channel_types(),
    )
    corrected_info["bads"] = list(raw.info["bads"])
    corrected_info["description"] = raw.info.get("description")
    corrected = mne.io.RawArray(raw.get_data(), corrected_info, verbose=False)
    corrected.set_annotations(mne.Annotations(
        onset=np.asarray(annotations.onset) * time_scale,
        duration=np.asarray(annotations.duration) * time_scale,
        description=annotations.description,
    ))
    print(
        f"[TIMING CORRECTION] FIF declares {declared_sfreq:.3f} Hz, but raw LSL "
        f"timestamps show {effective_sfreq:.3f} Hz. Reconstructed the analysis "
        "time axis in memory; the source FIF was not modified."
    )
    return corrected


def find_events_from_raw(
    raw: mne.io.BaseRaw,
    event_id: dict[str, int],
) -> tuple[np.ndarray, str]:
    """Read known annotations first, falling back to the recording's STI channel."""
    annotation_labels = {str(description) for description in raw.annotations.description}
    if annotation_labels & set(event_id):
        events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose=False)
        return events, "annotations"
    stim_channels = [channel for channel in raw.ch_names if "STI" in channel.upper()]
    if stim_channels:
        events = mne.find_events(
            raw,
            stim_channel=stim_channels[0],
            verbose=False,
            min_duration=1.0 / raw.info["sfreq"],
            shortest_event=1,
        )
    else:
        events = np.empty((0, 3), dtype=int)
    return events, "STI channel"
