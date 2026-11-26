# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Apply an auditable audio-latency change to an existing MNE FIF file."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os

import mne
import numpy as np

from tmda_pav.recording.audio_latency_metadata import (
    build_audio_latency_audit,
    embed_audio_latency_audit,
    extract_audio_latency_audit,
)


DEFAULT_MMN_AUDIO_LABELS = (
    "STANDARD",
    "STANDARD_PRE",
    "HABITUATION_STANDARD",
    "DEV5",
    "DEV10",
    "DEV15",
)


def _default_output_path(fif_path: str, correction_ms: float) -> str:
    token = f"{float(correction_ms):.3f}".replace("-", "minus").replace(".", "p")
    if fif_path.endswith("_raw.fif"):
        return f"{fif_path[:-8]}_latency_{token}ms_raw.fif"
    root, extension = os.path.splitext(fif_path)
    return f"{root}_latency_{token}ms{extension}"


def apply_audio_latency_to_fif(
    fif_path: str,
    *,
    target_correction_ms: float,
    calibration: dict,
    auditory_labels: list[str] | tuple[str, ...] = DEFAULT_MMN_AUDIO_LABELS,
    output_path: str | None = None,
    assume_uncorrected: bool = False,
) -> dict:
    """Write a corrected FIF copy and return its audit summary.

    The correction delta is applied to matching annotations and corresponding
    non-zero samples in stimulus channels. Files without an existing audit are
    refused unless the caller explicitly confirms they are uncorrected.
    """
    fif_path = os.path.abspath(os.path.expanduser(fif_path))
    raw = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)
    previous_audit = extract_audio_latency_audit(raw.info.get("description"))
    if previous_audit is None:
        if not assume_uncorrected:
            raise ValueError(
                "The FIF has no audio-latency audit record. Use assume_uncorrected=True "
                "only after confirming that its auditory events received no correction."
            )
        previous_ms = 0.0
    else:
        previous_ms = float(previous_audit["correction_ms"])
    target_ms = float(target_correction_ms)
    delta_sec = (target_ms - previous_ms) / 1000.0
    labels = {str(label).strip().upper() for label in auditory_labels if str(label).strip()}
    # NumPy StringDType cannot be cast directly to an unsized Unicode dtype.
    descriptions = np.asarray(
        [str(value) for value in raw.annotations.description], dtype=str
    )
    matching = np.asarray([value.upper() in labels for value in descriptions], dtype=bool)
    if not np.any(matching):
        available = ", ".join(sorted(set(descriptions))) or "none"
        raise ValueError(
            "No requested auditory annotations were found. Available annotations: "
            + available
        )

    old_onsets = np.asarray(raw.annotations.onset, dtype=float)
    new_onsets = old_onsets.copy()
    new_onsets[matching] += delta_sec
    if np.any(new_onsets[matching] < 0.0) or np.any(new_onsets[matching] > raw.times[-1]):
        raise ValueError("The requested correction would move an auditory event outside the FIF.")

    stim_indices = mne.pick_types(raw.info, stim=True, exclude=[])
    moved_stim_samples = 0
    for stim_index in stim_indices:
        stim_data = raw._data[stim_index]
        moves = {}
        for old_onset, new_onset in zip(old_onsets[matching], new_onsets[matching]):
            old_index = int(raw.time_as_index(old_onset, use_rounding=True)[0])
            new_index = int(raw.time_as_index(new_onset, use_rounding=True)[0])
            if old_index == new_index or old_index in moves:
                continue
            value = float(stim_data[old_index])
            if value:
                moves[old_index] = (new_index, value)
        for old_index, (new_index, value) in moves.items():
            stim_data[old_index] = 0.0
            stim_data[new_index] += value
            moved_stim_samples += 1

    raw.set_annotations(
        mne.Annotations(
            onset=new_onsets,
            duration=np.asarray(raw.annotations.duration, dtype=float),
            description=descriptions,
            orig_time=raw.annotations.orig_time,
        )
    )
    audit = build_audio_latency_audit(
        target_ms,
        laptop_id=str(calibration.get("laptop_id", "")),
        calibration=calibration,
        application_stage="post_hoc",
    )
    audit.update({
        "previous_correction_ms": previous_ms,
        "correction_delta_ms": target_ms - previous_ms,
        "source_fif": fif_path,
        "corrected_annotation_labels": sorted(set(descriptions[matching])),
        "corrected_annotation_count": int(np.sum(matching)),
        "moved_stim_samples": moved_stim_samples,
        "corrected_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    raw.info["description"] = embed_audio_latency_audit(
        raw.info.get("description"),
        audit,
    )
    output_path = os.path.abspath(
        os.path.expanduser(output_path or _default_output_path(fif_path, target_ms))
    )
    if os.path.exists(output_path):
        raise FileExistsError(f"Refusing to replace existing corrected file: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    raw.save(output_path, overwrite=False)
    sidecar_path = f"{output_path}.audio_latency.json"
    with open(sidecar_path, "x", encoding="utf-8") as sidecar_file:
        json.dump(audit, sidecar_file, indent=2)
    return {
        "fif_path": output_path,
        "sidecar_path": sidecar_path,
        "audit": audit,
    }
