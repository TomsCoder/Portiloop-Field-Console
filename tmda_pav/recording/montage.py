# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Protect the physical input mapping of new and interrupted EEG recordings."""

import json
import os
from pathlib import Path
import sqlite3

from tmda_pav.config.montage import HARDWARE_REFERENCE, reference_electrode, validate_channel_map

SNAPSHOT_NAME = "recording_montage.json"


def recording_hardware_reference(directory, metadata=None):
    """Use the run's frozen wiring, not the experimenter's current settings."""
    snapshot = Path(directory) / SNAPSHOT_NAME
    saved = json.loads(snapshot.read_text(encoding="utf-8")) if snapshot.is_file() else {}
    return saved.get("hardware_reference") or (metadata or {}).get("hardware_reference") or HARDWARE_REFERENCE


def _legacy_channel_map(path):
    """Read the original column labels before a recorder can update its database."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        metadata = dict(connection.execute(
            "SELECT key, value_json FROM metadata WHERE key IN "
            "('channel_names', 'channel_labels', 'channel_types', 'hardware_reference')"
        ))
    names = metadata.get("channel_names") or metadata.get("channel_labels")
    mapping = validate_channel_map({
        "channel_names": json.loads(names) if names else None,
        "channel_types": json.loads(metadata.get("channel_types", "null")),
    })
    if metadata.get("hardware_reference"):
        reference = reference_electrode(json.loads(metadata["hardware_reference"]))
        if reference != reference_electrode(HARDWARE_REFERENCE):
            mapping["hardware_reference"] = reference
    return mapping


def check_run_montage(directory, requested):
    """Refuse to append samples with a different, or unknown, original mapping."""
    directory = Path(directory)
    snapshot = directory / SNAPSHOT_NAME
    requested = validate_channel_map(requested)
    saved = []
    try:
        if snapshot.is_file():
            saved.append(validate_channel_map(json.loads(snapshot.read_text(encoding="utf-8"))))
        else:
            saved.extend(_legacy_channel_map(path) for path in directory.glob("*_eeg_live.sqlite3"))
            state_file = directory / "task_state.json"
            if state_file.is_file():
                state = json.loads(state_file.read_text(encoding="utf-8"))
                settings = state.get("settings") if isinstance(state, dict) else None
                old_map = settings.get("montage") if isinstance(settings, dict) else None
                if old_map is not None:
                    saved.append(validate_channel_map(old_map))
            if not saved and any(
                path.name.endswith((".fif", ".fif.gz", "_eeg_raw.npz"))
                for path in directory.rglob("*")
            ):
                raise ValueError("Original montage is missing from an older EEG recording.")
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise ValueError(f"Cannot verify the interrupted recording's montage: {exc} Start a new recording.") from exc
    if any(mapping != requested for mapping in saved):
        raise ValueError("The input mapping differs from the interrupted recording. "
                         "Restore its original electrode order and types, or start a new recording.")


def preserve_run_montage(directory, requested, *, resumed):
    if resumed:
        check_run_montage(directory, requested)
    snapshot = Path(directory) / SNAPSHOT_NAME
    if not snapshot.exists():
        temporary = snapshot.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(validate_channel_map(requested), handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, snapshot)
