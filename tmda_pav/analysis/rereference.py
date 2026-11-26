# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Inspect stored electrode maps and save reversible, auditable EEG rereferences."""

from __future__ import annotations

from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import mne
import numpy as np

from tmda_pav.recording.reference_metadata import (
    electrode_name, embed_reference_audit, reference_from_info, reference_label,
)


def inspect_montage(path):
    info = mne.io.read_info(path, verbose=False)
    reference = reference_from_info(info)
    types = mne.channel_type
    rows = []
    for index, channel in enumerate(info["chs"]):
        position = np.asarray(channel["loc"][:3], dtype=float)
        rows.append({"name": channel["ch_name"], "type": types(info, index),
                     "bad": channel["ch_name"] in info["bads"],
                     "position_m": position.tolist() if np.all(np.isfinite(position)) else None})
    return {**reference, "channels": rows, "sfreq": info["sfreq"],
            "custom_ref_applied": bool(info.get("custom_ref_applied")),
            "path": str(Path(path).resolve())}


def _default_path(path, label):
    path = Path(path)
    stem = re.sub(r"(?:_raw)?\.fif(?:\.gz)?$", "", path.name, flags=re.IGNORECASE)
    token = re.sub(r"[^A-Za-z0-9_-]+", "_", label).strip("_")
    base = path.with_name(f"{stem}_ref-{token}_raw.fif")
    candidate, number = base, 2
    while candidate.exists() or Path(str(candidate) + ".reference.json").exists():
        candidate = base.with_name(base.name.replace("_raw.fif", f"_{number:03d}_raw.fif"))
        number += 1
    return candidate


def _publish_exclusive(staged, destination):
    """Publish without replacement, also on filesystems without hard links."""
    try:
        os.link(staged, destination)
        return
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EXDEV}:
            raise
    created = False
    try:
        with open(destination, "xb") as output:
            created = True
            with open(staged, "rb") as source:
                shutil.copyfileobj(source, output)
            output.flush()
            os.fsync(output.fileno())
    except Exception:
        if created:
            Path(destination).unlink(missing_ok=True)
        raise


def rereference_fif(path, *, reference_channels, source_reference=None,
                    confirm_source_reference=False, output_path=None):
    """Apply the selected EEG mean reference, retaining the original reference.

    A missing *single current reference* can be restored as a zero channel before
    subtraction. Arbitrary missing electrodes cannot be reconstructed. EOG,
    ECG, EMG, misc and stimulus channels and all annotations are left untouched.
    Bad EEG channels are transformed too, but cannot be used as the new reference.
    """
    source = Path(path).resolve()
    raw = mne.io.read_raw_fif(source, preload=True, verbose=False)
    stored = reference_from_info(raw.info)
    current = stored["current_reference"]
    if source_reference:
        asserted = [electrode_name(source_reference)]
        if not confirm_source_reference:
            raise ValueError("Explicitly confirm the physical/current reference before overriding the FIF metadata.")
        if (stored["audit"] or {}).get("history") and asserted != current:
            raise ValueError("This file was already rereferenced. Do not replace its software-reference history with a hardware label; use the original recording to correct wiring metadata.")
        current = asserted
    if current is None:
        raise ValueError("The current reference is unknown. Confirm its electrode explicitly; it cannot be inferred from channel names.")
    if any(projector.get("active") for projector in raw.info["projs"]):
        raise ValueError("Active projection operators are present; use the unprojected recording for rereferencing.")
    if isinstance(reference_channels, str) and reference_channels != "average":
        reference_channels = [reference_channels]
    if reference_channels != "average" and (not reference_channels or len({str(n).casefold() for n in reference_channels}) != len(reference_channels)):
        raise ValueError("Select one or more distinct reference electrodes.")

    restored = []
    if isinstance(current, list) and len(current) == 1:
        lookup = {name.casefold(): name for name in raw.ch_names}
        if current[0].casefold() not in lookup:
            # This is the measured hardware reference, not an unmeasured scalp site.
            mne.add_reference_channels(raw, [current[0]], copy=False)
            restored = list(current)
    lookup = {name.casefold(): name for name in raw.ch_names}
    eeg_names = [name for name, kind in zip(raw.ch_names, raw.get_channel_types()) if kind == "eeg"]
    if not eeg_names:
        raise ValueError("The FIF contains no EEG channels.")
    if reference_channels == "average":
        selected = [name for name in eeg_names if name not in raw.info["bads"]]
        target = "average"
    else:
        selected = []
        for name in reference_channels:
            canonical = lookup.get(str(name).casefold())
            if canonical not in eeg_names or canonical in raw.info["bads"]:
                raise ValueError(f"Reference electrode '{name}' must be a present, non-bad EEG channel.")
            selected.append(canonical)
        target = selected
    if not selected:
        raise ValueError("No usable EEG reference electrodes remain.")
    # Do not leave bad EEG channels in a different voltage coordinate system.
    bads = list(raw.info["bads"])
    raw.info["bads"] = []
    raw.set_eeg_reference(ref_channels=selected, projection=False, verbose=False)
    raw.info["bads"] = bads
    previous = dict(stored["audit"] or {})
    step = {"source_fif": str(source), "stored_reference": stored["current_reference"],
            "confirmed_source_reference": current, "source_reference_overridden": bool(source_reference),
            "target_reference": target, "reference_channels_used": selected,
            "restored_channels": restored, "affected_channel_types": ["eeg"],
            "created_at_utc": datetime.now(timezone.utc).isoformat()}
    audit = {"schema_version": 1,
             "hardware_reference": (current[0] if source_reference and not previous.get("history") else
                                    previous.get("hardware_reference") or stored["hardware_reference"] or ""),
             "current_reference": target,
             "history": [*previous.get("history", []), step]}
    raw.info["description"] = embed_reference_audit(raw.info.get("description"), audit)
    destination = Path(output_path).resolve() if output_path else _default_path(source, reference_label(target))
    sidecar = Path(str(destination) + ".reference.json")
    if destination == source or destination.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite a recording or audit: {destination}")
    if not str(destination).lower().endswith((".fif", ".fif.gz")):
        raise ValueError("The output must be a FIF file.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage the FIF and audit away from the database scan; publish only after both
    # writes succeed. Double precision avoids an extra quantization on conversion.
    with tempfile.TemporaryDirectory(prefix=".rereference-", dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        raw.save(temporary, fmt="double", overwrite=False, split_size="2GB", verbose=False)
        files = list(Path(staging).iterdir())
        if len(files) != 1:
            raise ValueError("This output requires split FIF files; select a shorter source recording first.")
        staged_audit = Path(staging) / "audit.json"
        with staged_audit.open("w", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        # Hard-link publication is exclusive: simultaneous jobs cannot clobber
        # the same destination. Both staged files are on the same filesystem.
        _publish_exclusive(temporary, destination)
        try:
            _publish_exclusive(staged_audit, sidecar)
        except Exception:
            destination.unlink()
            raise
    return {"fif_path": str(destination), "sidecar_path": str(sidecar), "audit": audit}
