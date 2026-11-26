# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Machine-readable audit metadata for auditory event-time corrections."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import re


AUDIT_PREFIX = "TMDA_PAV_AUDIO_LATENCY_JSON:"
AUDIT_SCHEMA_VERSION = 1
_LEGACY_CORRECTION_RE = re.compile(
    r"audio latency correction:\s*([-+]?\d+(?:\.\d+)?)\s*ms",
    flags=re.IGNORECASE,
)


def build_audio_latency_audit(
    correction_ms: float,
    *,
    laptop_id: str = "",
    calibration: dict | None = None,
    application_stage: str = "recording",
) -> dict:
    """Describe which correction was already added to auditory event times."""
    correction_ms = float(correction_ms)
    if not math.isfinite(correction_ms):
        raise ValueError("Audio-latency correction must be a finite number.")
    calibration = dict(calibration or {})
    calibration_path = str(calibration.get("path", "") or "")
    applied = bool(calibration) and correction_ms != 0.0
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "correction_ms": correction_ms,
        "event_timestamps_corrected": applied,
        "application_stage": str(application_stage),
        "status": "applied" if applied else "not_applied_no_usable_calibration",
        "laptop_id": str(laptop_id),
        "calibration_file": calibration_path,
        "calibration_file_name": os.path.basename(calibration_path),
        "calibration_created_at_utc": calibration.get("created_at_utc"),
        "calibration_source_run_directory": calibration.get("source_run_directory"),
        "successful_trials": calibration.get("successful_trials"),
        "delay_range_ms": calibration.get("range_ms"),
        "audio_device": calibration.get("audio_device"),
        "audio_library": calibration.get("audio_library"),
        "audio_volume_pct": calibration.get("audio_volume_pct"),
        "audit_written_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def audit_from_task_metadata(metadata: dict | None) -> dict | None:
    """Build an audit record from recorder metadata used by modular tasks."""
    metadata = dict(metadata or {})
    existing = metadata.get("audio_latency_audit")
    if isinstance(existing, dict):
        return dict(existing)
    if "audio_latency_correction_ms" in metadata:
        correction_ms = float(metadata["audio_latency_correction_ms"])
    elif "audio_latency_sec" in metadata:
        correction_ms = float(metadata["audio_latency_sec"]) * 1000.0
    else:
        return None
    calibration = metadata.get("audio_latency_calibration")
    if not isinstance(calibration, dict):
        calibration = None
    return build_audio_latency_audit(
        correction_ms,
        laptop_id=str(metadata.get("laptop_id", "")),
        calibration=calibration,
    )


def embed_audio_latency_audit(description: str | None, audit: dict) -> str:
    """Replace the audit line in a FIF description with a compact JSON record."""
    lines = [
        line
        for line in str(description or "").splitlines()
        if not line.startswith(AUDIT_PREFIX)
    ]
    lines.append(
        AUDIT_PREFIX
        + json.dumps(dict(audit), sort_keys=True, separators=(",", ":"))
    )
    return "\n".join(line for line in lines if line)


def extract_audio_latency_audit(description: str | None) -> dict | None:
    """Read current audit JSON, falling back to the older human-readable value."""
    text = str(description or "")
    for line in text.splitlines():
        if line.startswith(AUDIT_PREFIX):
            try:
                value = json.loads(line[len(AUDIT_PREFIX):])
            except json.JSONDecodeError:
                return None
            return value if isinstance(value, dict) else None
    legacy = _LEGACY_CORRECTION_RE.search(text)
    if legacy:
        return {
            "schema_version": 0,
            "correction_ms": float(legacy.group(1)),
            "event_timestamps_corrected": float(legacy.group(1)) != 0.0,
            "application_stage": "recording",
            "status": "legacy_description",
        }
    return None


def summarize_audio_latency_audit(audit: dict | None) -> dict:
    """Return display-safe event-correction status from a FIF audit record."""
    if audit is None:
        return {
            "status": "unknown",
            "status_label": "Unknown (no audit)",
            "correction_ms": None,
            "correction_label": "-",
            "laptop_id": "",
            "application_stage": "",
        }

    try:
        correction_ms = float(audit.get("correction_ms", 0.0))
    except (TypeError, ValueError):
        correction_ms = None
    corrected = bool(audit.get("event_timestamps_corrected"))
    stage = str(audit.get("application_stage", "") or "")
    if corrected:
        stage_label = "post hoc" if stage == "post_hoc" else "recording"
        status = "corrected"
        status_label = f"Corrected ({stage_label})"
    else:
        status = "not_corrected"
        status_label = "Not corrected"
    return {
        "status": status,
        "status_label": status_label,
        "correction_ms": correction_ms,
        "correction_label": (
            f"{correction_ms:.3f} ms" if correction_ms is not None else "Invalid value"
        ),
        "laptop_id": str(audit.get("laptop_id", "") or ""),
        "application_stage": stage,
    }


def inspect_fif_audio_latency(fif_path: str) -> dict:
    """Read only a FIF header and summarize its auditory event correction."""
    try:
        import mne

        info = mne.io.read_info(fif_path, verbose=False)
    except Exception as exc:
        return {
            "status": "unreadable",
            "status_label": "Unreadable",
            "correction_ms": None,
            "correction_label": "-",
            "laptop_id": "",
            "application_stage": "",
            "error": str(exc),
        }
    summary = summarize_audio_latency_audit(
        extract_audio_latency_audit(info.get("description"))
    )
    summary["error"] = ""
    from tmda_pav.recording.reference_metadata import reference_from_info
    summary["eeg_reference"] = reference_from_info(info)
    return summary
