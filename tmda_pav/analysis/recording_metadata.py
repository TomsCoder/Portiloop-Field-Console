# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Recording identity and provenance shared by offline EEG analyses."""

from __future__ import annotations

import os
import re

import numpy as np

from tmda_pav.recording.audio_latency_metadata import inspect_fif_audio_latency


def parse_recording_metadata(fif_path: str, database_dir: str, *, inspect_latency: bool = True) -> dict:
    """Read current or legacy recording-folder identity and the FIF timing audit."""
    parts = os.path.relpath(fif_path, database_dir).split(os.sep)
    if len(parts) >= 5:
        environment, subject, session, run_dir = parts[:4]
    elif len(parts) >= 4 and parts[2].lower().startswith("run_"):
        environment = "legacy"
        subject, session, run_dir = parts[:3]
    else:
        environment = "legacy"
        subject = parts[0] if parts else "unknown"
        session = parts[1] if len(parts) > 1 else ""
        run_dir = ""
    run_number = np.nan
    task_name = ""
    suffix = ""
    run_date = ""
    if run_dir.lower().startswith("run_"):
        try:
            run_number = int(run_dir.split("_", 1)[1])
        except ValueError:
            pass
    else:
        current = re.fullmatch(
            r"(?P<prefix>.+)_(?P<iteration>\d+)_(?P<date>\d{4}-\d{2}-\d{2})",
            run_dir,
        )
        if current:
            run_number = int(current.group("iteration"))
            run_date = current.group("date")
            prefix = current.group("prefix")
            for known_task in (
                "restingstate", "passivemmn", "activemmn", "audiolatency",
                "multifeaturemmn", "ffr", "cmsit", "pvt", "oscillations", "questionnaire",
            ):
                if prefix == known_task or prefix.startswith(f"{known_task}_"):
                    task_name = known_task
                    suffix = prefix[len(known_task):].lstrip("_")
                    break

    latency = inspect_fif_audio_latency(fif_path) if inspect_latency else {
        "status_label": "Not applicable (behavior)", "correction_ms": None,
        "laptop_id": "", "application_stage": "",
    }
    reference = {"reference": "Not inspected", "hardware_reference": "", "reference_source": ""}
    if inspect_latency:
        reference = latency.get("eeg_reference") or {**reference, "reference": "Unreadable"}
    return {
        "environment": environment,
        "subject": subject,
        "session": session,
        "run_dir": run_dir,
        "run_number": run_number,
        "task_name": task_name,
        "suffix": suffix,
        "run_date": run_date,
        "label": os.path.splitext(os.path.basename(fif_path))[0].replace("_raw", ""),
        "audio_event_timing_status": latency["status_label"],
        "audio_latency_correction_ms": (
            latency["correction_ms"] if latency["correction_ms"] is not None else np.nan
        ),
        "audio_latency_laptop_id": latency["laptop_id"],
        "audio_latency_application_stage": latency["application_stage"],
        "reference": reference["reference"],
        "hardware_reference": reference["hardware_reference"],
        "reference_source": reference["reference_source"],
    }
