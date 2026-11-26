# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Task-aware Data discovery and identity rows shared by all analysis selectors.

File rules belong here, not in individual windows. Discovery does not preload
EEG data; header audits are optional so unattended batch discovery stays cheap.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import fnmatch
import math
import os
import re

from .mmn_trials import read_json
from .recording_metadata import parse_recording_metadata


@dataclass(frozen=True)
class RecordingSource:
    title: str
    patterns: tuple[str, ...]
    tasks: tuple[str, ...] = ()
    kind: str = "EEG"
    companions: tuple[str, ...] = ()
    active_only: bool = False


MMN_EEG = RecordingSource("MMN recordings", ("*_raw.fif", "*_raw.fif.gz"), ("MMN",))
REST_EEG = RecordingSource("Resting-state recordings", ("*_raw.fif", "*_raw.fif.gz"), ("Rest",))
MMN_BEHAVIOR = RecordingSource("Active MMN behavior", ("oddball_behavior.csv", "multifeature_behavior.csv"), ("MMN",), "Behavior", active_only=True)
SOURCES = {
    "mmn": MMN_EEG, "rest": REST_EEG,
    "mmn_standard_erp": MMN_EEG,
    "mmn_behavior": MMN_BEHAVIOR,
    "apply_audio_latency": RecordingSource("EEG audio-latency correction", ("*.fif", "*.fif.gz")),
    "eeg_montage": RecordingSource("EEG montage and reference", ("*.fif", "*.fif.gz")),
}
EXCLUDED_DIRECTORIES = {"_derivatives", "derivatives", "checkpoints", "output", "shared", "_laptops", "_calibration_runs", "__pycache__"}
COLUMNS = ("environment", "subject", "session", "suffix", "run", "task", "mode", "kind", "date", "recording", "status", "event_timing", "delay", "laptop", "reference")
TASK_ALIASES = {
    "questionnaire": ("Questionnaire", ""),
    "oddball_active": ("MMN", "Active"), "activemmn": ("MMN", "Active"),
    "active": ("MMN", "Active"), "oddball_passive": ("MMN", "Passive"),
    "passivemmn": ("MMN", "Passive"), "passive": ("MMN", "Passive"),
    "multifeature_mmn": ("MMN", ""), "multifeaturemmn": ("MMN", ""),
    "resting_state": ("Rest", "Eyes closed"), "restingstate": ("Rest", "Eyes closed"),
    "rest": ("Rest", "Eyes closed"), "pvt": ("PVT", ""), "cmsit": ("cMSIT", ""),
    "ffr": ("FFR", ""), "oscillations": ("Oscillations", ""),
    "audio_latency": ("Calibration", ""), "audiolatency": ("Calibration", ""),
}


def source_for(analysis_key: str) -> RecordingSource:
    try:
        return SOURCES[analysis_key]
    except KeyError as exc:
        raise ValueError(f"No recording source registered for analysis: {analysis_key}") from exc


def natural_text_key(value):
    return tuple((1, int(token)) if token.isdigit() else (0, token.casefold())
                 for token in re.split(r"(\d+)", str(value or "")))


def _run_directory(path, database_dir):
    relative = os.path.relpath(path, database_dir).split(os.sep)
    if len(relative) >= 5 and ".." not in relative:
        return os.path.join(database_dir, *relative[:4])
    return os.path.dirname(path)


def _context(directory):
    state = read_json(os.path.join(directory, "task_state.json"))
    parameters = read_json(os.path.join(directory, "task_parameters.json"))
    if not parameters:
        settings = state.get("settings", {})
        parameters = settings.get("task_parameters") or settings.get("protocol") or {}
    return state, parameters


def _behavior_preview(path):
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            seen = False
            for index, row in enumerate(reader):
                seen = True
                mode = str(row.get("task_mode", "")).strip().lower()
                if mode in {"active", "passive"}:
                    return mode.title(), ""
                if "passive" in str(row.get("outcome", "")).lower():
                    return "Passive", ""
                if index >= 31:
                    break
            return "", "" if seen else "Empty behavior file"
    except (OSError, UnicodeError, csv.Error) as exc:
        return "", f"Behavior preview unavailable: {exc}"


def classify_recording(path, database_dir, *, context=None):
    """Classify modern task folders and older mixed MMN/rest run folders."""
    directory = _run_directory(path, database_dir)
    state, parameters = context if context is not None else _context(directory)
    basename = os.path.basename(path).lower()
    folder = os.path.basename(directory).lower()
    if re.search(r"(?:^|_)rest(?:_pre|_post|_raw|ingstate)", basename):
        return "Rest", "Eyes closed"
    for prefix, result in sorted(TASK_ALIASES.items(), key=lambda item: -len(item[0])):
        if folder == prefix or folder.startswith(prefix + "_"):
            task, mode = result
            if task == "MMN":
                protocol = parameters.get("parameters", {}).get("mmn", parameters)
                mode = mode or str(protocol.get("task_mode", "")).title()
            elif task == "Questionnaire":
                mode = str(parameters.get("name", ""))
            return task, mode
    task_key = str(state.get("task_key") or parameters.get("task_key") or "")
    if task_key in TASK_ALIASES:
        return TASK_ALIASES[task_key]
    if "deviants" in parameters:
        return "MMN", str(parameters.get("task_mode", "")).title()
    if basename in {"oddball_behavior.csv", "multifeature_behavior.csv"}:
        return "MMN", ""
    for task, name in (("pvt", "PVT"), ("cmsit", "cMSIT"), ("ffr", "FFR"), ("oscillations", "Oscillations")):
        if task in basename or os.path.isfile(os.path.join(directory, task + "_behavior.csv")):
            return name, ""
    if os.path.isfile(os.path.join(directory, "oddball_behavior.csv")) or os.path.isfile(os.path.join(directory, "multifeature_behavior.csv")):
        return "MMN", ""
    if task_key:
        return task_key, ""  # An unknown future task must not be assumed to be MMN.
    if re.fullmatch(r"run_\d+", folder) or directory == os.path.abspath(database_dir):
        return "MMN", "Legacy"
    return "Unknown", ""


def is_rest_recording(path, database_dir):
    return classify_recording(os.path.abspath(path), os.path.abspath(database_dir))[0] == "Rest"


def discover_recordings(analysis_key, database_dir, *, search_dir=None, inspect_latency=True,
                        cancelled=None, on_batch=None):
    """Return identity rows, including disabled rows for missing companion files.

    ``search_dir`` changes the search scope, never the root used to parse IDs.
    Callbacks let the UI populate in batches from a worker thread.
    """
    source = source_for(analysis_key)
    database_dir = os.path.abspath(os.path.expanduser(database_dir))
    search_dir = os.path.abspath(os.path.expanduser(search_dir or database_dir))
    records, pending, contexts = [], [], {}
    for directory, subdirs, filenames in os.walk(search_dir, followlinks=False):
        if cancelled is not None and cancelled.is_set():
            break
        subdirs[:] = sorted(name for name in subdirs if not name.startswith(".") and name.lower() not in EXCLUDED_DIRECTORIES)
        for filename in sorted(filenames):
            if cancelled is not None and cancelled.is_set():
                break
            lower = filename.lower()
            if "bstfix" in lower or not any(fnmatch.fnmatchcase(lower, pattern) for pattern in source.patterns):
                continue
            split = re.search(r"(?:_raw-(\d+)|_split-(\d+)_raw)\.fif(?:\.gz)?$", lower)
            if split and int(next(value for value in split.groups() if value is not None)) > (0 if split.group(1) else 1):
                continue
            path = os.path.abspath(os.path.join(directory, filename))
            run_directory = _run_directory(path, database_dir)
            if run_directory not in contexts:
                contexts[run_directory] = _context(run_directory)
            context = contexts[run_directory]
            task, mode = classify_recording(path, database_dir, context=context)
            if source.tasks and task not in source.tasks:
                continue
            issue = ""
            if source.kind == "Behavior":
                preview_mode, issue = _behavior_preview(path)
                mode = preview_mode or mode
            if source.active_only and mode == "Passive":
                continue
            missing = [name for name in source.companions if not os.path.isfile(os.path.join(directory, name))]
            if missing:
                issue = "Missing " + ", ".join(missing)
            metadata = parse_recording_metadata(path, database_dir,
                                                inspect_latency=inspect_latency and source.kind == "EEG")
            delay = metadata["audio_latency_correction_ms"]
            known_delay = isinstance(delay, (int, float)) and math.isfinite(delay)
            status = str(context[0].get("status", "Unknown")).replace("_", " ").title()
            iteration = metadata.get("run_number", float("nan"))
            run_label = f"{int(iteration):03d}" if math.isfinite(iteration) else metadata["run_dir"] or os.path.basename(run_directory)
            row = {"path": path, **metadata, "run": run_label,
                   "reference": metadata["reference"] if source.kind == "EEG" else "Not applicable",
                   "task": task, "mode": mode, "kind": source.kind,
                   "date": metadata["run_date"], "status": issue or status,
                   "event_timing": (metadata["audio_event_timing_status"] if inspect_latency else "Not inspected") if source.kind == "EEG" else "Not applicable (behavior)",
                   "delay": f"{delay:.3f} ms" if known_delay else "-", "delay_ms": float(delay) if known_delay else None,
                   "laptop": metadata["audio_latency_laptop_id"] or "-", "recording": filename,
                   "eligible": not issue, "issue": issue}
            records.append(row)
            pending.append(row)
            if on_batch is not None and len(pending) >= 32:
                on_batch(pending)
                pending = []
    if pending and on_batch is not None:
        on_batch(pending)
    return records


def discover_paths(analysis_key, database_dir, *, search_dir=None):
    return [row["path"] for row in discover_recordings(analysis_key, database_dir,
            search_dir=search_dir, inspect_latency=False) if row["eligible"]]


def filter_sort_analysis_rows(rows, *, query="", mode="All", event_timing="All",
                              sort_column="environment", reverse=False, filters=None):
    """Headless equivalent of table filtering, retained for existing callers."""
    if sort_column not in COLUMNS:
        raise ValueError(f"Unknown analysis selector column: {sort_column}")
    criteria = {**(filters or {}), "mode": mode, "event_timing": event_timing}
    tokens = str(query).casefold().split()
    filtered = [row for row in rows
                if all(value in ("", "All", None) or str(row.get(key, "")) == value for key, value in criteria.items())
                and all(token in " ".join(str(value) for value in row.values()).casefold() for token in tokens)]
    if sort_column == "delay":
        known = [row for row in filtered if row.get("delay_ms") is not None]
        return sorted(known, key=lambda row: row["delay_ms"], reverse=reverse) + [row for row in filtered if row.get("delay_ms") is None]
    return sorted(filtered, key=lambda row: natural_text_key(row.get(sort_column, "")), reverse=reverse)
