# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shared session paths and durable tabular output for standalone tasks."""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import platform
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

from tmda_pav.config.database import requested_database_dir, session_directory
from tmda_pav.config.montage import load_recording_montage
from tmda_pav.recording.montage import preserve_run_montage
from tmda_pav.experiment.progress import (
    TERMINAL_STATUSES,
    initialize_task_state,
    load_task_state,
    task_state_path,
    update_task_progress,
)
from tmda_pav.experiment.session import clean_identifier


@dataclass(frozen=True)
class TaskSession:
    database_dir: str
    environment_id: str
    subject_id: str
    session_id: str
    session_dir: str
    output_dir: str
    run_number: int
    run_name: str
    suffix: str
    run_date: str
    montage: dict
    laptop_id: str
    resumed: bool
    state_path: str


def add_common_task_arguments(
    parser: argparse.ArgumentParser,
    *,
    script_dir: str,
) -> None:
    """Add the database and identity options supplied by the experiment console."""
    parser.add_argument(
        "--database-dir",
        default=requested_database_dir(script_dir=script_dir),
    )
    parser.add_argument("--environment-id", default="")
    parser.add_argument("--subject-id", default="")
    parser.add_argument("--session-id", default="")
    parser.add_argument(
        "--suffix",
        default="",
        help="Optional label added to task output names, for example 'post'.",
    )
    parser.add_argument(
        "--laptop-id",
        default=platform.node() or "Computer",
        help="Computer identifier selected by the experiment console.",
    )
    parser.add_argument(
        "--microphone",
        default="",
        help="Microphone used for synchronized environment-sound recording.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume the newest unfinished run for this task and identity.",
    )


TASK_FOLDER_NAMES = {
    "sl_calibration": "slcalibration",
    "resting_state": "restingstate",
    "oddball_active": "activemmn",
    "oddball_passive": "passivemmn",
    "audio_latency": "audiolatency",
}


def clean_optional_suffix(value: str) -> str:
    """Validate an optional filename suffix while allowing an empty selection."""
    value = str(value or "").strip()
    return clean_identifier(value) if value else ""


def task_folder_base(task_key: str) -> str:
    """Return the stable, human-readable folder token for a task."""
    return TASK_FOLDER_NAMES.get(task_key, clean_identifier(task_key).replace("_", ""))


def build_task_run_name(
    task_key: str,
    *,
    suffix: str = "",
    iteration: int,
    run_date: str | None = None,
) -> str:
    """Build ``task[_suffix]_NNN_YYYY-MM-DD`` for every recorded task."""
    if int(iteration) < 1:
        raise ValueError("Task iteration must be at least 1.")
    suffix = clean_optional_suffix(suffix)
    base = task_folder_base(task_key)
    prefix = f"{base}_{suffix}" if suffix else base
    date_token = run_date or datetime.now().date().isoformat()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_token):
        raise ValueError(f"Invalid task date: {date_token}")
    return f"{prefix}_{int(iteration):03d}_{date_token}"


def task_run_iteration(path: str, *, task_key: str, suffix: str = "") -> int:
    """Read the iteration from a current or legacy task folder name."""
    suffix = clean_optional_suffix(suffix)
    prefix = task_folder_base(task_key)
    if suffix:
        prefix = f"{prefix}_{suffix}"
    name = os.path.basename(os.path.normpath(path))
    match = re.fullmatch(
        rf"{re.escape(prefix)}_(\d+)_\d{{4}}-\d{{2}}-\d{{2}}",
        name,
    )
    if match:
        return int(match.group(1))
    legacy_pattern = rf"{re.escape(task_key)}_run_(\d+)"
    if task_key in {"resting_state", "oddball_active", "oddball_passive"}:
        legacy_pattern = r"run_(\d+)"
    legacy = re.fullmatch(legacy_pattern, name) if not suffix else None
    if legacy:
        return int(legacy.group(1))
    raise ValueError(f"Cannot read task iteration from '{path}'.")


def next_task_iteration(parent_dir: str, *, task_key: str, suffix: str = "") -> int:
    """Return the next unused iteration for one task/suffix combination."""
    suffix = clean_optional_suffix(suffix)
    iterations = []
    try:
        entries = os.listdir(parent_dir)
    except FileNotFoundError:
        return 1
    for name in entries:
        path = os.path.join(parent_dir, name)
        if not os.path.isdir(path):
            continue
        try:
            iterations.append(task_run_iteration(path, task_key=task_key, suffix=suffix))
        except ValueError:
            continue
    return max(iterations, default=0) + 1


def matches_task_run_directory(path, *, task_key, suffix="", legacy_patterns=()):
    """Use the same folder identity for resuming and detecting completion."""
    suffix = clean_optional_suffix(suffix)
    name = os.path.basename(os.path.normpath(path))
    if re.search(r"_\d+_\d{4}-\d{2}-\d{2}$", name):
        try:
            task_run_iteration(path, task_key=task_key, suffix=suffix)
            return True
        except ValueError:
            return False
    return not suffix and any(fnmatch.fnmatch(name, pattern) for pattern in legacy_patterns)


def find_resumable_task_run(
    parent_dir: str,
    *,
    task_key: str,
    suffix: str = "",
    legacy_patterns: tuple[str, ...] = (),
    resume_filter: Callable[[str], bool] | None = None,
) -> str | None:
    """Find an unfinished run with the same suffix, including legacy unsuffixed runs."""
    candidates = []
    try:
        names = os.listdir(parent_dir)
    except FileNotFoundError:
        return None
    for name in names:
        output_dir = os.path.join(parent_dir, name)
        if not os.path.isdir(output_dir):
            continue
        if not matches_task_run_directory(output_dir, task_key=task_key, suffix=suffix, legacy_patterns=legacy_patterns):
            continue
        state = load_task_state(output_dir)
        if not state or state.get("task_key") != task_key:
            continue
        if state.get("status") in TERMINAL_STATUSES:
            continue
        if resume_filter is not None and not resume_filter(output_dir):
            continue
        candidates.append((os.path.getmtime(task_state_path(output_dir)), output_dir))
    return max(candidates, default=(None, None))[1]


def prepare_task_session(
    args,
    *,
    task_key: str,
    prompt_for_ids: Callable[[dict[str, str]], dict[str, str] | None],
    resume_filter: Callable[[str], bool] | None = None,
) -> TaskSession:
    """Validate task IDs and reserve a task-specific run directory."""
    identity = {
        "Environment ID": str(args.environment_id or ""),
        "Subject ID": str(args.subject_id or ""),
        "Session ID": str(args.session_id or ""),
    }
    if not all(identity.values()):
        entered = prompt_for_ids(identity)
        if entered is None:
            raise SystemExit("Session cancelled.")
        identity = entered

    database_dir = os.path.abspath(os.path.expanduser(str(args.database_dir)))
    environment_id = clean_identifier(identity["Environment ID"])
    subject_id = clean_identifier(identity["Subject ID"])
    session_id = clean_identifier(identity["Session ID"])
    laptop_id = clean_identifier(str(args.laptop_id or platform.node() or "Computer"))
    suffix = clean_optional_suffix(getattr(args, "suffix", ""))
    session_dir = session_directory(
        database_dir,
        environment_id,
        subject_id,
        session_id,
    )
    os.makedirs(session_dir, exist_ok=True)
    montage = load_recording_montage(session_dir)
    output_dir = None
    resumed = False
    if bool(getattr(args, "resume", True)):
        output_dir = find_resumable_task_run(
            session_dir,
            task_key=task_key,
            suffix=suffix,
            legacy_patterns=(f"{task_key}_run_*",),
            resume_filter=resume_filter,
        )
        resumed = output_dir is not None

    if output_dir is None:
        run_number = next_task_iteration(
            session_dir,
            task_key=task_key,
            suffix=suffix,
        )
        while True:
            run_name = build_task_run_name(
                task_key,
                suffix=suffix,
                iteration=run_number,
            )
            output_dir = os.path.join(session_dir, run_name)
            try:
                os.makedirs(output_dir)
                break
            except FileExistsError:
                run_number += 1
    else:
        run_number = task_run_iteration(
            output_dir,
            task_key=task_key,
            suffix=suffix,
        )
        run_name = os.path.basename(output_dir)

    preserve_run_montage(output_dir, montage, resumed=resumed)
    initialize_task_state(output_dir, task_key=task_key)
    update_task_progress(
        output_dir,
        extra={
            "suffix": suffix,
            "run_name": run_name,
            "run_number": run_number,
        },
    )
    run_date_match = re.search(r"(\d{4}-\d{2}-\d{2})$", run_name)
    from tmda_pav.experiment.parameters import preserve_task_parameters
    protocol = getattr(args, "task_protocol", None)
    args.task_protocol = preserve_task_parameters(output_dir, task_key, protocol, resumed=resumed)
    return TaskSession(
        database_dir=database_dir,
        environment_id=environment_id,
        subject_id=subject_id,
        session_id=session_id,
        session_dir=session_dir,
        output_dir=output_dir,
        run_number=run_number,
        run_name=run_name,
        suffix=suffix,
        run_date=run_date_match.group(1) if run_date_match else "",
        montage=montage,
        laptop_id=laptop_id,
        resumed=resumed,
        state_path=task_state_path(output_dir),
    )


def atomic_write_csv(path: str, rows: Iterable[dict], fieldnames: list[str]) -> None:
    """Replace a CSV atomically so completed trials survive an interrupted task."""
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        output_file.flush()
        os.fsync(output_file.fileno())
    os.replace(temporary_path, path)


def atomic_write_json(path: str, payload: dict) -> None:
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.flush()
        os.fsync(output_file.fileno())
    os.replace(temporary_path, path)


def read_csv_rows(path: str) -> list[dict]:
    """Load a durable behavior table when continuing an interrupted run."""
    try:
        with open(path, newline="", encoding="utf-8") as input_file:
            return list(csv.DictReader(input_file))
    except FileNotFoundError:
        return []


def save_block_checkpoint(
    session: TaskSession,
    recorder,
    *,
    task_key: str,
    block_index: int,
    completed_units: int,
    stem: str,
    event_codes: dict[str, int],
    description: str,
) -> dict:
    """Export a cumulative immutable EEG checkpoint, then advance task state."""
    from tmda_pav.experiment.progress import update_task_progress

    relative_stem = os.path.join(
        "checkpoints",
        f"block_{int(block_index):03d}",
        stem,
    )
    paths = recorder.save(
        relative_stem,
        event_codes=event_codes,
        description=description,
    )
    checkpoint = {
        "block_index": int(block_index),
        "completed_units": int(completed_units),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": paths,
    }
    update_task_progress(
        session.output_dir,
        completed_units=completed_units,
        completed_blocks=block_index,
        checkpoint=checkpoint,
    )
    return paths


def task_metadata(session: TaskSession, task_name: str, settings: dict) -> dict:
    return {
        "task": task_name,
        "environment_id": session.environment_id,
        "subject_id": session.subject_id,
        "session_id": session.session_id,
        "run_number": session.run_number,
        "run_name": session.run_name,
        "suffix": session.suffix,
        "run_date": session.run_date,
        "laptop_id": session.laptop_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
    }
