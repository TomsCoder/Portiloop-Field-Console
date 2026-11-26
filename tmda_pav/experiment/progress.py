# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Durable task progress, block checkpoints, and interrupted-run discovery."""

from __future__ import annotations

import glob
import json
import os
from datetime import datetime, timezone


TASK_STATE_FILENAME = "task_state.json"
TERMINAL_STATUSES = {"completed", "abandoned"}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def task_state_path(output_dir: str) -> str:
    return os.path.join(output_dir, TASK_STATE_FILENAME)


def load_task_state(output_dir: str) -> dict | None:
    path = task_state_path(output_dir)
    try:
        with open(path, encoding="utf-8") as state_file:
            state = json.load(state_file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return state if isinstance(state, dict) else None


def _write_state(output_dir: str, state: dict) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    path = task_state_path(output_dir)
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as state_file:
        json.dump(state, state_file, indent=2)
        state_file.flush()
        os.fsync(state_file.fileno())
    os.replace(temporary_path, path)
    return state


def initialize_task_state(
    output_dir: str,
    *,
    task_key: str,
    total_units: int | None = None,
    units_per_block: int | None = None,
    settings: dict | None = None,
) -> dict:
    """Create a run state, or register that an unfinished run was resumed."""
    existing = load_task_state(output_dir)
    if existing is not None:
        if existing.get("task_key") != task_key:
            raise ValueError(
                f"Run folder belongs to '{existing.get('task_key')}', not '{task_key}'."
            )
        if existing.get("status") in TERMINAL_STATUSES:
            raise ValueError("A completed task run cannot be resumed.")
        existing["status"] = "in_progress"
        existing["resume_count"] = int(existing.get("resume_count", 0)) + 1
        existing["resumed_at_utc"] = _now_utc()
        existing["updated_at_utc"] = existing["resumed_at_utc"]
        if settings is not None and not existing.get("settings"):
            existing["settings"] = settings
        return _write_state(output_dir, existing)

    now = _now_utc()
    state = {
        "schema_version": 1,
        "task_key": task_key,
        "status": "in_progress",
        "created_at_utc": now,
        "updated_at_utc": now,
        "resume_count": 0,
        "total_units": total_units,
        "units_per_block": units_per_block,
        "completed_units": 0,
        "completed_blocks": 0,
        "checkpoints": [],
        "settings": settings or {},
    }
    return _write_state(output_dir, state)


def update_task_progress(
    output_dir: str,
    *,
    completed_units: int | None = None,
    completed_blocks: int | None = None,
    status: str | None = None,
    checkpoint: dict | None = None,
    extra: dict | None = None,
) -> dict:
    """Atomically update progress after trial data or a block export is durable."""
    state = load_task_state(output_dir)
    if state is None:
        raise FileNotFoundError(f"No task state exists in '{output_dir}'.")
    if completed_units is not None:
        state["completed_units"] = max(
            int(state.get("completed_units", 0)), int(completed_units)
        )
    if completed_blocks is not None:
        state["completed_blocks"] = max(
            int(state.get("completed_blocks", 0)), int(completed_blocks)
        )
    if status is not None:
        state["status"] = str(status)
    if checkpoint is not None:
        checkpoints = list(state.get("checkpoints", []))
        checkpoints.append(dict(checkpoint))
        state["checkpoints"] = checkpoints
    if extra:
        state_extra = dict(state.get("extra", {}))
        state_extra.update(extra)
        state["extra"] = state_extra
    state["updated_at_utc"] = _now_utc()
    return _write_state(output_dir, state)


def configure_task_plan(
    output_dir: str,
    *,
    total_units: int | None,
    units_per_block: int,
    settings: dict,
) -> dict:
    """Persist the immutable schedule used by a new run; retain it on resume."""
    state = load_task_state(output_dir)
    if state is None:
        raise FileNotFoundError(f"No task state exists in '{output_dir}'.")
    if state.get("settings"):
        return state
    state["total_units"] = None if total_units is None else int(total_units)
    state["units_per_block"] = int(units_per_block)
    state["settings"] = settings
    state["updated_at_utc"] = _now_utc()
    return _write_state(output_dir, state)


def mark_task_interrupted(output_dir: str, *, reason: str = "stopped") -> dict:
    return update_task_progress(
        output_dir,
        status="interrupted",
        extra={"interruption_reason": str(reason), "interrupted_at_utc": _now_utc()},
    )


def mark_task_completed(output_dir: str) -> dict:
    return update_task_progress(
        output_dir,
        status="completed",
        extra={"completed_at_utc": _now_utc()},
    )


def mark_task_abandoned(output_dir: str) -> dict:
    """Retain an interrupted run but exclude it from future automatic resumes."""
    return update_task_progress(
        output_dir,
        status="abandoned",
        extra={"abandoned_at_utc": _now_utc()},
    )


def find_resumable_run(
    parent_dir: str,
    *,
    task_key: str,
    directory_pattern: str,
) -> str | None:
    """Return the newest unfinished run for a task, ignoring legacy folders."""
    candidates = []
    for output_dir in glob.glob(os.path.join(parent_dir, directory_pattern)):
        if not os.path.isdir(output_dir):
            continue
        state = load_task_state(output_dir)
        if not state or state.get("task_key") != task_key:
            continue
        if state.get("status") in TERMINAL_STATUSES:
            continue
        candidates.append((os.path.getmtime(task_state_path(output_dir)), output_dir))
    return max(candidates, default=(None, None))[1]
