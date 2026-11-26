# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Inspect and safely relocate one recorded task run within the Data hierarchy."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3

from tmda_pav.config.database import session_directory
from tmda_pav.experiment.progress import load_task_state
from tmda_pav.experiment.session import clean_identifier
from tmda_pav.experiment.task_session import (
    build_task_run_name,
    clean_optional_suffix,
    task_folder_base,
)


HISTORY_FILENAME = "database_management_history.json"
IDENTITY_KEYS = {
    "environment_id",
    "subject_id",
    "session_id",
    "suffix",
    "run_name",
    "run_number",
}


@dataclass(frozen=True)
class RecordingLocation:
    path: str
    environment_id: str
    subject_id: str
    session_id: str
    run_name: str
    task_key: str
    suffix: str
    iteration: int
    run_date: str
    status: str


@dataclass(frozen=True)
class RelocationPlan:
    database_dir: str
    source: RecordingLocation
    environment_id: str
    subject_id: str
    session_id: str
    suffix: str
    run_name: str
    destination_path: str

    @property
    def changed(self) -> bool:
        return os.path.abspath(self.source.path) != os.path.abspath(self.destination_path)


@dataclass(frozen=True)
class RelocationResult:
    destination_path: str
    renamed_paths: int
    updated_json_files: int
    updated_sqlite_files: int
    warnings: tuple[str, ...]


def _path_inside(parent: str, child: str) -> bool:
    try:
        return os.path.commonpath((parent, child)) == parent
    except ValueError:
        return False


def _parse_current_run_name(task_key: str, run_name: str) -> tuple[str, int, str]:
    base = task_folder_base(task_key)
    match = re.fullmatch(
        rf"{re.escape(base)}(?:_(?P<suffix>.+))?_"
        rf"(?P<iteration>\d+)_(?P<date>\d{{4}}-\d{{2}}-\d{{2}})",
        run_name,
    )
    if match is None:
        raise ValueError(
            "The selected folder does not use the current task naming format "
            f"({base}[_suffix]_NNN_YYYY-MM-DD)."
        )
    suffix = clean_optional_suffix(match.group("suffix") or "")
    return suffix, int(match.group("iteration")), match.group("date")


def inspect_recording_folder(database_dir: str, selected_path: str) -> RecordingLocation:
    """Validate a task-run folder and recover its identity from path and state."""
    database_dir = os.path.abspath(os.path.expanduser(database_dir))
    selected_path = os.path.abspath(os.path.expanduser(selected_path))
    if not os.path.isdir(selected_path):
        raise ValueError("Select an existing task recording folder.")
    if not _path_inside(database_dir, selected_path):
        raise ValueError("The selected folder is outside the configured Data folder.")
    relative_parts = Path(os.path.relpath(selected_path, database_dir)).parts
    if len(relative_parts) != 4:
        raise ValueError(
            "Select one task-run folder directly below "
            "Data/Environment/Subject/Session."
        )
    environment_id, subject_id, session_id, run_name = relative_parts
    if any(part.startswith((".", "_")) for part in relative_parts):
        raise ValueError("Special database folders cannot be relocated with this tool.")
    state = load_task_state(selected_path)
    if state is None:
        raise ValueError("The selected folder has no readable task_state.json file.")
    task_key = str(state.get("task_key", "")).strip()
    if not task_key:
        raise ValueError("The task state does not identify the recorded task.")
    suffix, iteration, run_date = _parse_current_run_name(task_key, run_name)
    return RecordingLocation(
        path=selected_path,
        environment_id=clean_identifier(environment_id),
        subject_id=clean_identifier(subject_id),
        session_id=clean_identifier(session_id),
        run_name=run_name,
        task_key=task_key,
        suffix=suffix,
        iteration=iteration,
        run_date=run_date,
        status=str(state.get("status", "unknown")),
    )


def plan_recording_relocation(
    database_dir: str,
    selected_path: str,
    *,
    environment_id: str,
    subject_id: str,
    session_id: str,
    suffix: str,
) -> RelocationPlan:
    """Build and validate a task relocation without changing the database."""
    source = inspect_recording_folder(database_dir, selected_path)
    database_dir = os.path.abspath(os.path.expanduser(database_dir))
    environment_id = clean_identifier(environment_id)
    subject_id = clean_identifier(subject_id)
    session_id = clean_identifier(session_id)
    suffix = clean_optional_suffix(suffix)
    run_name = build_task_run_name(
        source.task_key,
        suffix=suffix,
        iteration=source.iteration,
        run_date=source.run_date,
    )
    destination_path = os.path.join(
        session_directory(database_dir, environment_id, subject_id, session_id),
        run_name,
    )
    if (
        os.path.abspath(destination_path) != os.path.abspath(source.path)
        and os.path.exists(destination_path)
    ):
        raise FileExistsError(
            "The destination recording folder already exists: "
            f"{destination_path}"
        )
    return RelocationPlan(
        database_dir=database_dir,
        source=source,
        environment_id=environment_id,
        subject_id=subject_id,
        session_id=session_id,
        suffix=suffix,
        run_name=run_name,
        destination_path=destination_path,
    )


def _normalized_key(key) -> str:
    return str(key).strip().casefold().replace(" ", "_")


def _updated_value(value, plan: RelocationPlan):
    replacements = {
        "environment_id": plan.environment_id,
        "subject_id": plan.subject_id,
        "session_id": plan.session_id,
        "suffix": plan.suffix,
        "run_name": plan.run_name,
        "run_number": plan.source.iteration,
    }
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = _normalized_key(key)
            result[key] = (
                replacements[normalized]
                if normalized in replacements
                else _updated_value(item, plan)
            )
        return result
    if isinstance(value, list):
        return [_updated_value(item, plan) for item in value]
    if isinstance(value, str):
        old_stem = (
            f"{plan.source.subject_id}_{plan.source.session_id}_{plan.source.run_name}"
        )
        new_stem = f"{plan.subject_id}_{plan.session_id}_{plan.run_name}"
        return value.replace(plan.source.path, plan.destination_path).replace(
            old_stem,
            new_stem,
        )
    return value


def _atomic_write_json(path: str, value) -> None:
    temporary_path = f"{path}.database-management.tmp"
    with open(temporary_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2)
        output_file.flush()
        os.fsync(output_file.fileno())
    os.replace(temporary_path, path)


def _rename_identity_files(root_path: str, plan: RelocationPlan) -> int:
    old_stem = f"{plan.source.subject_id}_{plan.source.session_id}_{plan.source.run_name}"
    new_stem = f"{plan.subject_id}_{plan.session_id}_{plan.run_name}"
    if old_stem == new_stem:
        return 0
    renamed = 0
    for root, directory_names, filenames in os.walk(root_path, topdown=False):
        for name in [*filenames, *directory_names]:
            if old_stem not in name:
                continue
            source = os.path.join(root, name)
            destination = os.path.join(root, name.replace(old_stem, new_stem))
            if os.path.exists(destination):
                raise FileExistsError(f"Cannot rename recording artifact: {destination}")
            os.replace(source, destination)
            renamed += 1
    return renamed


def _update_json_files(root_path: str, plan: RelocationPlan) -> tuple[int, list[str]]:
    updated = 0
    warnings = []
    for path in Path(root_path).rglob("*.json"):
        if path.name == HISTORY_FILENAME:
            continue
        try:
            with path.open(encoding="utf-8") as input_file:
                original = json.load(input_file)
            replacement = _updated_value(original, plan)
            if replacement != original:
                _atomic_write_json(str(path), replacement)
                updated += 1
        except (OSError, TypeError, ValueError) as exc:
            warnings.append(f"Could not update JSON metadata {path.name}: {exc}")
    return updated, warnings


def _update_sqlite_file(path: str, plan: RelocationPlan) -> None:
    with sqlite3.connect(path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "metadata" in tables:
            rows = list(connection.execute("SELECT key, value_json FROM metadata"))
            for key, encoded in rows:
                try:
                    value = json.loads(encoded)
                except (TypeError, ValueError):
                    continue
                normalized = _normalized_key(key)
                if normalized in IDENTITY_KEYS:
                    replacement = _updated_value({normalized: value}, plan)[normalized]
                else:
                    replacement = _updated_value(value, plan)
                if replacement != value:
                    connection.execute(
                        "UPDATE metadata SET value_json=? WHERE key=?",
                        (json.dumps(replacement), key),
                    )

        for table in sorted(tables - {"metadata", "sqlite_sequence"}):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
                continue
            columns = list(connection.execute(f'PRAGMA table_info("{table}")'))
            json_columns = [
                str(column[1])
                for column in columns
                if str(column[1]).casefold().endswith("_json")
            ]
            for column in json_columns:
                rows = list(
                    connection.execute(
                        f'SELECT rowid, "{column}" FROM "{table}"'
                    )
                )
                for rowid, encoded in rows:
                    try:
                        value = json.loads(encoded)
                    except (TypeError, ValueError):
                        continue
                    replacement = _updated_value(value, plan)
                    if replacement != value:
                        connection.execute(
                            f'UPDATE "{table}" SET "{column}"=? WHERE rowid=?',
                            (json.dumps(replacement), rowid),
                        )
        connection.commit()


def _update_sqlite_files(root_path: str, plan: RelocationPlan) -> tuple[int, list[str]]:
    updated = 0
    warnings = []
    for path in Path(root_path).rglob("*.sqlite3"):
        try:
            _update_sqlite_file(str(path), plan)
            updated += 1
        except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
            warnings.append(f"Could not update SQLite metadata {path.name}: {exc}")
    return updated, warnings


def _remove_empty_parents(path: str, stop_at: str) -> None:
    current = os.path.dirname(path)
    stop_at = os.path.abspath(stop_at)
    while _path_inside(stop_at, current) and current != stop_at:
        try:
            os.rmdir(current)
        except OSError:
            break
        current = os.path.dirname(current)


def _append_history(plan: RelocationPlan, result: dict) -> None:
    path = os.path.join(plan.destination_path, HISTORY_FILENAME)
    try:
        with open(path, encoding="utf-8") as history_file:
            history = json.load(history_file)
        if not isinstance(history, list):
            history = []
    except (FileNotFoundError, OSError, TypeError, ValueError):
        history = []
    history.append({
        "changed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": plan.source.path,
            "environment_id": plan.source.environment_id,
            "subject_id": plan.source.subject_id,
            "session_id": plan.source.session_id,
            "suffix": plan.source.suffix,
            "run_name": plan.source.run_name,
        },
        "destination": {
            "path": plan.destination_path,
            "environment_id": plan.environment_id,
            "subject_id": plan.subject_id,
            "session_id": plan.session_id,
            "suffix": plan.suffix,
            "run_name": plan.run_name,
        },
        **result,
    })
    _atomic_write_json(path, history)


def relocate_recording(plan: RelocationPlan) -> RelocationResult:
    """Move one run atomically, then align filenames and editable metadata."""
    current = inspect_recording_folder(plan.database_dir, plan.source.path)
    if current != plan.source:
        raise RuntimeError("The selected recording changed after it was inspected.")
    if not plan.changed:
        raise ValueError("No Environment, Subject, Session, or suffix change was entered.")
    if os.path.exists(plan.destination_path):
        raise FileExistsError(
            f"The destination recording folder already exists: {plan.destination_path}"
        )
    os.makedirs(os.path.dirname(plan.destination_path), exist_ok=True)
    os.replace(plan.source.path, plan.destination_path)

    warnings = []
    renamed_paths = 0
    try:
        renamed_paths = _rename_identity_files(plan.destination_path, plan)
    except OSError as exc:
        warnings.append(f"Could not rename every ID-bearing artifact: {exc}")
    updated_json, json_warnings = _update_json_files(plan.destination_path, plan)
    updated_sqlite, sqlite_warnings = _update_sqlite_files(plan.destination_path, plan)
    warnings.extend(json_warnings)
    warnings.extend(sqlite_warnings)
    summary = {
        "renamed_paths": renamed_paths,
        "updated_json_files": updated_json,
        "updated_sqlite_files": updated_sqlite,
        "warnings": warnings,
    }
    _append_history(plan, summary)
    _remove_empty_parents(plan.source.path, plan.database_dir)
    return RelocationResult(
        destination_path=plan.destination_path,
        renamed_paths=renamed_paths,
        updated_json_files=updated_json,
        updated_sqlite_files=updated_sqlite,
        warnings=tuple(warnings),
    )
