# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Saved experiment sequences for the PySide experimenter console."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import platform
import random
import re
from copy import deepcopy
from datetime import datetime, timezone
import uuid

from tmda_pav.experiment.session import clean_identifier
from tmda_pav.experiment.task_session import clean_optional_suffix
from tmda_pav.experiment.tasks import TASKS
from tmda_pav.config.task_protocols import (
    default_task_protocol, load_task_protocol, validate_task_protocol,
)
from tmda_pav.config.protocol_paths import portable_task_protocol, relative_asset_path


SCHEMA_VERSION = 1
SEQUENCE_TASKS = tuple(task for task in TASKS if task.process_group != "setup")
SEQUENCE_TASKS_BY_KEY = {task.key: task for task in SEQUENCE_TASKS}
SESSION_ASSOCIATION_DIRECTORY = os.path.join(
    "protocols", "session_sequence_events"
)


def session_association_directory(shared_dir: str) -> str:
    return os.path.join(
        os.path.abspath(os.path.expanduser(shared_dir)),
        SESSION_ASSOCIATION_DIRECTORY,
    )


def load_session_sequence_associations(shared_dir: str) -> dict[str, str]:
    """Rebuild Session ID to sequence-path links from immutable shared events."""
    directory = session_association_directory(shared_dir)
    try:
        filenames = sorted(os.listdir(directory))
    except OSError:
        return {}
    events = []
    for filename in filenames:
        if not filename.lower().endswith(".json"):
            continue
        try:
            with open(os.path.join(directory, filename), encoding="utf-8") as event_file:
                event = json.load(event_file)
            session_id = clean_identifier(str(event["session_id"]))
            sequence_path = str(event["sequence_path"]).strip()
            if not sequence_path:
                continue
        except (OSError, KeyError, TypeError, ValueError):
            continue
        events.append((
            str(event.get("created_at_utc", "")),
            str(event.get("event_id", filename)),
            session_id,
            sequence_path,
        ))
    associations = {}
    for _created, _event_id, session_id, sequence_path in sorted(events):
        associations[session_id] = sequence_path
    return associations


def session_sequence_path(shared_dir: str, session_id: str) -> str:
    """Return the portable shared sequence associated with one Session ID."""
    shared_dir = os.path.abspath(os.path.expanduser(shared_dir))
    session_id = clean_identifier(session_id)
    relative = load_session_sequence_associations(shared_dir).get(session_id, "")
    if not relative:
        return ""
    relative_parts = relative.replace("\\", "/").split("/")
    candidate = os.path.abspath(os.path.join(shared_dir, *relative_parts))
    if os.path.commonpath((shared_dir, candidate)) != shared_dir:
        return ""
    return candidate


def associate_session_sequence(
    shared_dir: str,
    session_id: str,
    sequence_path: str,
) -> str:
    """Append a portable association between a Session ID and saved sequence."""
    shared_dir = os.path.abspath(os.path.expanduser(shared_dir))
    session_id = clean_identifier(session_id)
    sequence_path = os.path.abspath(os.path.expanduser(sequence_path))
    if os.path.commonpath((shared_dir, sequence_path)) != shared_dir:
        raise ValueError("The associated sequence must be saved inside Shared.")
    if not os.path.isfile(sequence_path):
        raise ValueError(f"Sequence protocol was not found: {sequence_path}")
    load_sequence_protocol(sequence_path)
    relative_path = os.path.relpath(sequence_path, shared_dir).replace(os.sep, "/")
    existing = load_session_sequence_associations(shared_dir)
    if existing.get(session_id) == relative_path:
        return sequence_path

    event_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc)
    event = {
        "schema_version": 1,
        "event_id": event_id,
        "created_at_utc": created_at.isoformat(),
        "computer_name": platform.node() or "Computer",
        "session_id": session_id,
        "sequence_path": relative_path,
    }
    directory = session_association_directory(shared_dir)
    os.makedirs(directory, exist_ok=True)
    timestamp = created_at.strftime("%Y%m%dT%H%M%S%fZ")
    actor = clean_identifier(event["computer_name"])
    path = os.path.join(directory, f"{timestamp}_{actor}_{event_id[:8]}.json")
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as event_file:
        json.dump(event, event_file, indent=2)
        event_file.flush()
        os.fsync(event_file.fileno())
    os.replace(temporary_path, path)
    return sequence_path


BLOCK_LABEL_MAX_LENGTH = 16


def clean_block_label(value) -> str:
    """Normalise a randomization block label; an empty label means a fixed step."""
    label = re.sub(r"\s+", " ", str(value or "")).strip().upper()
    if not label:
        return ""
    if len(label) > BLOCK_LABEL_MAX_LENGTH or not re.fullmatch(r"[A-Z0-9][A-Z0-9 _-]*", label):
        raise ValueError(
            "Block labels use letters, digits, spaces, '-' or '_' "
            f"(at most {BLOCK_LABEL_MAX_LENGTH} characters)."
        )
    return label


def randomized_step_order(steps: list[dict], seed: str) -> list[int]:
    """Return run order as indices into ``steps``.

    Steps without a block keep their position. Steps that share a block label
    are shuffled among the positions that block occupies. Each block is
    shuffled with its own seed derived from ``seed`` (the Session ID) and the
    block label, so the order is reproducible for a session and independent of
    other blocks. Without a seed the saved order is returned unchanged.
    """
    order = list(range(len(steps)))
    seed = str(seed or "").strip()
    if not seed:
        return order
    positions: dict[str, list[int]] = {}
    for index, step in enumerate(steps):
        label = str(step.get("block", "") or "")
        if label:
            positions.setdefault(label, []).append(index)
    for label, slots in positions.items():
        if len(slots) < 2:
            continue
        digest = hashlib.sha256(f"{seed}\x1f{label}".encode("utf-8")).digest()
        members = list(slots)
        random.Random(int.from_bytes(digest[:8], "big")).shuffle(members)
        for slot, member in zip(slots, members):
            order[slot] = member
    return order


def sequence_has_blocks(steps: list[dict]) -> bool:
    return any(str(step.get("block", "") or "") for step in steps)


# Block-order modes. "off" keeps the saved order; "random" draws a reproducible
# order from the Session ID; the balanced modes assign orders evenly across
# sessions on every device using append-only events in the shared folder.
RANDOMIZATION_MODES = ("off", "random", "latin", "all")
RANDOMIZATION_LABELS = {
    "off": "Fixed: keep saved order",
    "random": "Random per session",
    "latin": "Balanced: Latin square (Williams)",
    "all": "Balanced: every possible order",
}
ORDER_EVENTS_DIRECTORY = os.path.join("protocols", "sequence_order_events")
MAX_FULL_PERMUTATION_SIZE = 6


def clean_randomization(value) -> dict:
    mode = str((value or {}).get("mode", "off") if isinstance(value, dict) else value or "off")
    mode = mode.strip().lower() or "off"
    if mode not in RANDOMIZATION_MODES:
        raise ValueError(
            f"Block order must be one of: {', '.join(RANDOMIZATION_MODES)}."
        )
    return {"mode": mode}


def williams_orders(size: int) -> list[tuple[int, ...]]:
    """Williams Latin square: each task appears once in every position and
    follows every other task equally often (2n rows when n is odd)."""
    if size <= 1:
        return [tuple(range(size))]
    first = [0]
    low, high = 1, size - 1
    take_low = True
    while len(first) < size:
        if take_low:
            first.append(low)
            low += 1
        else:
            first.append(high)
            high -= 1
        take_low = not take_low
    rows = [tuple((value + shift) % size for value in first) for shift in range(size)]
    if size % 2:
        rows += [tuple(reversed(row)) for row in rows]
    return rows


def block_orders(size: int, mode: str) -> list[tuple[int, ...]]:
    """Candidate orders (as positions within the block) for a balanced mode."""
    if mode == "all":
        if size > MAX_FULL_PERMUTATION_SIZE:
            raise ValueError(
                f"'Every possible order' supports blocks of up to "
                f"{MAX_FULL_PERMUTATION_SIZE} tasks; use the Latin square instead."
            )
        return list(itertools.permutations(range(size)))
    return williams_orders(size)


def _block_slots(steps: list[dict]) -> dict[str, list[int]]:
    slots: dict[str, list[int]] = {}
    for index, step in enumerate(steps):
        label = str(step.get("block", "") or "")
        if label:
            slots.setdefault(label, []).append(index)
    return slots


def block_balance_key(sequence_name: str, label: str, mode: str, members: list[dict]) -> str:
    """Identify one balancing scheme; changing the block's tasks starts a new tally."""
    signature = json.dumps({
        "sequence": str(sequence_name or "").strip().casefold(),
        "block": label,
        "mode": mode,
        "members": [[str(step.get("task_key", "")), str(step.get("suffix", ""))] for step in members],
    }, sort_keys=True)
    return hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]


def order_events_directory(shared_dir: str) -> str:
    return os.path.join(os.path.abspath(os.path.expanduser(shared_dir)), ORDER_EVENTS_DIRECTORY)


def load_order_events(shared_dir: str) -> list[dict]:
    """Read every device's block-order assignments, oldest first."""
    if not shared_dir:
        return []
    directory = order_events_directory(shared_dir)
    try:
        filenames = sorted(os.listdir(directory))
    except OSError:
        return []
    events = []
    for filename in filenames:
        if not filename.lower().endswith(".json"):
            continue
        try:
            with open(os.path.join(directory, filename), encoding="utf-8") as event_file:
                event = json.load(event_file)
            event["session_id"] = clean_identifier(str(event["session_id"]))
            event["balance_key"] = str(event["balance_key"])
            event["row"] = int(event["row"])
        except (OSError, KeyError, TypeError, ValueError):
            continue
        events.append(event)
    events.sort(key=lambda item: (str(item.get("created_at_utc", "")), str(item.get("event_id", ""))))
    return events


def _session_hash(session_id: str, label: str) -> int:
    digest = hashlib.sha256(f"{session_id}\x1f{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def resolve_sequence_order(
    steps: list[dict],
    *,
    mode: str,
    session_id: str,
    sequence_name: str = "",
    shared_dir: str = "",
    commit: bool = False,
    events: list[dict] | None = None,
) -> tuple[list[int], list[dict]]:
    """Return the run order (indices into ``steps``) and one note per block.

    Balanced modes reuse a session's recorded order when one exists on any
    device; otherwise they pick the least-used order for that block (ties
    broken by the Session ID) and, with ``commit``, record it in Shared.
    """
    order = list(range(len(steps)))
    session_id = str(session_id or "").strip()
    mode = clean_randomization({"mode": mode})["mode"]
    if mode == "off" or not session_id:
        return order, []
    if mode == "random":
        order = randomized_step_order(steps, session_id)
        notes = [
            {"block": label, "source": "random", "positions": [order[slot] for slot in slots]}
            for label, slots in _block_slots(steps).items()
        ]
        return order, notes

    session_id = clean_identifier(session_id)
    if events is None:
        events = load_order_events(shared_dir)
    notes = []
    for label, slots in _block_slots(steps).items():
        members = [steps[slot] for slot in slots]
        candidates = block_orders(len(slots), mode)
        key = block_balance_key(sequence_name, label, mode, members)
        matching = [event for event in events if event["balance_key"] == key]
        recorded = next(
            (event for event in matching if event["session_id"] == session_id
             and 0 <= event["row"] < len(candidates)),
            None,
        )
        counts = [0] * len(candidates)
        for event in matching:
            if event["session_id"] != session_id and 0 <= event["row"] < len(candidates):
                counts[event["row"]] += 1
        if recorded is not None:
            row, source = recorded["row"], "recorded"
        else:
            lowest = min(counts)
            tied = [index for index, count in enumerate(counts) if count == lowest]
            row = tied[_session_hash(session_id, label) % len(tied)]
            source = "new"
            if commit and shared_dir:
                _write_order_event(shared_dir, {
                    "session_id": session_id,
                    "sequence_name": str(sequence_name or ""),
                    "block": label,
                    "mode": mode,
                    "balance_key": key,
                    "row": row,
                    "n_orders": len(candidates),
                    "tasks": [
                        [str(members[position].get("task_key", "")), str(members[position].get("suffix", ""))]
                        for position in candidates[row]
                    ],
                })
                source = "recorded"
        for slot, position in zip(slots, candidates[row]):
            order[slot] = slots[position]
        notes.append({
            "block": label,
            "source": source,
            "row": row,
            "n_orders": len(candidates),
            "counts": counts,
            "balance_key": key,
        })
    return order, notes


def _write_order_event(shared_dir: str, payload: dict) -> str:
    event_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc)
    event = {
        "schema_version": 1,
        "event_id": event_id,
        "created_at_utc": created_at.isoformat(),
        "computer_name": platform.node() or "Computer",
        **payload,
    }
    directory = order_events_directory(shared_dir)
    os.makedirs(directory, exist_ok=True)
    timestamp = created_at.strftime("%Y%m%dT%H%M%S%fZ")
    actor = clean_identifier(event["computer_name"])
    path = os.path.join(directory, f"{timestamp}_{actor}_{event_id[:8]}.json")
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as event_file:
        json.dump(event, event_file, indent=2)
        event_file.flush()
        os.fsync(event_file.fileno())
    os.replace(temporary_path, path)
    return path


def default_sequence_protocol() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "New experiment sequence",
        "steps": [],
    }


def validate_sequence_protocol(protocol: dict, *, source_dir: str = "") -> dict:
    """Freeze each step's parameters; source files are only provenance afterward."""
    if not isinstance(protocol, dict):
        raise ValueError("The experiment sequence must be a JSON object.")
    result = deepcopy(protocol)
    if int(result.get("schema_version", SCHEMA_VERSION)) != SCHEMA_VERSION:
        raise ValueError("Unsupported experiment-sequence schema version.")
    result["schema_version"] = SCHEMA_VERSION
    result["name"] = str(result.get("name", "")).strip() or "Experiment sequence"
    steps = result.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Add at least one task to the experiment sequence.")
    normalized_steps = []
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise ValueError(f"Sequence step {index} must be an object.")
        task_key = str(step.get("task_key", "")).strip()
        task = SEQUENCE_TASKS_BY_KEY.get(task_key)
        if task is None:
            raise ValueError(f"Sequence step {index} has an unavailable task: {task_key!r}.")
        suffix = clean_optional_suffix(step.get("suffix", ""))
        parameter_file = os.path.expanduser(str(step.get("parameter_file", "")).strip())
        if parameter_file and not os.path.isabs(parameter_file) and source_dir:
            relative_parts = parameter_file.replace("\\", "/").split("/")
            parameter_file = os.path.abspath(os.path.join(source_dir, *relative_parts))
        parameters = step.get("parameters")
        if parameters is not None:
            parameters = validate_task_protocol(task.key, parameters, source_dir=source_dir)
        elif parameter_file:
            parameters = load_task_protocol(task.key, parameter_file)
        elif task.requires_parameter_file:
            raise ValueError(f"Step {index} ({task.label}) requires a parameter file or embedded parameters.")
        else:
            parameters = validate_task_protocol(task.key, default_task_protocol(task.key))
        try:
            block = clean_block_label(step.get("block", ""))
        except ValueError as exc:
            raise ValueError(f"Sequence step {index}: {exc}") from exc
        normalized = {
            "task_key": task.key,
            "suffix": suffix,
            "parameter_file": parameter_file,
            "parameters": parameters,
        }
        if block:
            normalized["block"] = block
        normalized_steps.append(normalized)
    result["steps"] = normalized_steps
    result["randomization"] = clean_randomization(result.get("randomization"))
    if result["randomization"]["mode"] == "all":
        for label, slots in _block_slots(normalized_steps).items():
            if len(slots) > MAX_FULL_PERMUTATION_SIZE:
                raise ValueError(
                    f"Block {label} has {len(slots)} tasks; 'every possible order' supports "
                    f"up to {MAX_FULL_PERMUTATION_SIZE}. Use the Latin square instead."
                )
    return result


def load_sequence_protocol(path: str) -> dict:
    path = os.path.abspath(os.path.expanduser(path))
    with open(path, encoding="utf-8") as protocol_file:
        loaded = json.load(protocol_file)
    protocol = validate_sequence_protocol(loaded, source_dir=os.path.dirname(path))
    protocol["source_path"] = path
    return protocol


def save_sequence_protocol(path: str, protocol: dict) -> str:
    path = os.path.abspath(os.path.expanduser(path))
    normalized = validate_sequence_protocol(protocol, source_dir=os.path.dirname(path))
    normalized.pop("source_path", None)
    protocol_dir = os.path.dirname(path)
    for step in normalized["steps"]:
        step["parameters"] = portable_task_protocol(step["parameters"], protocol_dir)
        parameter_file = str(step.get("parameter_file", ""))
        if parameter_file:
            step["parameter_file"] = relative_asset_path(parameter_file, protocol_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as protocol_file:
        json.dump(normalized, protocol_file, indent=2)
        protocol_file.flush()
        os.fsync(protocol_file.fileno())
    os.replace(temporary_path, path)
    return path
