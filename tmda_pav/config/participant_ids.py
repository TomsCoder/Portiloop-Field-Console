# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Conflict-resistant participant IDs for offline multi-laptop collection."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import platform
import secrets
import string
import uuid

from tmda_pav.experiment.session import clean_identifier


PARTICIPANT_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
LAPTOP_LETTERS = tuple(string.ascii_uppercase)
PARTICIPANT_RANDOM_LENGTH = 4
ASSIGNMENT_DIRECTORY = os.path.join("participant_ids", "laptop_letter_events")


def assignment_directory(shared_dir: str) -> str:
    return os.path.join(os.path.abspath(os.path.expanduser(shared_dir)), ASSIGNMENT_DIRECTORY)


def _clean_letter(value: str) -> str:
    letter = str(value or "").strip().upper()
    if letter not in LAPTOP_LETTERS:
        raise ValueError("The laptop participant-ID code must be one letter from A to Z.")
    return letter


def load_laptop_letter_assignments(shared_dir: str) -> dict[str, str]:
    """Rebuild current laptop-letter assignments from immutable shared events."""
    directory = assignment_directory(shared_dir)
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
            laptop_id = clean_identifier(str(event["laptop_id"]))
            letter = _clean_letter(event["letter"])
        except (OSError, KeyError, TypeError, ValueError):
            continue
        events.append((
            str(event.get("created_at_utc", "")),
            str(event.get("event_id", filename)),
            laptop_id,
            letter,
        ))
    assignments = {}
    for _created, _event_id, laptop_id, letter in sorted(events):
        assignments[laptop_id] = letter
    return assignments


def duplicate_laptop_letters(assignments: dict[str, str]) -> dict[str, list[str]]:
    owners: dict[str, list[str]] = {}
    for laptop_id, letter in assignments.items():
        owners.setdefault(_clean_letter(letter), []).append(laptop_id)
    return {
        letter: sorted(laptops, key=str.casefold)
        for letter, laptops in owners.items()
        if len(laptops) > 1
    }


def available_laptop_letters(
    assignments: dict[str, str],
    laptop_id: str,
) -> list[str]:
    """Return letters not owned by another laptop."""
    laptop_id = clean_identifier(laptop_id)
    used_elsewhere = {
        _clean_letter(letter)
        for owner, letter in assignments.items()
        if owner != laptop_id
    }
    return [letter for letter in LAPTOP_LETTERS if letter not in used_elsewhere]


def assign_laptop_letter(shared_dir: str, laptop_id: str, letter: str) -> str:
    """Append one stable laptop-letter assignment without replacing shared files."""
    laptop_id = clean_identifier(laptop_id)
    letter = _clean_letter(letter)
    assignments = load_laptop_letter_assignments(shared_dir)
    owners = sorted(
        owner
        for owner, assigned in assignments.items()
        if owner != laptop_id and assigned == letter
    )
    if owners:
        raise ValueError(
            f"Letter {letter} is already assigned to: {', '.join(owners)}."
        )
    if assignments.get(laptop_id) == letter:
        return letter

    event_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc)
    event = {
        "schema_version": 1,
        "event_id": event_id,
        "created_at_utc": created_at.isoformat(),
        "computer_name": platform.node() or "Computer",
        "laptop_id": laptop_id,
        "letter": letter,
    }
    directory = assignment_directory(shared_dir)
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
    return letter


def generate_participant_id(
    laptop_letter: str,
    existing_ids,
    *,
    random_length: int = PARTICIPANT_RANDOM_LENGTH,
    max_attempts: int = 1000,
) -> str:
    """Generate ``A7KMP``-style IDs while excluding ambiguous characters."""
    letter = _clean_letter(laptop_letter)
    if int(random_length) < 2:
        raise ValueError("Participant IDs need at least two random characters.")
    existing = {str(value).strip().upper() for value in existing_ids}
    for _attempt in range(int(max_attempts)):
        random_part = "".join(
            secrets.choice(PARTICIPANT_ALPHABET) for _ in range(int(random_length))
        )
        candidate = f"{letter}{random_part}"
        if candidate not in existing:
            return candidate
    raise RuntimeError("Could not reserve a unique participant ID. Try again.")
