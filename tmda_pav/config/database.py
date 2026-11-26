# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Database paths and persistent environment/subject/session ID lists."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import uuid

from tmda_pav.experiment.session import clean_identifier
from tmda_pav.config.laptop import laptop_directory


DATABASE_ENV = "FATIGUEMMN_DATABASE_DIR"
REGISTRY_FILENAME = ".fatiguemmn_ids.json"
REGISTRY_EVENTS_DIRECTORY = "id_events"


def default_database_dir(script_dir: str | os.PathLike[str]) -> str:
    """Return the configured database root, preserving the old protocol default."""
    configured = os.environ.get(DATABASE_ENV, "").strip()
    return os.path.abspath(os.path.expanduser(configured or os.path.join(script_dir, "protocol")))


def requested_database_dir(
    argv=None,
    *,
    script_dir: str | os.PathLike[str],
) -> str:
    """Read a database root without consuming arguments intended for a task."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--database-dir", default=default_database_dir(script_dir))
    args, _unknown = parser.parse_known_args(argv)
    return os.path.abspath(os.path.expanduser(str(args.database_dir)))


def environment_directory(database_dir: str, environment_id: str) -> str:
    return os.path.join(database_dir, clean_identifier(environment_id))


def subject_directory(database_dir: str, environment_id: str, subject_id: str) -> str:
    return os.path.join(
        environment_directory(database_dir, environment_id),
        clean_identifier(subject_id),
    )


def session_directory(
    database_dir: str,
    environment_id: str,
    subject_id: str,
    session_id: str,
) -> str:
    return os.path.join(
        subject_directory(database_dir, environment_id, subject_id),
        clean_identifier(session_id),
    )


def calibration_file(database_dir: str, environment_id: str, subject_id: str) -> str:
    """Return the subject-level SL calibration path for one environment."""
    return os.path.join(
        subject_directory(database_dir, environment_id, subject_id),
        "sl_calibration.json",
    )


def order_ids_for_display(values: list[str], exists_callback) -> list[str]:
    """Place on-disk IDs first, then list-only IDs, alphabetizing each group."""
    return sorted(values, key=lambda value: (not bool(exists_callback(value)), value.casefold()))


class IDRegistry:
    """Merge append-only shared ID operations with IDs discovered in Data."""

    def __init__(self, shared_dir: str, data_dir: str | None = None):
        self.shared_dir = os.path.abspath(os.path.expanduser(shared_dir))
        self.database_dir = os.path.abspath(os.path.expanduser(data_dir or shared_dir))
        self.path = os.path.join(self.shared_dir, REGISTRY_FILENAME)
        self.events_dir = os.path.join(self.shared_dir, REGISTRY_EVENTS_DIRECTORY)
        self.data = self._load()

    @staticmethod
    def _empty() -> dict:
        return {
            "environments": [],
            "subjects": [],
            "sessions": [],
            "laptops": [],
            "suffixes": [],
        }

    def _load(self) -> dict:
        result = self._load_legacy()
        try:
            event_paths = sorted(Path(self.events_dir).glob("*.json"))
        except OSError:
            event_paths = []
        events = []
        for path in event_paths:
            try:
                with path.open(encoding="utf-8") as event_file:
                    event = json.load(event_file)
                events.append(event)
            except (OSError, ValueError, TypeError):
                continue
        for event in sorted(
            events,
            key=lambda item: (
                str(item.get("created_at_utc", "")),
                str(item.get("event_id", "")),
            ),
        ):
            self._apply_event(result, event)
        return result

    def _load_legacy(self) -> dict:
        result = self._empty()
        legacy_paths = [self.path]
        data_legacy_path = os.path.join(self.database_dir, REGISTRY_FILENAME)
        if data_legacy_path != self.path:
            legacy_paths.append(data_legacy_path)
        for legacy_path in legacy_paths:
            try:
                with open(legacy_path, encoding="utf-8") as registry_file:
                    loaded = json.load(registry_file)
            except (FileNotFoundError, OSError, ValueError, TypeError):
                continue
            for key in ("environments", "subjects", "sessions", "laptops", "suffixes"):
                values = loaded.get(key, [])
                if isinstance(values, dict):
                    # Migrate the former environment/subject-scoped registry format.
                    values = [item for items in values.values() for item in items]
                cleaned = self._clean_values(values if isinstance(values, list) else [])
                result[key] = self._merge(result[key], cleaned)
        return result

    @staticmethod
    def _key_for_level(level: str) -> str:
        key = "suffixes" if level == "suffix" else f"{level}s"
        if key not in IDRegistry._empty():
            raise ValueError(f"Unknown ID level: {level}")
        return key

    @classmethod
    def _apply_event(cls, data: dict, event: dict) -> None:
        try:
            action = str(event["action"])
            level = str(event["level"])
            key = cls._key_for_level(level)
        except (KeyError, ValueError):
            return
        if action == "add":
            try:
                value = clean_identifier(str(event["value"]))
            except (KeyError, ValueError):
                return
            if value not in data[key]:
                data[key].append(value)
        elif action == "remove":
            try:
                value = clean_identifier(str(event["value"]))
            except (KeyError, ValueError):
                return
            data[key] = [item for item in data[key] if item != value]
        elif action == "rename":
            try:
                old_value = clean_identifier(str(event["value"]))
                new_value = clean_identifier(str(event["new_value"]))
            except (KeyError, ValueError):
                return
            data[key] = [item for item in data[key] if item != old_value]
            if new_value not in data[key]:
                data[key].append(new_value)
        data[key].sort(key=str.casefold)

    def _write_event(self, action: str, level: str, value: str, **extra) -> None:
        event_id = uuid.uuid4().hex
        event = {
            "schema_version": 1,
            "event_id": event_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "computer_name": platform.node() or "Computer",
            "action": action,
            "level": level,
            "value": value,
            **extra,
        }
        os.makedirs(self.events_dir, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        actor = clean_identifier(event["computer_name"])
        path = os.path.join(self.events_dir, f"{timestamp}_{actor}_{event_id[:8]}.json")
        temporary_path = f"{path}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as event_file:
            json.dump(event, event_file, indent=2)
            event_file.flush()
            os.fsync(event_file.fileno())
        os.replace(temporary_path, path)

    @staticmethod
    def _clean_values(values) -> list[str]:
        cleaned = []
        for value in values:
            try:
                identifier = clean_identifier(str(value))
            except ValueError:
                continue
            if identifier not in cleaned:
                cleaned.append(identifier)
        return sorted(cleaned, key=str.casefold)

    @staticmethod
    def _merge(values: list[str], discovered: list[str]) -> list[str]:
        return sorted(set(values).union(discovered), key=str.casefold)

    def save(self) -> None:
        """Retained for compatibility; changes are persisted by operation methods."""

    def environments(self) -> list[str]:
        return list(self.data["environments"])

    def subjects(self, environment_id: str = "") -> list[str]:
        return list(self.data["subjects"])

    def sessions(self, environment_id: str = "", subject_id: str = "") -> list[str]:
        return list(self.data["sessions"])

    def laptops(self) -> list[str]:
        return list(self.data["laptops"])

    def suffixes(self) -> list[str]:
        """Return optional labels appended to task output names, such as ``post``."""
        return list(self.data["suffixes"])

    def add(self, level: str, value: str, *, environment_id="", subject_id="") -> str:
        identifier = clean_identifier(value)
        key = self._key_for_level(level)
        target = self.data[key]
        if identifier not in target:
            self._write_event("add", level, identifier)
            target.append(identifier)
            target.sort(key=str.casefold)
        return identifier

    def remove(self, level: str, value: str, *, environment_id="", subject_id="") -> None:
        """Remove an ID from this registry only; never touch a data directory."""
        self.remove_many(
            level,
            [value],
            environment_id=environment_id,
            subject_id=subject_id,
        )

    def remove_many(
        self,
        level: str,
        values,
        *,
        environment_id="",
        subject_id="",
    ) -> list[str]:
        """Remove multiple saved IDs atomically without touching data folders."""
        key = self._key_for_level(level)
        identifiers = {clean_identifier(value) for value in values}
        target = self.data[key]
        removed = [identifier for identifier in target if identifier in identifiers]
        if removed:
            for identifier in removed:
                self._write_event("remove", level, identifier)
            self.data[key] = [identifier for identifier in target if identifier not in identifiers]
        return removed

    def rename(
        self,
        level: str,
        old_value: str,
        new_value: str,
        *,
        environment_id="",
        subject_id="",
    ) -> str:
        """Rename one saved-list entry without moving any data directory."""
        old_identifier = clean_identifier(old_value)
        new_identifier = clean_identifier(new_value)
        key = self._key_for_level(level)
        target = self.data[key]
        if old_identifier not in target:
            raise ValueError(f"Saved {level} ID '{old_identifier}' was not found.")
        if new_identifier != old_identifier and new_identifier in target:
            raise ValueError(f"Saved {level} ID '{new_identifier}' already exists.")
        self._write_event("rename", level, old_identifier, new_value=new_identifier)
        target[target.index(old_identifier)] = new_identifier
        target.sort(key=str.casefold)
        return new_identifier

    @staticmethod
    def _directories(path: str) -> list[str]:
        try:
            entries = list(Path(path).iterdir())
        except (FileNotFoundError, OSError):
            return []
        return sorted(
            entry.name
            for entry in entries
            if entry.is_dir()
            and not entry.name.startswith((".", "_"))
            and entry.name not in {REGISTRY_EVENTS_DIRECTORY, "protocols"}
        )

    def refresh_from_database(self) -> dict[str, int]:
        """Merge the three directory levels into the registry and save it."""
        discovered_environments = self._directories(self.database_dir)
        for value in discovered_environments:
            self.add("environment", value)
        subject_count = 0
        session_count = 0
        discovered_subject_ids = []
        discovered_session_ids = []
        for environment_id in discovered_environments:
            environment_path = environment_directory(self.database_dir, environment_id)
            discovered_subjects = self._directories(environment_path)
            subject_count += len(discovered_subjects)
            discovered_subject_ids.extend(discovered_subjects)
            for subject_id in discovered_subjects:
                discovered_sessions = self._directories(
                    subject_directory(self.database_dir, environment_id, subject_id)
                )
                session_count += len(discovered_sessions)
                discovered_session_ids.extend(discovered_sessions)
        for value in discovered_subject_ids:
            self.add("subject", value)
        for value in discovered_session_ids:
            self.add("session", value)
        discovered_laptops = self._directories(
            os.path.join(self.database_dir, "_laptops")
        )
        for value in discovered_laptops:
            self.add("laptop", value)
        return {
            "environments": len(discovered_environments),
            "subjects": subject_count,
            "sessions": session_count,
            "laptops": len(discovered_laptops),
        }

    def exists(self, level: str, value: str, *, environment_id="", subject_id="") -> bool:
        if not value:
            return False
        if level == "environment":
            path = environment_directory(self.database_dir, value)
        elif level == "subject":
            path = subject_directory(self.database_dir, environment_id, value)
        elif level == "session":
            path = session_directory(
                self.database_dir, environment_id, subject_id, value
            )
        elif level == "laptop":
            path = laptop_directory(self.database_dir, value)
        elif level == "suffix":
            return value in self.data["suffixes"]
        else:
            raise ValueError(f"Unknown ID level: {level}")
        return os.path.isdir(path)
