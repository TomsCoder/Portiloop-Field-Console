# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Discover reusable task protocols and sequences stored in Shared."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os


from .task_protocols import FIELDS

PROTOCOL_KINDS = ("sequences", *FIELDS)


@dataclass(frozen=True)
class ProtocolCatalogEntry:
    kind: str
    name: str
    path: str


def protocol_directory(shared_dir: str, kind: str) -> str:
    if kind not in PROTOCOL_KINDS:
        raise ValueError(f"Unsupported protocol kind: {kind}")
    return os.path.join(os.path.abspath(os.path.expanduser(shared_dir)), "protocols", kind)


def discover_protocols(shared_dir: str, kind: str) -> list[ProtocolCatalogEntry]:
    """Return every readable JSON protocol of one kind, sorted by display name."""
    directory = protocol_directory(shared_dir, kind)
    entries = []
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    for filename in names:
        if not filename.lower().endswith(".json"):
            continue
        path = os.path.join(directory, filename)
        try:
            with open(path, encoding="utf-8") as protocol_file:
                payload = json.load(protocol_file)
            name = str(payload.get("name", "")).strip() or os.path.splitext(filename)[0]
        except (OSError, TypeError, ValueError):
            continue
        entries.append(ProtocolCatalogEntry(kind=kind, name=name, path=path))
    return sorted(entries, key=lambda entry: (entry.name.casefold(), entry.path.casefold()))
