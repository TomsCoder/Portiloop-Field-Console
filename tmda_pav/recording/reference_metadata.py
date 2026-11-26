# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Reference provenance in FIF descriptions, independent of current console settings."""

from __future__ import annotations

import json
import re

from tmda_pav.config.montage import reference_electrode

PREFIX = "TMDA_PAV_EEG_REFERENCE_JSON:"


def electrode_name(value):
    """Accept a single electrode label, also stripping legacy '(left mastoid)'."""
    return reference_electrode(value)


def extract_reference_audit(description):
    for line in str(description or "").splitlines():
        if line.startswith(PREFIX):
            try:
                audit = json.loads(line[len(PREFIX):])
            except (ValueError, TypeError):
                return None
            return audit if isinstance(audit, dict) and audit.get("schema_version") == 1 else None
    return None


def embed_reference_audit(description, audit):
    lines = [line for line in str(description or "").splitlines() if not line.startswith(PREFIX)]
    lines.append(PREFIX + json.dumps(audit, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return "\n".join(line for line in lines if line)


def reference_label(references):
    if references == "average":
        return "Average EEG"
    if isinstance(references, list) and references:
        ordered = sorted(references, key=lambda name: tuple(
            (1, int(part)) if part.isdigit() else (0, part.casefold())
            for part in re.split(r"(\d+)", name)))
        return ordered[0] if len(ordered) == 1 else "mean(" + ", ".join(ordered) + ")"
    return "Unknown"


def reference_from_info(info):
    """A legacy hardware label is not proof of the current software reference."""
    description = str(info.get("description") or "")
    audit = extract_reference_audit(description)
    legacy = re.search(r"hardware reference:\s*([^;\n]+)", description, re.IGNORECASE)
    hardware = str((audit or {}).get("hardware_reference") or (legacy.group(1).strip() if legacy else ""))
    current = (audit or {}).get("current_reference")
    if not (current == "average" or isinstance(current, list) and current and all(isinstance(name, str) for name in current)):
        current = None
    origin = "FIF reference audit" if current is not None else "Unknown"
    if audit is None and PREFIX not in description and hardware and not info.get("custom_ref_applied", False):
        try:
            current = [electrode_name(hardware)]
            origin = "Legacy FIF description (confirm physical wiring)"
        except ValueError:
            pass
    return {"hardware_reference": hardware, "current_reference": current,
            "reference": reference_label(current), "reference_source": origin,
            "audit": audit}


def acquisition_reference_audit(hardware_reference):
    return {"schema_version": 1, "hardware_reference": electrode_name(hardware_reference),
            "current_reference": [electrode_name(hardware_reference)], "history": []}
