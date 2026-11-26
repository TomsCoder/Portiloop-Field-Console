# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Read MMN protocol provenance without requiring the original sound assets."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from .mmn_reference import STANDARD_REFERENCE


def read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def mmn_settings(directory):
    saved = read_json(os.path.join(directory, "task_parameters.json"))
    state = read_json(os.path.join(directory, "task_state.json")).get("settings", {})
    if not state:
        state = read_json(os.path.join(directory, "multifeature_metadata.json")).get("settings", {})
    if not saved:
        saved = state.get("task_parameters") or state.get("protocol") or {}
    parameters = saved.get("parameters", {})
    protocol = parameters.get("mmn", saved if "deviants" in saved else {})
    return {
        "protocol": protocol,
        "task_mode": protocol.get("task_mode", state.get("task_mode", "")),
        "response_window": (parameters.get("response_start_sec", .1), parameters.get("response_end_sec", 1.)),
        "block_duration_sec": protocol.get("block_duration_sec", 180.),
    }


def behavior_path(directory):
    for filename in ("oddball_behavior.csv", "multifeature_behavior.csv"):
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            return path
    return ""


def bool_values(values):
    return values.astype(str).str.lower().str.strip().isin({"true", "1", "1.0", "yes"})


def read_trials(path):
    frame = pd.read_csv(path)
    if "stim_type" not in frame:
        raise ValueError("MMN behavior is missing stim_type.")
    frame = frame[~frame["stim_type"].astype(str).str.upper().eq("SUMMARY")].copy()
    frame["stim_type"] = frame["stim_type"].astype(str).str.lower()
    frame["actual_onset_lsl"] = pd.to_numeric(frame["actual_onset_lsl"], errors="coerce")
    frame = frame.dropna(subset=["actual_onset_lsl"]).sort_values("actual_onset_lsl", kind="stable").reset_index(drop=True)
    frame["is_deviant"] = (bool_values(frame["is_deviant"]) if "is_deviant" in frame
                           else ~frame["stim_type"].isin({"standard", "standard_pre", "habituation_standard"}))
    frame["is_habituation"] = (bool_values(frame["is_habituation"]) if "is_habituation" in frame
                              else frame["stim_type"].eq("habituation_standard"))
    if frame.empty:
        raise ValueError("No timestamped MMN trials were found.")
    if "block_idx" in frame and pd.to_numeric(frame["block_idx"], errors="coerce").notna().all():
        frame["block_idx"] = pd.to_numeric(frame["block_idx"])
        frame["block_source"] = "recorded"
    else:
        # Legacy fallback is explicit: elapsed time is not equivalent to saved blocks.
        duration = mmn_settings(os.path.dirname(path))["block_duration_sec"]
        frame["block_idx"] = ((frame["actual_onset_lsl"] - frame["actual_onset_lsl"].min()) // duration + 1).astype(int)
        frame["block_source"] = "inferred elapsed time"
    return frame


def mmn_event_spec(raw, fif_path, legacy_event_id):
    """Use configured deviant names, retaining legacy bit codes as a fallback."""
    protocol = mmn_settings(os.path.dirname(fif_path))["protocol"]
    names = [str(item["id"]).upper() for item in protocol.get("deviants", [])]
    annotations = set(map(str, raw.annotations.description))
    if not names:
        names = [name for name in legacy_event_id if name.startswith("DEV")]
    ids = dict(legacy_event_id)
    next_code = max(ids.values()) + 1
    for name in names:
        if name not in ids:
            ids[name] = next_code
            next_code += 1
    conditions = ["STANDARD", "STANDARD_PRE", *names]
    differences = [(f"{name} - all standards", name, STANDARD_REFERENCE) for name in names]
    return ids, conditions, differences


def event_blocks(events, event_id, fif_path):
    """Align block IDs by stimulus order, never by uncorrected LSL/FIF clocks."""
    inverse = {value: key.lower() for key, value in event_id.items()}
    names = [inverse[int(code)] for code in events[:, 2]]
    path = behavior_path(os.path.dirname(fif_path))
    if path:
        frame = read_trials(path)
        normalized = lambda name: "standard" if name in {"standard_pre", "habituation_standard"} else name
        if len(frame) == len(events) and [normalized(name) for name in names] == [normalized(name) for name in frame["stim_type"]]:
            return frame["block_idx"].to_numpy(), str(frame["block_source"].iloc[0])
    differences = np.diff(events[:, 0])
    typical = float(np.median(differences)) if len(differences) else 1.
    starts = np.r_[True, differences > max(2 * typical, typical + 1)]
    for index in range(1, len(events)):
        if names[index] == "habituation_standard" and names[index - 1] != "habituation_standard":
            starts[index] = True
    return np.cumsum(starts), "inferred annotation gaps/habituation"
