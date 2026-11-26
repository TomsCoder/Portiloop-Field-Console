# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Validated, reusable parameters for every bounded experiment task.

Each paradigm uses a task-keyed envelope; MMN envelopes embed the
multi-feature stimulus/deviant schema for the gap deviants.
Only explicit task fields are accepted: identity, devices, and output locations
remain launch-context settings.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os

from .multifeature import default_multifeature_protocol, validate_multifeature_protocol
from .protocol_paths import portable_task_protocol


@dataclass(frozen=True)
class ParameterField:
    key: str
    label: str
    default: object
    kind: str = "float"
    minimum: float = 0.
    maximum: float = 86400.
    choices: tuple = ()
    help: str = ""


def number(key, label, default, minimum=0., maximum=86400., *, integer=False, help=""):
    return ParameterField(key, label, default, "int" if integer else "float", minimum, maximum, help=help)


def choice(key, label, default, choices):
    return ParameterField(key, label, default, "choice", choices=tuple(choices))


_MMN_FIELDS = (
    number("break_duration_sec", "Minimum break (s; 0 = self-paced)", 0),
    number("response_start_sec", "Response window start (s)", .1, 0, 10),
    number("response_end_sec", "Response window end (s)", 1., .01, 10),
    number("post_block_sec", "Recording tail per block (s)", 1.2, .1, 60),
    number("post_task_sec", "Recording tail at task end (s)", 1.5, .1, 60),
    ParameterField("seed", "Random seed (blank = random)", None, "seed"),
)
FIELDS = {
    "rest": (
        number("duration_sec", "Rest duration (s)", 180., .1),
        number("gong_sl_db", "End gong level (dB SL)", 40., 0, 80),
        ParameterField("gong_wav", "End gong WAV (blank = bundled)", "", "file"),
    ),
    "active": _MMN_FIELDS,
    "passive": _MMN_FIELDS,
    "active_training": (
        number("practice_sec", "Practice duration (s)", 25., 1),
        number("demo_repeats", "Example repetitions / sound", 2, 1, 100, integer=True),
        number("feedback_sec", "Feedback display (s)", .35, .01, 10),
        number("response_start_sec", "Response window start (s)", .1, 0, 10),
        number("response_end_sec", "Response window end (s)", 1., .01, 10),
        ParameterField("seed", "Random seed (blank = random)", None, "seed"),
    ),
    "sl": (
        choice("stimulus_type", "Stimulus", "noise", ("noise", "tone", "wav")),
        choice("noise_type", "Noise color", "white", ("white", "pink")),
        ParameterField("stimulus_wav", "Stimulus WAV", "", "file"),
        number("frequency_hz", "Tone frequency (Hz)", 1000., 20, 20000),
        number("duration_sec", "Stimulus duration (s)", .2, .01, 30),
        number("target_rms", "Stimulus RMS before level scaling", .2, .001, .7),
        number("ramp_ms", "Onset/offset ramps (ms)", 2., 0, 1000),
        number("preview_soa_sec", "Preview onset interval (s)", 1., .02, 60),
        number("sl_db", "Task level above threshold (dB SL)", 40., 0, 80),
        number("step_db", "Adjustment step (dB)", 2., .1, 20),
        number("minimum_dbfs", "Minimum adjustment level (dBFS)", -100., -160, 0),
        number("maximum_dbfs", "Maximum adjustment level (dBFS)", 0., -160, 0),
        number("start_dbfs", "Starting level (dBFS)", -60., -160, 0),
    ),
    "audio_latency": (
        number("trials", "Number of trials", 100, 1, 100000, integer=True),
        number("trials_per_block", "Save checkpoint every N trials", 10, 1, 100000, integer=True),
        number("timeout_sec", "Acquisition timeout (s)", 10., .1, 300),
        number("stimulus_duration_sec", "Pink-noise duration (s)", 1., .01, 30),
        number("pulse_level_pct", "Initial pink-noise amplitude (% full scale)", .1, .01, 100),
        number("minimum_threshold", "Minimum signal excursion (uV)", 1., 0, 1000000),
        choice("detection_mode", "Detection method", "automatic", ("automatic", "transient", "broadband")),
        number("filter_low_hz", "High-pass (Hz; 0 = off)", 1., 0, 1000),
        number("filter_high_hz", "Low-pass (Hz; 0 = off)", 40., 0, 10000),
        ParameterField("channel", "Detection electrode (blank = choose in task)", "", "text"),
    ),
}
TASK_PARAMETER_KEYS = tuple(FIELDS)
MMN_KEYS = ("active", "passive", "active_training")


def default_task_protocol(task_key: str) -> dict:
    if task_key not in FIELDS:
        raise ValueError(f"Task has no experiment parameters: {task_key}")
    parameters = {field.key: deepcopy(field.default) for field in FIELDS[task_key]}
    if task_key in MMN_KEYS:
        mmn = default_multifeature_protocol()
        mmn.update(task_mode="passive" if task_key == "passive" else "active",
                   block_duration_sec=300. if task_key == "passive" else 180.)
        mmn["standard"]["outer_ramp_ms"] = 1.
        mmn["deviants"] = [
            {"id": f"dev{duration}", "label": f"{duration} ms gap",
             "features": {"gap": {"duration_ms": float(duration), "onset_ms": 100.}}}
            for duration in (5, 10, 15)
        ]
        parameters["mmn"] = mmn
    return {"schema_version": 1, "task_key": task_key, "name": task_key.replace("_", " ").title(), "parameters": parameters}


def validate_task_protocol(task_key: str, protocol: dict, *, source_dir: str = "") -> dict:
    if not isinstance(protocol, dict) or protocol.get("task_key") != task_key or protocol.get("schema_version", 1) != 1:
        raise ValueError(f"Expected a version-1 {task_key} protocol.")
    defaults = default_task_protocol(task_key)
    values = protocol.get("parameters", {})
    if not isinstance(values, dict) or set(values) - set(defaults["parameters"]):
        raise ValueError(f"Unsupported {task_key} parameter(s): {set(values) - set(defaults['parameters']) if isinstance(values, dict) else values}")
    parameters = {**defaults["parameters"], **deepcopy(values)}
    for field in FIELDS[task_key]:
        value = parameters[field.key]
        if field.kind in {"int", "float", "seed"}:
            if field.kind == "seed" and value in (None, ""):
                parameters[field.key] = None
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{field.label} must be a number.") from exc
            if not math.isfinite(numeric):
                raise ValueError(f"{field.label} must be finite.")
            if field.kind in {"int", "seed"} and numeric != int(numeric):
                raise ValueError(f"{field.label} must be a whole number.")
            low, high = (0, 2 ** 32 - 1) if field.kind == "seed" else (field.minimum, field.maximum)
            if not low <= numeric <= high:
                raise ValueError(f"{field.label} must be between {low:g} and {high:g}.")
            parameters[field.key] = int(numeric) if field.kind in {"int", "seed"} else numeric
        elif field.kind == "choice":
            if value not in field.choices:
                raise ValueError(f"{field.label}: choose from {', '.join(field.choices)}.")
        else:
            parameters[field.key] = str(value).strip()
            if field.kind == "file" and parameters[field.key]:
                path = os.path.expanduser(parameters[field.key])
                if not os.path.isabs(path) and source_dir:
                    path = os.path.abspath(os.path.join(source_dir, *path.replace('\\', '/').split('/')))
                if not os.path.isfile(path):
                    raise ValueError(f"Audio file not found: {path}")
                parameters[field.key] = path
    p = parameters
    if task_key == "audio_latency" and p["filter_low_hz"] and p["filter_high_hz"] and p["filter_low_hz"] >= p["filter_high_hz"]:
        raise ValueError("High-pass cutoff must be below the low-pass cutoff.")
    if task_key == "sl":
        if not p["minimum_dbfs"] <= p["start_dbfs"] <= p["maximum_dbfs"] or p["minimum_dbfs"] >= p["maximum_dbfs"]:
            raise ValueError("SL start level must lie between distinct minimum and maximum levels.")
        if p["preview_soa_sec"] <= p["duration_sec"] or 2 * p["ramp_ms"] > p["duration_sec"] * 1000:
            raise ValueError("SL preview interval must exceed sound duration, and ramps must fit the sound.")
        if p["stimulus_type"] == "wav" and not p["stimulus_wav"]:
            raise ValueError("Choose a WAV for the SL stimulus.")
    if task_key in MMN_KEYS:
        if p["response_start_sec"] >= p["response_end_sec"]:
            raise ValueError("Response window end must follow its start.")
        mmn = validate_multifeature_protocol(p["mmn"], source_dir=source_dir)
        mmn["task_mode"] = "passive" if task_key == "passive" else "active"
        p["mmn"] = mmn
    return {"schema_version": 1, "task_key": task_key, "name": str(protocol.get("name") or defaults["name"]).strip(), "parameters": p}


def load_task_protocol(task_key: str, path: str) -> dict:
    path = os.path.abspath(os.path.expanduser(path))
    with open(path, encoding="utf-8") as handle:
        return validate_task_protocol(task_key, json.load(handle), source_dir=os.path.dirname(path))


def save_task_protocol(task_key: str, path: str, protocol: dict) -> str:
    path = os.path.abspath(os.path.expanduser(path))
    payload = validate_task_protocol(task_key, protocol, source_dir=os.path.dirname(path))
    payload.pop("source_path", None)
    payload = portable_task_protocol(payload, os.path.dirname(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return path


def protocol_summary(task_key: str, protocol: dict) -> str:
    p = protocol["parameters"]
    if task_key in MMN_KEYS:
        p = p["mmn"]
        count = int(p.get("trial_count", 0))
        return f"{protocol['name']} | {str(count) + ' trials' if count else str(p['duration_sec']) + ' s'} | {p['sound_type']} | {len(p['deviants'])} deviants"
    return str(protocol["name"]) + " | " + ", ".join(
        f"{key.replace('_', ' ')}: {p[key]}" for key in ("duration_sec", "trials", "practice_sec") if key in p
    )
