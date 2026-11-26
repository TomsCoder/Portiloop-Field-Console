# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shared defaults and session-level customization for the Portiloop montage."""

import json
import os
import re

TARGET_LSL_STREAM = "Portiloop Raw Data"

# Portiloop input order. REF and BIAS OUT are hardware connections and are not
# separate channels in the LSL stream.
CHANNEL_NAMES = ["TP10", "Fz", "Cz", "FC1", "FC2", "Pz", "EOG1", "EOG2"]
CHANNEL_TYPES = ["eeg", "eeg", "eeg", "eeg", "eeg", "eeg", "eog", "eog"]
VALID_CHANNEL_TYPES = ("eeg", "eog", "ecg", "emg", "misc")
VALID_DERIVED_OPERATIONS = ("average", "difference")
DEFAULT_FILTER_SETTINGS = {
    "highpass_hz": 1.0,
    "lowpass_hz": 40.0,
    "notch_hz": 60.0,
}
SESSION_MONTAGE_FILENAME = "portiloop_montage.json"
CONSOLE_VIEW_FILENAME = "portiloop_console_view.json"
CONSOLE_MONTAGE_ENV = "TMDA_PAV_CONSOLE_MONTAGE"

HARDWARE_REFERENCE = "TP9 (left mastoid)"
BIAS_LOCATION = "left earlobe"


def reference_electrode(value):
    name = str(value or "").split("(", 1)[0].strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", name):
        raise ValueError("Enter one reference electrode name, for example Cz or TP9.")
    return name

MONTAGE_SUMMARY = (
    "CH1 TP10 | CH2 Fz | CH3 Cz | CH4 FC1 | CH5 FC2 | CH6 Pz | "
    "CH7 EOG1 | CH8 EOG2 | REF TP9 (left mastoid) | BIAS left earlobe"
)


def validate_montage(channel_names, channel_types):
    names = [str(name).strip() for name in channel_names]
    types = [str(channel_type).strip().lower() for channel_type in channel_types]
    if len(names) != len(CHANNEL_NAMES) or len(types) != len(CHANNEL_TYPES):
        raise ValueError(f"The Portiloop montage must define {len(CHANNEL_NAMES)} channels.")
    if any(not name for name in names):
        raise ValueError("Every channel must have a non-empty name.")
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Channel names must be unique.")
    invalid_types = sorted(set(types) - set(VALID_CHANNEL_TYPES))
    if invalid_types:
        raise ValueError(
            f"Unsupported channel type(s): {', '.join(invalid_types)}. "
            f"Choose from {', '.join(VALID_CHANNEL_TYPES)}."
        )
    return names, types


def validate_derived_channels(derived_channels, channel_names):
    physical_names = [str(name).strip() for name in channel_names]
    physical_lookup = {name.casefold(): name for name in physical_names}
    used_names = set(physical_lookup)
    validated = []

    for index, definition in enumerate(derived_channels or [], start=1):
        if not isinstance(definition, dict):
            raise ValueError(f"Calculated signal {index} must be an object.")

        name = str(definition.get("name", "")).strip()
        channel_type = str(definition.get("type", "misc")).strip().lower()
        operation = str(definition.get("operation", "")).strip().lower()
        input_names = [
            str(input_name).strip()
            for input_name in definition.get("inputs", [])
            if str(input_name).strip()
        ]

        if not name:
            raise ValueError(f"Calculated signal {index} needs a name.")
        if name.casefold() in used_names:
            raise ValueError(f"Signal names must be unique; '{name}' is already used.")
        if channel_type not in VALID_CHANNEL_TYPES:
            raise ValueError(
                f"Unsupported type '{channel_type}' for calculated signal '{name}'."
            )
        if operation not in VALID_DERIVED_OPERATIONS:
            raise ValueError(
                f"Calculated signal '{name}' must use average or difference."
            )
        if operation == "difference" and len(input_names) != 2:
            raise ValueError(
                f"Difference signal '{name}' requires exactly two input electrodes."
            )
        if operation == "average" and len(input_names) < 2:
            raise ValueError(
                f"Average signal '{name}' requires at least two input electrodes."
            )
        if len({input_name.casefold() for input_name in input_names}) != len(input_names):
            raise ValueError(f"Calculated signal '{name}' repeats an input electrode.")

        missing = [
            input_name
            for input_name in input_names
            if input_name.casefold() not in physical_lookup
        ]
        if missing:
            raise ValueError(
                f"Calculated signal '{name}' refers to unknown input(s): "
                f"{', '.join(missing)}."
            )

        validated.append({
            "name": name,
            "type": channel_type,
            "operation": operation,
            "inputs": [physical_lookup[input_name.casefold()] for input_name in input_names],
        })
        used_names.add(name.casefold())

    return validated


def validate_hidden_channels(hidden_channels, channel_names, derived_channels):
    available = list(channel_names) + [
        definition["name"] for definition in derived_channels
    ]
    lookup = {name.casefold(): name for name in available}
    hidden = []
    for value in hidden_channels or []:
        name = str(value).strip()
        if not name:
            continue
        if name.casefold() not in lookup:
            raise ValueError(f"Unknown hidden setup signal: '{name}'.")
        canonical = lookup[name.casefold()]
        if canonical not in hidden:
            hidden.append(canonical)
    if len(hidden) == len(available):
        raise ValueError("At least one signal must remain visible in the setup console.")
    return hidden


def validate_filter_settings(filter_settings=None):
    settings = dict(DEFAULT_FILTER_SETTINGS)
    settings.update(filter_settings or {})
    try:
        highpass = float(settings["highpass_hz"])
        lowpass = float(settings["lowpass_hz"])
        notch = float(settings["notch_hz"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Filter frequencies must be numeric values.") from exc
    if highpass < 0:
        raise ValueError("High-pass frequency must be 0 Hz or greater.")
    if lowpass <= 0:
        raise ValueError("Low-pass frequency must be greater than 0 Hz.")
    if highpass > 0 and highpass >= lowpass:
        raise ValueError("High-pass frequency must be lower than low-pass frequency.")
    if notch < 0:
        raise ValueError("Notch frequency must be 0 Hz or greater; use 0 to disable it.")
    return {
        "highpass_hz": highpass,
        "lowpass_hz": lowpass,
        "notch_hz": notch,
    }


def validate_channel_map(mapping):
    if not isinstance(mapping, dict) or any(
        not isinstance(mapping.get(key), list) or not all(isinstance(value, str) for value in mapping[key])
        for key in ("channel_names", "channel_types")
    ):
        raise ValueError("The montage needs channel names and types in physical input order.")
    names, types = validate_montage(mapping["channel_names"], mapping["channel_types"])
    result = {"channel_names": names, "channel_types": types}
    if "hardware_reference" in mapping:
        reference = reference_electrode(mapping["hardware_reference"])
        if reference.casefold() != reference_electrode(HARDWARE_REFERENCE).casefold():
            result["hardware_reference"] = reference
    return result


def load_session_montage(session_dir=None, *, filename=SESSION_MONTAGE_FILENAME):
    path = os.path.join(session_dir, filename) if session_dir else ""
    if not path or not os.path.isfile(path):
        return {
            "channel_names": list(CHANNEL_NAMES),
            "channel_types": list(CHANNEL_TYPES),
            "derived_channels": [],
            "hidden_channels": [],
            "filter_settings": dict(DEFAULT_FILTER_SETTINGS),
            "customized": False,
            "path": path,
        }
    with open(path, encoding="utf-8") as montage_file:
        payload = json.load(montage_file)
    names, types = validate_montage(
        payload.get("channel_names", []),
        payload.get("channel_types", []),
    )
    derived_channels = validate_derived_channels(
        payload.get("derived_channels", []),
        names,
    )
    hidden_channels = validate_hidden_channels(
        payload.get("hidden_channels", []),
        names,
        derived_channels,
    )
    filter_settings = validate_filter_settings(payload.get("filter_settings"))
    reference = reference_electrode(payload.get("hardware_reference", HARDWARE_REFERENCE))
    return {
        **({"hardware_reference": reference} if reference != reference_electrode(HARDWARE_REFERENCE) else {}),
        "channel_names": names,
        "channel_types": types,
        "derived_channels": derived_channels,
        "hidden_channels": hidden_channels,
        "filter_settings": filter_settings,
        "customized": True,
        "path": path,
    }


def load_recording_montage(session_dir=None, *, console_map=None):
    """Resolve a console launch map without changing the session's local mapping."""
    if console_map is None:
        encoded = os.environ.get(CONSOLE_MONTAGE_ENV)
        console_map = json.loads(encoded) if encoded else None
    session = load_session_montage(session_dir)
    if console_map is None:
        return session
    mapping = validate_channel_map(console_map)
    view = load_session_montage(session_dir, filename=CONSOLE_VIEW_FILENAME)
    if not view["customized"]:
        view = session
    # A display formula belongs to the named electrodes, not their old slots.
    if set(view["channel_names"]) != set(mapping["channel_names"]):
        view = {**view, "derived_channels": [], "hidden_channels": []}
    view = {key: value for key, value in view.items() if key != "hardware_reference"}
    return {**view, **mapping, "console_override": True, "customized": True}


def save_session_montage(
    session_dir,
    channel_names,
    channel_types,
    derived_channels=None,
    hidden_channels=None,
    filter_settings=None,
    *,
    filename=SESSION_MONTAGE_FILENAME,
    hardware_reference=None,
):
    names, types = validate_montage(channel_names, channel_types)
    calculated = validate_derived_channels(derived_channels, names)
    hidden = validate_hidden_channels(hidden_channels, names, calculated)
    filters = validate_filter_settings(filter_settings)
    os.makedirs(session_dir, exist_ok=True)
    path = os.path.join(session_dir, filename)
    with open(path, "w", encoding="utf-8") as montage_file:
        json.dump(
            {
                "channel_names": names,
                "channel_types": types,
                "derived_channels": calculated,
                "hidden_channels": hidden,
                "filter_settings": filters,
                "hardware_reference": reference_electrode(hardware_reference or HARDWARE_REFERENCE),
                "bias_location": BIAS_LOCATION,
            },
            montage_file,
            indent=2,
        )
    return path
