# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Versioned configuration for personalized multi-feature MMN protocols."""

from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from .protocol_paths import portable_task_protocol


SCHEMA_VERSION = 1
PARADIGM_SOUND_TYPES = {
    "musical": ("tones", "music_notes"),
    "speech": ("speech_tokens",),
    "non-natural": ("broadband_noise", "narrowband_noise", "tones"),
}
DEVIANCE_TYPES = (
    "intensity",
    "gap",
    "pitch",
    "duration",
    "jitter",
    "omission",
    "timbre",
    "rhythm",
)
SOUND_DEVIANCE_TYPES = {
    "broadband_noise": ("intensity", "gap", "duration", "jitter", "omission", "rhythm"),
    "narrowband_noise": ("intensity", "gap", "pitch", "duration", "jitter", "omission", "rhythm"),
    "tones": DEVIANCE_TYPES,
    "speech_tokens": DEVIANCE_TYPES,
    "music_notes": DEVIANCE_TYPES,
}
TIMBRES = ("sine", "triangle", "square", "sawtooth", "bright", "soft")


DEFAULT_MULTIFEATURE_PROTOCOL = {
    "schema_version": SCHEMA_VERSION,
    "name": "Default multi-feature MMN",
    "paradigm": "non-natural",
    "sound_type": "broadband_noise",
    "task_mode": "passive",
    "duration_sec": 900.0,
    "trial_count": 0,
    "random_seed": None,
    "soa_ms": 600.0,
    "block_duration_sec": 300.0,
    "habituation_standards": 10,
    "standard": {
        "duration_ms": 200.0,
        "pitch_hz": 1000.0,
        "bandwidth_hz": 300.0,
        "noise_color": "pink",
        "timbre": "sine",
        "token_path": "",
        "music_note": "A4",
        "target_rms": 0.20,
        "outer_ramp_ms": 2.0,
    },
    "standard_run_probabilities": {"1": 35.0, "2": 40.0, "3": 25.0},
    "deviants": [
        {
            "id": "gap10",
            "label": "10 ms gap",
            "features": {"gap": {"duration_ms": 10.0, "onset_ms": 100.0}},
        },
        {
            "id": "quieter",
            "label": "Intensity -6 dB",
            "features": {"intensity": {"delta_db": -6.0}},
        },
    ],
    "rapid_qc": {
        "enabled": True,
        "extension_sec": 180.0,
        "measurement_window_ms": [100.0, 250.0],
        "sme_criterion_uV": 0.5,
        "minimum_clean_pairs_per_deviant": 10,
    },
}


def default_multifeature_protocol() -> dict:
    return deepcopy(DEFAULT_MULTIFEATURE_PROTOCOL)


def _finite_number(value, label: str, *, minimum=None, maximum=None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not (number == number and abs(number) != float("inf")):
        raise ValueError(f"{label} must be finite.")
    if minimum is not None and number < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{label} must be at most {maximum}.")
    return number


def _safe_deviant_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_")
    if not cleaned or cleaned.lower() == "standard":
        raise ValueError("Each deviant needs a non-standard ID.")
    return cleaned.lower()


def validate_multifeature_protocol(protocol: dict, *, source_dir: str = "") -> dict:
    """Validate and normalize a protocol loaded from JSON or the editor."""
    if not isinstance(protocol, dict):
        raise ValueError("The multi-feature protocol must be a JSON object.")
    result = deepcopy(protocol)
    if int(result.get("schema_version", SCHEMA_VERSION)) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported multi-feature schema version.")
    result["schema_version"] = SCHEMA_VERSION
    result["name"] = str(result.get("name", "")).strip() or "Multi-feature MMN"
    paradigm = str(result.get("paradigm", "")).strip().lower()
    if paradigm not in PARADIGM_SOUND_TYPES:
        raise ValueError(f"Paradigm must be one of: {', '.join(PARADIGM_SOUND_TYPES)}.")
    sound_type = str(result.get("sound_type", "")).strip().lower()
    if sound_type not in PARADIGM_SOUND_TYPES[paradigm]:
        choices = ", ".join(PARADIGM_SOUND_TYPES[paradigm])
        raise ValueError(f"{paradigm} protocols allow these sound types: {choices}.")
    result["paradigm"] = paradigm
    result["sound_type"] = sound_type
    mode = str(result.get("task_mode", "passive")).strip().lower()
    if mode not in {"active", "passive"}:
        raise ValueError("Task mode must be active or passive.")
    result["task_mode"] = mode
    result["duration_sec"] = _finite_number(
        result.get("duration_sec"), "Duration", minimum=10.0
    )
    count = _finite_number(result.get("trial_count", 0), "Trial count", minimum=0, maximum=1000000)
    if count != int(count):
        raise ValueError("Trial count must be a whole number (0 uses duration).")
    result["trial_count"] = int(count)
    seed = result.get("random_seed")
    if seed not in (None, ""):
        numeric_seed = _finite_number(seed, "Random seed", minimum=0, maximum=2 ** 32 - 1)
        if numeric_seed != int(numeric_seed):
            raise ValueError("Random seed must be a whole number.")
        seed = int(numeric_seed)
    else:
        seed = None
    result["random_seed"] = seed
    result["soa_ms"] = _finite_number(result.get("soa_ms"), "SOA", minimum=100.0)
    result["block_duration_sec"] = _finite_number(
        result.get("block_duration_sec"), "Block duration", minimum=10.0
    )
    result["habituation_standards"] = int(
        _finite_number(
            result.get("habituation_standards", 10),
            "Habituation standards",
            minimum=0,
        )
    )

    standard = dict(result.get("standard") or {})
    standard["duration_ms"] = _finite_number(
        standard.get("duration_ms"), "Standard duration", minimum=10.0
    )
    if standard["duration_ms"] >= result["soa_ms"]:
        raise ValueError("Standard duration must be shorter than the SOA.")
    standard["pitch_hz"] = _finite_number(
        standard.get("pitch_hz", 1000), "Standard pitch", minimum=20.0
    )
    standard["bandwidth_hz"] = _finite_number(
        standard.get("bandwidth_hz", 300), "Noise bandwidth", minimum=1.0
    )
    standard["target_rms"] = _finite_number(
        standard.get("target_rms", 0.2), "Target RMS", minimum=0.001, maximum=0.7
    )
    standard["outer_ramp_ms"] = _finite_number(
        standard.get("outer_ramp_ms", 2.0), "Outer ramp", minimum=0.0
    )
    if 2 * standard["outer_ramp_ms"] > standard["duration_ms"]:
        raise ValueError("The two sound ramps must fit within the standard duration.")
    noise_color = str(standard.get("noise_color", "pink")).lower()
    if noise_color not in {"white", "pink"}:
        raise ValueError("Noise color must be white or pink.")
    standard["noise_color"] = noise_color
    timbre = str(standard.get("timbre", "sine")).lower()
    if timbre not in TIMBRES:
        raise ValueError(f"Timbre must be one of: {', '.join(TIMBRES)}.")
    standard["timbre"] = timbre
    standard["music_note"] = str(standard.get("music_note", "A4")).strip() or "A4"
    token_path = os.path.expanduser(str(standard.get("token_path", "")).strip())
    if token_path and not os.path.isabs(token_path) and source_dir:
        token_path = os.path.abspath(os.path.join(source_dir, token_path))
    if sound_type == "speech_tokens" and not token_path:
        raise ValueError("Speech-token protocols require a standard WAV file.")
    if token_path and not os.path.isfile(token_path):
        raise ValueError(f"Speech token was not found: {token_path}")
    standard["token_path"] = token_path
    result["standard"] = standard

    probabilities = result.get("standard_run_probabilities")
    if not isinstance(probabilities, dict) or not probabilities:
        raise ValueError("Add at least one standard-run probability.")
    normalized_probabilities = {}
    for run_length, percentage in probabilities.items():
        try:
            count = int(run_length)
        except (TypeError, ValueError) as exc:
            raise ValueError("Standard-run lengths must be whole numbers.") from exc
        if count < 1:
            raise ValueError("Standard-run lengths must be at least one.")
        normalized_probabilities[str(count)] = _finite_number(
            percentage, f"Probability for {count} standards", minimum=0.0
        )
    total = sum(normalized_probabilities.values())
    if abs(total - 100.0) > 0.01:
        raise ValueError(f"Standard-run probabilities must sum to 100%, not {total:g}%.")
    result["standard_run_probabilities"] = dict(
        sorted(normalized_probabilities.items(), key=lambda item: int(item[0]))
    )

    deviants = result.get("deviants")
    if not isinstance(deviants, list) or not deviants:
        raise ValueError("Add at least one deviant stimulus.")
    if len(deviants) > 12:
        raise ValueError("A maximum of 12 deviant definitions is supported.")
    normalized_deviants = []
    seen_ids = set()
    for index, deviant in enumerate(deviants, start=1):
        if not isinstance(deviant, dict):
            raise ValueError(f"Deviant {index} must be an object.")
        deviant_id = _safe_deviant_id(deviant.get("id", ""))
        if deviant_id in seen_ids:
            raise ValueError(f"Duplicate deviant ID: {deviant_id}")
        seen_ids.add(deviant_id)
        features = dict(deviant.get("features") or {})
        unknown = set(features) - set(DEVIANCE_TYPES)
        if unknown:
            raise ValueError(f"Unknown deviance type(s): {', '.join(sorted(unknown))}.")
        if not features:
            raise ValueError(f"Deviant '{deviant_id}' has no feature changes.")
        unavailable = set(features) - set(SOUND_DEVIANCE_TYPES[sound_type])
        if unavailable:
            allowed = ", ".join(SOUND_DEVIANCE_TYPES[sound_type])
            raise ValueError(
                f"{sound_type} does not support {', '.join(sorted(unavailable))}. "
                f"Available deviances: {allowed}."
            )
        normalized_features = {}
        if "intensity" in features:
            normalized_features["intensity"] = {
                "delta_db": _finite_number(
                    features["intensity"].get("delta_db", 0), "Intensity delta"
                )
            }
        if "gap" in features:
            gap = features["gap"]
            duration = _finite_number(gap.get("duration_ms"), "Gap duration", minimum=0.1)
            onset = _finite_number(gap.get("onset_ms", 100), "Gap onset", minimum=0.0)
            normalized_features["gap"] = {"duration_ms": duration, "onset_ms": onset}
        if "pitch" in features:
            normalized_features["pitch"] = {
                "semitones": _finite_number(
                    features["pitch"].get("semitones", 0), "Pitch shift"
                )
            }
        if "duration" in features:
            delta = _finite_number(
                features["duration"].get("delta_ms", 0), "Duration delta"
            )
            if standard["duration_ms"] + delta < 10 or standard["duration_ms"] + delta >= result["soa_ms"]:
                raise ValueError(f"Duration deviance in '{deviant_id}' is outside valid bounds.")
            normalized_features["duration"] = {"delta_ms": delta}
        effective_duration = standard["duration_ms"] + float(
            normalized_features.get("duration", {}).get("delta_ms", 0.0)
        )
        if "gap" in normalized_features:
            gap = normalized_features["gap"]
            if gap["onset_ms"] + gap["duration_ms"] >= effective_duration:
                raise ValueError(
                    f"Gap in '{deviant_id}' falls outside its resulting duration."
                )
        if "jitter" in features:
            offset = _finite_number(features["jitter"].get("offset_ms", 0), "Jitter")
            if abs(offset) >= result["soa_ms"] / 2:
                raise ValueError("Jitter must be less than half the SOA.")
            normalized_features["jitter"] = {"offset_ms": offset}
        if "omission" in features:
            normalized_features["omission"] = {"enabled": True}
        if "timbre" in features:
            feature = features["timbre"]
            target = str(feature.get("value", "")).strip().lower()
            token = os.path.expanduser(str(feature.get("token_path", "")).strip())
            if token and not os.path.isabs(token) and source_dir:
                token = os.path.abspath(os.path.join(source_dir, token))
            if sound_type == "speech_tokens":
                if not token or not os.path.isfile(token):
                    raise ValueError(f"Speech timbre deviance '{deviant_id}' needs a WAV file.")
                normalized_features["timbre"] = {"token_path": token}
            else:
                if target not in TIMBRES:
                    raise ValueError(f"Unknown timbre '{target}' in '{deviant_id}'.")
                normalized_features["timbre"] = {"value": target}
        if "rhythm" in features:
            delta = _finite_number(
                features["rhythm"].get("soa_delta_ms", 0), "Rhythm SOA delta"
            )
            if abs(delta) >= result["soa_ms"] / 2:
                raise ValueError("Rhythm SOA change must be less than half the base SOA.")
            normalized_features["rhythm"] = {"soa_delta_ms": delta}
        if 2 * standard["outer_ramp_ms"] > effective_duration:
            raise ValueError(f"The sound ramps do not fit deviant '{deviant_id}'.")
        offset_ms = (normalized_features.get("jitter", {}).get("offset_ms", 0.)
                     + normalized_features.get("rhythm", {}).get("soa_delta_ms", 0.))
        if offset_ms < standard["duration_ms"] - result["soa_ms"] or offset_ms + effective_duration >= result["soa_ms"]:
            raise ValueError(f"Timing changes in '{deviant_id}' overlap the neighboring standard.")
        normalized_deviants.append({
            "id": deviant_id,
            "label": str(deviant.get("label", "")).strip() or deviant_id,
            "features": normalized_features,
        })
    result["deviants"] = normalized_deviants

    rapid_qc = dict(result.get("rapid_qc") or {})
    rapid_qc["enabled"] = bool(rapid_qc.get("enabled", True))
    rapid_qc["extension_sec"] = _finite_number(
        rapid_qc.get("extension_sec", 180), "QC extension duration", minimum=10.0
    )
    window = rapid_qc.get("measurement_window_ms", [100, 250])
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("QC measurement window must contain start and end milliseconds.")
    window = [float(window[0]), float(window[1])]
    if not 0 <= window[0] < window[1] <= 1000:
        raise ValueError("QC measurement window must be ordered and between 0 and 1000 ms.")
    rapid_qc["measurement_window_ms"] = window
    rapid_qc["sme_criterion_uV"] = _finite_number(
        rapid_qc.get("sme_criterion_uV", 0.5), "SME criterion", minimum=0.01
    )
    # Keep the legacy JSON key so saved sequences retain their QC thresholds.
    # The value now counts clean deviants, not standard/deviant pairs.
    rapid_qc["minimum_clean_pairs_per_deviant"] = int(_finite_number(
        rapid_qc.get("minimum_clean_pairs_per_deviant", 10),
        "Minimum clean trials per deviant",
        minimum=2,
    ))
    result["rapid_qc"] = rapid_qc
    return result


def load_multifeature_protocol(path: str) -> dict:
    path = os.path.abspath(os.path.expanduser(path))
    with open(path, encoding="utf-8") as protocol_file:
        loaded = json.load(protocol_file)
    protocol = validate_multifeature_protocol(loaded, source_dir=os.path.dirname(path))
    protocol["source_path"] = path
    return protocol


def save_multifeature_protocol(path: str, protocol: dict) -> str:
    path = os.path.abspath(os.path.expanduser(path))
    normalized = validate_multifeature_protocol(protocol, source_dir=os.path.dirname(path))
    normalized.pop("source_path", None)
    normalized = portable_task_protocol(normalized, os.path.dirname(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as protocol_file:
        json.dump(normalized, protocol_file, indent=2)
        protocol_file.flush()
        os.fsync(protocol_file.fileno())
    os.replace(temporary_path, path)
    return path


def deviant_feature_description(deviant: dict) -> str:
    descriptions = []
    for feature, settings in deviant.get("features", {}).items():
        if feature == "intensity":
            descriptions.append(f"intensity {settings['delta_db']:+g} dB")
        elif feature == "gap":
            descriptions.append(f"{settings['duration_ms']:g} ms gap")
        elif feature == "pitch":
            descriptions.append(f"pitch {settings['semitones']:+g} semitones")
        elif feature == "duration":
            descriptions.append(f"duration {settings['delta_ms']:+g} ms")
        elif feature == "jitter":
            descriptions.append(f"jitter {settings['offset_ms']:+g} ms")
        elif feature == "omission":
            descriptions.append("omission")
        elif feature == "timbre":
            descriptions.append("timbre change")
        elif feature == "rhythm":
            descriptions.append(f"rhythm {settings['soa_delta_ms']:+g} ms")
    return ", ".join(descriptions)
