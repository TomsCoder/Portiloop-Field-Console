# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Apply protocol files to task arguments and freeze reproducible launches."""

from __future__ import annotations

import json
import os
import tempfile

from tmda_pav.config.task_protocols import FIELDS, default_task_protocol, load_task_protocol, save_task_protocol, validate_task_protocol


def add_parameter_argument(parser):
    if "--parameter-file" not in parser._option_string_actions:
        parser.add_argument("--parameter-file", default="", help="Saved task parameters from the experiment console.")


def parse_task_arguments(parser, task_key, argv=None):
    """File values set defaults; explicit command-line values take precedence."""
    add_parameter_argument(parser)
    first = parser.parse_args(argv)
    protocol = load_task_protocol(task_key, first.parameter_file) if first.parameter_file else default_task_protocol(task_key)
    if first.parameter_file:
        destinations = {action.dest for action in parser._actions}
        parser.set_defaults(**{key: value for key, value in protocol["parameters"].items() if key in destinations})
    args = parser.parse_args(argv)
    if protocol is not None:
        for field in FIELDS[task_key]:
            if hasattr(args, field.key):
                protocol["parameters"][field.key] = getattr(args, field.key)
        protocol = validate_task_protocol(task_key, protocol)
    args.task_protocol = protocol
    return args


def freeze_launch_parameters(task_key: str, protocol: dict) -> str:
    """Create an immutable launch input before the child process starts."""
    payload = validate_task_protocol(task_key, protocol)
    handle, path = tempfile.mkstemp(prefix=f"tmda-{task_key}-", suffix=".json")
    with os.fdopen(handle, "w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
    return path


def preserve_task_parameters(output_dir: str, task_key: str, protocol: dict | None, *, resumed: bool) -> dict | None:
    path = os.path.join(output_dir, "task_parameters.json")
    if resumed:
        return load_task_protocol(task_key, path) if os.path.isfile(path) else None
    if protocol is not None:
        save_task_protocol(task_key, path, protocol)
    return protocol


def oddball_settings(task_key: str, protocol: dict) -> dict:
    """Map validated task settings onto the persistent legacy MMN engine."""
    p = validate_task_protocol(task_key, protocol)["parameters"]
    if task_key == "rest":
        settings = {"REST_DURATION_SEC": p["duration_sec"], "GONG_SL_DB": p["gong_sl_db"]}
        if p["gong_wav"]:
            settings["REST_END_GONG_PATH"] = p["gong_wav"]
        return settings
    mmn = p["mmn"]
    gaps = {item["id"]: float(item["features"].get("gap", {}).get("duration_ms", 0)) / 1000 for item in mmn["deviants"]}
    qc = mmn["rapid_qc"]
    settings = {
        "MMN_PROTOCOL": mmn, "DEVIANT_TYPES": [item["id"] for item in mmn["deviants"]],
        "DEVIANT_LABELS": {item["id"]: item["label"] for item in mmn["deviants"]},
        "GAP_DURATIONS": gaps, "DEVIANT_BLOCK_SIZE": 2 * len(gaps),
        "RUN_LENGTH_PROBS": {int(key): value / 100 for key, value in mmn["standard_run_probabilities"].items()},
        "SOA_SEC": mmn["soa_ms"] / 1000, "DURATION_SEC": mmn["duration_sec"],
        "TRIAL_COUNT": mmn.get("trial_count", 0), "BREAK_INTERVAL_SEC": mmn["block_duration_sec"],
        "HABITUATION_STANDARDS": mmn["habituation_standards"],
        "STIM_DUR_SEC": mmn["standard"]["duration_ms"] / 1000,
        "NOISE_RMS_TARGET": mmn["standard"]["target_rms"], "NOISE_TYPE": mmn["standard"]["noise_color"],
        "RAMP_MS_STIM": mmn["standard"]["outer_ramp_ms"],
        "RESPONSE_WINDOW": (p["response_start_sec"], p["response_end_sec"]),
        "RNG_SEED": p.get("seed") if p.get("seed") is not None else mmn.get("random_seed"),
        "RAPID_MMN_QC_ENABLED": qc["enabled"], "QC_EXTENSION_SEC": qc["extension_sec"],
        "QC_MMN_WINDOW": tuple(value / 1000 for value in qc["measurement_window_ms"]),
        "QC_MIN_ACCEPTED_PAIRS_PER_DEVIANT": qc["minimum_clean_pairs_per_deviant"],
        "QC_SME_CRITERION_UV": qc["sme_criterion_uV"],
    }
    if task_key == "active_training":
        settings.update(PRACTICE_SEC=p["practice_sec"], TOKEN_DEMO_REPEATS=p["demo_repeats"], FEEDBACK_SEC=p["feedback_sec"])
    else:
        longest_sound = max([mmn["standard"]["duration_ms"]] + [
            mmn["standard"]["duration_ms"] + item["features"].get("duration", {}).get("delta_ms", 0)
            for item in mmn["deviants"]
        ]) / 1000
        settings.update(BREAK_DURATION_SEC=p["break_duration_sec"] or None,
                        POST_BLOCK_RECORDING_SEC=max(p["post_block_sec"], p["response_end_sec"], longest_sound),
                        POST_TASK_RECORDING_SEC=max(p["post_task_sec"], p["response_end_sec"], longest_sound))
    if settings["TRIAL_COUNT"]:
        settings["DURATION_SEC"] = settings["TRIAL_COUNT"] * settings["SOA_SEC"]
    return settings


def sl_settings(protocol: dict) -> dict:
    p = validate_task_protocol("sl", protocol)["parameters"]
    from tmda_pav.audio.generation import SoundSpec
    spec = SoundSpec(kind=p["stimulus_type"], noise_color=p["noise_type"], token_path=p["stimulus_wav"],
                     frequency_hz=p["frequency_hz"], duration_sec=p["duration_sec"], target_rms=p["target_rms"],
                     onset_ramp_ms=p["ramp_ms"], offset_ramp_ms=p["ramp_ms"])
    return {"SL_DB": p["sl_db"], "SL_STEP_DB": p["step_db"], "SL_DB_MIN": p["minimum_dbfs"],
            "SL_DB_MAX": p["maximum_dbfs"], "SL_START_DB": p["start_dbfs"], "SOA_PREVIEW": p["preview_soa_sec"],
            "STIM_DUR_SEC": p["duration_sec"], "NOISE_RMS_TARGET": p["target_rms"], "RAMP_MS": p["ramp_ms"],
            "NOISE_TYPE": p["noise_type"] if p["stimulus_type"] == "noise" else p["stimulus_type"],
            "SL_STIMULUS_SPEC": spec}
