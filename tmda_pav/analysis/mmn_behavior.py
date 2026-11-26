# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Active-MMN hit rates, response times, and trial-based signal detection.

Saved hit/miss outcomes remain authoritative. A false-alarm press counts toward
d' only once per eligible standard. Extra presses, habituation, and break-time
presses remain visible in audit columns, not additional noise trials.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from .figures import save_analysis_figure
from .mmn_trials import mmn_settings, read_trials
from .recording_metadata import parse_recording_metadata
from .tables import contextualize_metric_columns
from .runs import table_summary_metrics


def is_passive(path, frame=None):
    frame = read_trials(path) if frame is None else frame
    mode = mmn_settings(os.path.dirname(path))["task_mode"]
    if "task_mode" in frame and frame["task_mode"].astype(str).str.lower().eq("passive").all():
        return True
    outcomes = frame.get("outcome", pd.Series("", index=frame.index)).astype(str)
    return mode == "passive" or outcomes.str.contains("passive", case=False).any() or "passivemmn" in os.path.dirname(path).lower()


def signal_detection(hits, signals, false_alarm_trials, noise_trials):
    """Hautus log-linear correction applied to all four contingency cells."""
    if signals == 0 or noise_trials == 0:
        return np.nan, np.nan, np.nan, np.nan
    h = (hits + .5) / (signals + 1)
    f = (false_alarm_trials + .5) / (noise_trials + 1)
    return float(norm.ppf(h) - norm.ppf(f)), float(-.5 * (norm.ppf(h) + norm.ppf(f))), h, f


def _false_alarm_times(path, frame):
    stem = os.path.basename(path).replace("_behavior.csv", "")
    directory = os.path.dirname(path)
    alarms = os.path.join(directory, stem + "_false_alarms.csv")
    if os.path.isfile(alarms):
        try:
            table = pd.read_csv(alarms)
        except pd.errors.EmptyDataError:
            return np.empty(0), False, "False-alarm file is empty without a header; d' unavailable"
        if not len(table.columns):
            return np.empty(0), False, "Missing false-alarm timestamp column"
        column = next((key for key in ("false_alarm_time_lsl", "press_time_lsl") if key in table), table.columns[0])
        times = pd.to_numeric(table[column], errors="coerce")
        if not np.isfinite(times).all():
            return np.empty(0), False, "Invalid false-alarm timestamps"
        return times.to_numpy(), True, "false-alarm log"
    presses = os.path.join(directory, stem + "_keypresses.csv")
    if os.path.isfile(presses) and "response_time_lsl" in frame:
        table = pd.read_csv(presses)
        column = next((key for key in ("press_time_lsl", "keypress_time_lsl") if key in table), None)
        if column:
            numeric = pd.to_numeric(table[column], errors="coerce")
            if not np.isfinite(numeric).all():
                return np.empty(0), False, "Invalid keypress timestamps; d' unavailable"
            times = numeric.to_list()
            hits = frame[frame.get("outcome", "").astype(str).str.lower().eq("hit")]
            responses = pd.to_numeric(hits["response_time_lsl"], errors="coerce")
            if not np.isfinite(responses).all():
                return np.empty(0), False, "Hit-response timestamps are missing; keypress-only d' unavailable"
            for time in responses:
                match = next((i for i, press in enumerate(times) if abs(press - time) < 1e-5), None)
                if match is None:
                    return np.empty(0), False, "Hit responses do not match keypress log; d' unavailable"
                times.pop(match)
            return np.asarray(times), True, "keypress log minus saved hit responses"
    return np.empty(0), False, "False-alarm/keypress log unavailable; d' not estimated"


def compute_mmn_behavior(path):
    frame = read_trials(path)
    if is_passive(path, frame):
        raise ValueError("Behavioral sensitivity is not applicable to passive MMN recordings.")
    if "outcome" not in frame:
        raise ValueError("Saved hit/miss outcomes are unavailable.")
    outcomes = frame["outcome"].astype(str).str.lower()
    frame["outcome"] = outcomes
    frame["false_alarm_trial"] = False
    start, stop = map(float, mmn_settings(os.path.dirname(path))["response_window"])
    times, fa_available, fa_source = _false_alarm_times(path, frame)
    onsets = frame["actual_onset_lsl"].to_numpy()
    assignments = []
    for time in times:
        index = int(np.searchsorted(onsets, time - start, side="right") - 1)
        eligible = (index >= 0 and time <= onsets[index] + stop
                    and not frame.loc[index, "is_habituation"] and not frame.loc[index, "is_deviant"])
        if eligible:
            frame.loc[index, "false_alarm_trial"] = True
            assignments.append(index)
        else:
            assignments.append(-1)
    assignments = np.asarray(assignments, dtype=int)
    eligible = ~frame["is_habituation"]
    conditions = ["all_deviants", *sorted(frame.loc[eligible & frame["is_deviant"], "stim_type"].unique())]
    rows = []
    for scope, block_id, mask in [("overall", "all", eligible), *[
        ("block", block, eligible & frame["block_idx"].eq(block)) for block in frame["block_idx"].unique()
    ]]:
        block = frame.loc[mask]
        standards = block[~block["is_deviant"]]
        for condition in conditions:
            deviants = block[block["is_deviant"] & (True if condition == "all_deviants" else block["stim_type"].eq(condition))]
            scored = deviants[deviants["outcome"].isin({"hit", "miss"})]
            hits = scored[scored["outcome"].eq("hit")]
            rts = pd.to_numeric(hits.get("rt_sec", pd.Series(dtype=float)), errors="coerce").dropna() * 1000
            n_false = int(standards["false_alarm_trial"].sum())
            # An unfinished/unscored deviant is not silently converted to a miss.
            complete = len(scored) == len(deviants)
            dprime, bias, corrected_h, corrected_f = signal_detection(len(hits), len(scored), n_false, len(standards)) if fa_available and complete else (np.nan,) * 4
            if scope == "overall":
                n_presses, unassigned = len(times), int(np.sum(assignments < 0))
            else:
                low = float(frame.loc[frame["block_idx"].eq(block_id), "actual_onset_lsl"].min())
                high = float(frame.loc[frame["block_idx"].eq(block_id), "actual_onset_lsl"].max()) + stop
                in_block = (times >= low) & (times <= high)
                n_presses, unassigned = int(in_block.sum()), int(np.sum(in_block & (assignments < 0)))
            rows.append({
                "scope": scope, "block_idx": block_id, "condition": condition,
                "block_source": str(frame["block_source"].iloc[0]),
                "deviant_trials": len(deviants), "scored_deviant_trials": len(scored),
                "hits": len(hits), "misses": len(scored) - len(hits),
                "hit_rate": len(hits) / len(scored) if len(scored) else np.nan,
                "mean_hit_rt_ms": rts.mean() if len(rts) else np.nan,
                "median_hit_rt_ms": rts.median() if len(rts) else np.nan,
                "sd_hit_rt_ms": rts.std(ddof=1) if len(rts) > 1 else np.nan,
                "standard_trials": len(standards), "false_alarm_trials": n_false if fa_available else np.nan,
                "false_alarm_rate": n_false / len(standards) if fa_available and len(standards) else np.nan,
                "false_alarm_presses": n_presses if fa_available else np.nan,
                "unassigned_false_alarm_presses": unassigned if fa_available else np.nan,
                "extra_presses_on_standard_trials": n_presses - unassigned - n_false if fa_available else np.nan,
                "d_prime": dprime, "criterion_c": bias,
                "corrected_hit_rate": corrected_h, "corrected_false_alarm_rate": corrected_f,
                "false_alarm_source": fa_source, "dprime_valid": np.isfinite(dprime),
                "response_window_start_sec": start, "response_window_end_sec": stop,
                "small_sample_warning": len(scored) < 20 or len(standards) < 20,
            })
    return pd.DataFrame(rows)


def analyze_mmn_behavior(source_path, output_dir, run_token, _unused=0, *, database_dir=None):
    table = compute_mmn_behavior(source_path)
    os.makedirs(output_dir, exist_ok=True)
    # Folder-derived identity is still available when only the behavior CSV was shared.
    database_dir = database_dir or str(Path(source_path).resolve().parents[4])
    metadata = parse_recording_metadata(source_path, database_dir, inspect_latency=False)
    prefix = os.path.join(output_dir, run_token + "_mmn_behavior")
    export = table.assign(**metadata)
    contextualize_metric_columns(export, metadata, identifier_columns=("scope",)).to_csv(prefix + ".csv", index=False)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    conditions = table["condition"].unique()
    blocks = table[table["scope"].eq("block")]["block_idx"].unique()
    labels = ["Overall", *[f"Block {value:g}" for value in blocks]]
    for index, condition in enumerate(conditions):
        values = table[table["condition"].eq(condition)]
        for axis, measure in zip(axes, ("hit_rate", "mean_hit_rt_ms", "d_prime")):
            color = plt.get_cmap("tab10")(index % 10)
            axis.scatter([0], values[measure].iloc[:1], color=color)
            axis.plot(np.arange(1, len(values)), values[measure].iloc[1:], "o-", label=condition, color=color)
    axes[0].set(ylim=(-.03, 1.03), ylabel="Hit rate")
    axes[1].set_ylabel("Mean hit RT (ms)")
    axes[2].set_ylabel("d' (log-linear)")
    if not table["dprime_valid"].any():
        axes[2].text(.5, .6, "d' unavailable: see false-alarm/scoring audit in CSV",
                     transform=axes[2].transAxes, ha="center")
    axes[2].axhline(0, color="black", lw=.7)
    axes[2].set_xticks(np.arange(len(labels)), labels, rotation=35 if len(labels) > 8 else 0)
    for axis in axes:
        axis.axvline(.5, color="gray", ls=":")
        axis.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, ncol=3)
    fig.suptitle("Active MMN behavior | " + run_token)
    fig.tight_layout()
    svg = save_analysis_figure(fig, prefix + ".png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"source_path": source_path, "figure_path": prefix + ".png", "figure_svg_path": svg,
            "metrics_path": prefix + ".csv", "blocks": len(blocks),
            "summary_metrics": table_summary_metrics(table, dimensions=("scope", "block_idx", "condition"))}
