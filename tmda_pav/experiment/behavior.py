# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Score MMN responses and summarize performance over blocks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def classify_responses(
    press_times: list[float],
    trials: pd.DataFrame,
    response_window: tuple[float, float],
) -> tuple[pd.DataFrame, list[float]]:
    """Assign the first in-window press to each deviant; all others are false alarms."""
    scored = trials.copy()
    scored["responded"] = False
    scored["response_time_lsl"] = np.nan
    scored["rt_sec"] = np.nan
    scored["outcome"] = np.where(scored["is_deviant"], "miss", "NA")
    sorted_presses = sorted(press_times)
    used = [False] * len(sorted_presses)
    for trial_index in scored.index[scored["is_deviant"]]:
        onset = scored.loc[trial_index, "actual_onset_lsl"]
        start, stop = onset + response_window[0], onset + response_window[1]
        for press_index, press_time in enumerate(sorted_presses):
            if not used[press_index] and start <= press_time <= stop:
                scored.loc[trial_index, "responded"] = True
                scored.loc[trial_index, "response_time_lsl"] = press_time
                scored.loc[trial_index, "rt_sec"] = press_time - onset
                scored.loc[trial_index, "outcome"] = "hit"
                used[press_index] = True
                break
    false_alarms = [time for index, time in enumerate(sorted_presses) if not used[index]]
    return scored, false_alarms


def summarize_blocks(
    trials: pd.DataFrame,
    false_alarms: list[float],
    start_time: float,
    duration_sec: float,
    block_sec: float,
    stimulus_onset_interval_sec: float,
) -> pd.DataFrame:
    """Compute hit rate, false alarms, and mean response time by recorded block."""
    if "block_idx" in trials.columns and trials["block_idx"].notna().any():
        block_numbers = sorted(int(value) for value in trials["block_idx"].dropna().unique())
        intervals = []
        for block_number in block_numbers:
            block = trials[trials["block_idx"] == block_number]
            if not block.empty:
                intervals.append((
                    block_number - 1,
                    float(block["actual_onset_lsl"].min()),
                    float(block["actual_onset_lsl"].max()) + stimulus_onset_interval_sec,
                ))
    else:
        edges = np.arange(0.0, duration_sec + block_sec, block_sec)
        intervals = [
            (index, start_time + edges[index], start_time + edges[index + 1])
            for index in range(len(edges) - 1)
        ]

    rows = []
    for index, low, high in intervals:
        if "block_idx" in trials.columns and trials["block_idx"].notna().any():
            block_trials = trials[trials["block_idx"] == index + 1]
        else:
            block_trials = trials[
                (trials["actual_onset_lsl"] >= low)
                & (trials["actual_onset_lsl"] < high)
            ]
        deviants = block_trials[block_trials["is_deviant"]]
        hits = int((deviants["outcome"] == "hit").sum())
        hit_rts = deviants.loc[deviants["outcome"] == "hit", "rt_sec"]
        rows.append({
            "subblock_idx": index,
            "t_start_sec": index * block_sec,
            "t_end_sec": (index + 1) * block_sec,
            "n_deviants": len(deviants),
            "n_hits": hits,
            "hit_rate": hits / len(deviants) if len(deviants) else np.nan,
            "n_false_alarms": sum(1 for time in false_alarms if low <= time < high),
            "mean_rt_sec": float(hit_rts.mean()) if hits else np.nan,
        })
    return pd.DataFrame(rows)

