# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""
MNE MMN & Resting-State Analysis
================================
pip install mne python-picard numpy pandas matplotlib scipy

Usage
-----
  python mne_analysis.py                          # latest oddball FIF in DEFAULT_DIR
  python mne_analysis.py path/to/file_raw.fif     # specific oddball FIF
  python mne_analysis.py --rest path/to/file.fif  # resting-state theta/alpha analysis
  python mne_analysis.py --all                    # all oddball FIFs under the database
  python mne_analysis.py --all --rest             # all rest FIFs under the database

What it does (oddball mode)
---------------------------
  1. Load raw FIF (auto-picks latest if no path given)
  2. Create EOG_DIFF = EOG1 - EOG2 if both EOG channels exist
  3. Bandpass filter: 1-25 Hz
  4. Use Picard ICA to remove EOG-linked components when detected
  5. Find events from annotations, falling back to STI 014
  5. Map STI codes -> condition labels
  6. Epoch: -200 ms to +600 ms relative to stimulus onset
  7. Linear detrend each trial, then baseline-correct from -200 ms to 0 ms
  8. Artifact rejection using EEG and derived EOG peak-to-peak thresholds
  9. Average per condition (STANDARD, STANDARD_PRE, DEV5, DEV10, DEV15)
 10. Compute MMN difference waves:
       Each deviant minus all retained STANDARD and STANDARD_PRE trials
       (habituation standards excluded)
 11. Isolate MMN difference waves at mean(Fz, Cz, FC1, FC2)
 12. Compare standard and deviant Morlet time-frequency power over that cluster
 13. Save PNG figures and CSV tables into project-level output/

What it does (resting-state mode, --rest flag)
-----------------------------------------------
  1. Load FIF, pick EEG, filter 1-70 Hz, and notch 60 Hz line noise
  2. Split into 4 s windows (50% overlap) and reject windows above 500 µV
  3. Compute Welch PSD from retained windows
  4. Integrate delta, theta, alpha, beta, and gamma at Fz, Cz, and Pz
  5. Compute ratio: Fz theta / Pz alpha
  6. Track band RMS in 1 s windows (1 s steps), with a regional power ratio
  7. Save PNG/SVG figures and CSV tables into project-level output/

Electrode layout (Portiloop FatigueMMN montage)
------------------------------------------------
  TP10  Fz  Cz  FC1  FC2  Pz  |  EOG1  EOG2
  Hardware Ref=TP9 (left mastoid)  Bias Out=left earlobe
"""

import os
import re
import glob
import fnmatch
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from mne.time_frequency import tfr_array_morlet
from tmda_pav.analysis.figures import save_analysis_figure
from tmda_pav.analysis.erp_metrics import MMN_WINDOW, P3_WINDOW, mmn_p3_metrics, window_curve
from tmda_pav.analysis.mmn_group import save_pre_post_mmn
from tmda_pav.analysis.recording_metadata import parse_recording_metadata
from tmda_pav.analysis.rest_timecourse import compute_rest_timecourse, save_rest_timecourse
from tmda_pav.analysis.mmn_trials import mmn_event_spec
from tmda_pav.analysis.mmn_reference import STANDARD_NAMES, STANDARD_REFERENCE, REFERENCE_METHOD
from tmda_pav.analysis.mmn_stability import save_mmn_stability
from tmda_pav.analysis.mmn_epochs import make_mmn_epochs
from tmda_pav.analysis.spectral_components import save_spectral_components
from tmda_pav.analysis.recordings import discover_paths, is_rest_recording
from tmda_pav.analysis.runs import AnalysisRun, table_summary_metrics
from tmda_pav.analysis.tables import (
    contextualize_metric_columns,
    recording_column_prefix,
    safe_column_token,
)
from tmda_pav.analysis.mne_io import (
    correct_legacy_timebase,
    find_events_from_raw,
    timestamp_derived_sfreq,
)
from tmda_pav.config.database import requested_database_dir
from tmda_pav.config.montage import HARDWARE_REFERENCE

mne.set_log_level("WARNING")

# =============================================================================
# Settings
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_DIR = requested_database_dir(script_dir=SCRIPT_DIR)
DEFAULT_DIR = PROTOCOL_DIR
OUTPUT_DIR   = os.path.join(SCRIPT_DIR, "output")
SEARCH_DIR   = PROTOCOL_DIR

EPOCH_TMIN   = -0.200          # s before stimulus onset
EPOCH_TMAX   =  0.600          # s after stimulus onset
BASELINE     = (-0.200, 0.000) # baseline window (s)
REJECT_UV    = 100.0           # post-baseline peak-to-peak rejection threshold (µV)
EOG_REJECT_UV = 500.0          # derived-EOG peak-to-peak rejection threshold (µV)
L_FREQ       = 1.0             # high-pass corner (Hz)
H_FREQ       = 25.0            # low-pass corner (Hz)
MMN_CLUSTER  = ("Fz", "Cz", "FC1", "FC2")
TFR_FMIN     = 4.0
TFR_FMAX     = 25.0
TFR_FSTEP    = 1.0
TFR_DECIM    = 2
TFR_BATCH_SIZE = 32


# STI codes -- must match the recording script
EVENT_ID = {
    "STANDARD":      1,
    "STANDARD_PRE":  2,
    "DEV5":          4,
    "DEV10":         8,
    "DEV15":        16,
    "HIT":          32,
    "FALSE_ALARM":  64,
    "HABITUATION_STANDARD": 128,
}
# Conditions to average for the MMN analysis
EPOCH_CONDITIONS = ["STANDARD", "STANDARD_PRE", "DEV5", "DEV10", "DEV15"]
# Difference waves to compute
DIFF_WAVES = [
    ("DEV5 - all standards",  "DEV5",  STANDARD_REFERENCE),
    ("DEV10 - all standards", "DEV10", STANDARD_REFERENCE),
    ("DEV15 - all standards", "DEV15", STANDARD_REFERENCE),
]

# Resting-state frequency bands
REST_BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 55),
}
REST_CHANNELS = ("Fz", "Cz", "Pz")
REST_L_FREQ = 1.0
REST_H_FREQ = 70.0
REST_NOTCH_HZ = 60.0
REST_WINDOW_SEC = 4.0
REST_WINDOW_OVERLAP_SEC = 2.0
REST_REJECT_UV = 500.0
REST_COMPARISON_SUFFIXES = ("pre", "post")
REST_RATIO_NUMERATOR = ("Fz", "theta")
REST_RATIO_DENOMINATOR = ("Pz", "alpha")
REST_TIMECOURSE_WINDOW_SEC = 1.0
REST_TIMECOURSE_STEP_SEC = 1.0
REST_TIMECOURSE_FRONTAL_BAND = "theta"
REST_TIMECOURSE_POSTERIOR_BAND = "alpha"
REST_TIMECOURSE_ALLOW_PARIETAL_PROXY = True
MIN_ICA_DURATION_SEC = 30.0
MIN_REST_RATIO_DURATION_SEC = 30.0


# =============================================================================
# Helpers
# =============================================================================

def find_latest_fif(directory: str, pattern: str = "*_raw.fif") -> str:
    candidates = [path for path in discover_paths("mmn", PROTOCOL_DIR, search_dir=directory)
                  if fnmatch.fnmatchcase(os.path.basename(path), pattern)]
    if not candidates:
        raise FileNotFoundError(f"No matching FIF files found in {directory}")
    return max(candidates, key=os.path.getmtime)


def find_all_fifs(rest: bool = False, search_dir: str | None = None) -> list[str]:
    return discover_paths("rest" if rest else "mmn", PROTOCOL_DIR, search_dir=search_dir or SEARCH_DIR)


def run_label_from_path(fif_path: str) -> str:
    base = os.path.splitext(os.path.basename(fif_path))[0].replace("_raw", "")
    return base


def parse_protocol_metadata(fif_path: str) -> dict:
    return parse_recording_metadata(fif_path, PROTOCOL_DIR)


def extract_mmn_behavior_metrics(fif_path: str, events: np.ndarray) -> dict:
    """Summarize MMN behavior, preferring the trial-level behavioral CSV."""
    run_directory = os.path.dirname(fif_path)
    behavior_path = os.path.join(run_directory, "oddball_behavior.csv")
    false_alarm_path = os.path.join(run_directory, "oddball_false_alarms.csv")
    event_counts = {
        event_name: int(np.sum(events[:, 2] == event_code))
        for event_name, event_code in EVENT_ID.items()
    }
    metrics = {
        "behavior_file_available": os.path.isfile(behavior_path),
        **{
            f"event_{safe_column_token(event_name)}_count": count
            for event_name, count in event_counts.items()
        },
    }

    if not os.path.isfile(behavior_path):
        deviant_count = sum(event_counts[name] for name in ("DEV5", "DEV10", "DEV15"))
        hit_count = event_counts["HIT"]
        metrics.update({
            "task_trials": event_counts["STANDARD"] + event_counts["STANDARD_PRE"] + deviant_count,
            "deviant_trials": deviant_count,
            "hits": hit_count,
            "misses": max(0, deviant_count - hit_count),
            "false_alarms": event_counts["FALSE_ALARM"],
            "hit_rate": hit_count / deviant_count if deviant_count else np.nan,
            "miss_rate": (deviant_count - hit_count) / deviant_count if deviant_count else np.nan,
            "mean_hit_rt_ms": np.nan,
            "median_hit_rt_ms": np.nan,
            "sd_hit_rt_ms": np.nan,
        })
        return metrics

    behavior = pd.read_csv(behavior_path)
    trials = behavior[behavior["stim_type"].astype(str).str.upper() != "SUMMARY"].copy()
    is_habituation = pd.to_numeric(
        trials.get("is_habituation", pd.Series(0, index=trials.index)), errors="coerce"
    ).fillna(0).astype(bool)
    task_trials = trials.loc[~is_habituation].copy()
    is_deviant = pd.to_numeric(
        task_trials.get("is_deviant", pd.Series(0, index=task_trials.index)), errors="coerce"
    ).fillna(0).astype(bool)
    deviants = task_trials.loc[is_deviant].copy()
    outcomes = deviants["outcome"].astype(str).str.lower()
    hit_mask = outcomes.eq("hit")
    miss_mask = outcomes.eq("miss")
    hit_rts_ms = pd.to_numeric(deviants.loc[hit_mask, "rt_sec"], errors="coerce").dropna() * 1000.0

    if os.path.isfile(false_alarm_path):
        false_alarm_count = len(pd.read_csv(false_alarm_path))
    else:
        false_alarm_count = event_counts["FALSE_ALARM"]

    hit_count = int(hit_mask.sum())
    miss_count = int(miss_mask.sum())
    deviant_count = len(deviants)
    duration_min = np.nan
    onset = pd.to_numeric(task_trials.get("actual_onset_lsl"), errors="coerce").dropna()
    if len(onset) >= 2 and onset.iloc[-1] > onset.iloc[0]:
        duration_min = float((onset.iloc[-1] - onset.iloc[0]) / 60.0)

    metrics.update({
        "total_recorded_trials": len(trials),
        "habituation_trials": int(is_habituation.sum()),
        "task_trials": len(task_trials),
        "standard_trials": int((~is_deviant).sum()),
        "deviant_trials": deviant_count,
        "hits": hit_count,
        "misses": miss_count,
        "false_alarms": false_alarm_count,
        "total_keypresses": hit_count + false_alarm_count,
        "hit_rate": hit_count / deviant_count if deviant_count else np.nan,
        "miss_rate": miss_count / deviant_count if deviant_count else np.nan,
        "false_alarms_per_min": (
            false_alarm_count / duration_min if np.isfinite(duration_min) and duration_min > 0 else np.nan
        ),
        "mean_hit_rt_ms": float(hit_rts_ms.mean()) if len(hit_rts_ms) else np.nan,
        "median_hit_rt_ms": float(hit_rts_ms.median()) if len(hit_rts_ms) else np.nan,
        "sd_hit_rt_ms": float(hit_rts_ms.std(ddof=1)) if len(hit_rts_ms) > 1 else np.nan,
    })

    stim_type = deviants["stim_type"].astype(str).str.lower()
    for condition in ("dev5", "dev10", "dev15"):
        condition_trials = deviants.loc[stim_type.eq(condition)]
        condition_outcomes = condition_trials["outcome"].astype(str).str.lower()
        condition_hits = int(condition_outcomes.eq("hit").sum())
        condition_misses = int(condition_outcomes.eq("miss").sum())
        condition_rts = pd.to_numeric(
            condition_trials.loc[condition_outcomes.eq("hit"), "rt_sec"], errors="coerce"
        ).dropna() * 1000.0
        condition_total = len(condition_trials)
        metrics.update({
            f"{condition}_trials": condition_total,
            f"{condition}_hits": condition_hits,
            f"{condition}_misses": condition_misses,
            f"{condition}_hit_rate": (
                condition_hits / condition_total if condition_total else np.nan
            ),
            f"{condition}_mean_hit_rt_ms": (
                float(condition_rts.mean()) if len(condition_rts) else np.nan
            ),
        })
    return metrics


def extract_mmn_behavior_by_block(fif_path: str) -> pd.DataFrame:
    """Return trial and response measures for each recorded MMN block."""
    run_directory = os.path.dirname(fif_path)
    behavior_path = os.path.join(run_directory, "oddball_behavior.csv")
    false_alarm_path = os.path.join(run_directory, "oddball_false_alarms.csv")
    if not os.path.isfile(behavior_path):
        return pd.DataFrame()

    behavior = pd.read_csv(behavior_path)
    trials = behavior[behavior["stim_type"].astype(str).str.upper() != "SUMMARY"].copy()
    if trials.empty:
        return pd.DataFrame()
    trials["actual_onset_lsl"] = pd.to_numeric(trials["actual_onset_lsl"], errors="coerce")
    trials = trials.dropna(subset=["actual_onset_lsl"])
    block_values = pd.to_numeric(
        trials.get("block_idx", pd.Series(np.nan, index=trials.index)),
        errors="coerce",
    )
    if block_values.notna().any():
        trials["block_idx"] = block_values
    else:
        first_onset = float(trials["actual_onset_lsl"].min())
        trials["block_idx"] = (
            (trials["actual_onset_lsl"] - first_onset) // 180.0 + 1
        )
    trials = trials.dropna(subset=["block_idx"])
    trials["block_idx"] = trials["block_idx"].astype(int)

    false_alarm_times = np.empty(0, dtype=float)
    if os.path.isfile(false_alarm_path):
        false_alarm_table = pd.read_csv(false_alarm_path)
        if len(false_alarm_table.columns):
            false_alarm_times = pd.to_numeric(
                false_alarm_table.iloc[:, 0], errors="coerce"
            ).dropna().to_numpy(dtype=float)

    block_starts = trials.groupby("block_idx")["actual_onset_lsl"].min().sort_index()
    block_indices = list(block_starts.index)
    rows = []
    for position, block_idx in enumerate(block_indices):
        block = trials[trials["block_idx"] == block_idx].copy()
        is_habituation = pd.to_numeric(
            block.get("is_habituation", pd.Series(0, index=block.index)), errors="coerce"
        ).fillna(0).astype(bool)
        task = block.loc[~is_habituation].copy()
        is_deviant = pd.to_numeric(
            task.get("is_deviant", pd.Series(0, index=task.index)), errors="coerce"
        ).fillna(0).astype(bool)
        deviants = task.loc[is_deviant].copy()
        outcomes = deviants.get("outcome", pd.Series("", index=deviants.index)).astype(str).str.lower()
        hits = outcomes.eq("hit")
        hit_rts_ms = pd.to_numeric(
            deviants.loc[hits, "rt_sec"], errors="coerce"
        ).dropna() * 1000.0

        start = float(block_starts.loc[block_idx])
        if position + 1 < len(block_indices):
            end = float(block_starts.loc[block_indices[position + 1]])
        else:
            onset_differences = np.diff(np.sort(block["actual_onset_lsl"].to_numpy(dtype=float)))
            tail = float(np.nanmedian(onset_differences)) if len(onset_differences) else 1.0
            end = float(block["actual_onset_lsl"].max()) + max(1.0, tail)
        n_false_alarms = int(np.sum((false_alarm_times >= start) & (false_alarm_times < end)))
        duration_min = max((end - start) / 60.0, np.finfo(float).eps)
        row = {
            "block_idx": int(block_idx),
            "segment": str(block.get("segment", pd.Series(["initial"])).iloc[0]),
            "recorded_trials": len(block),
            "habituation_trials": int(is_habituation.sum()),
            "task_trials": len(task),
            "standard_trials": int((~is_deviant).sum()),
            "deviant_trials": len(deviants),
            "hits": int(hits.sum()),
            "misses": int(outcomes.eq("miss").sum()),
            "hit_rate": float(hits.mean()) if len(deviants) else np.nan,
            "mean_hit_rt_ms": float(hit_rts_ms.mean()) if len(hit_rts_ms) else np.nan,
            "median_hit_rt_ms": float(hit_rts_ms.median()) if len(hit_rts_ms) else np.nan,
            "false_alarms": n_false_alarms,
            "false_alarms_per_min": n_false_alarms / duration_min,
            "duration_min": duration_min,
        }
        stim_types = deviants["stim_type"].astype(str).str.lower()
        for condition in ("dev5", "dev10", "dev15"):
            condition_trials = deviants.loc[stim_types.eq(condition)]
            condition_outcomes = condition_trials.get(
                "outcome", pd.Series("", index=condition_trials.index)
            ).astype(str).str.lower()
            condition_hits = condition_outcomes.eq("hit")
            condition_rts = pd.to_numeric(
                condition_trials.loc[condition_hits, "rt_sec"], errors="coerce"
            ).dropna() * 1000.0
            row[f"{condition}_trials"] = len(condition_trials)
            row[f"{condition}_hit_rate"] = (
                float(condition_hits.mean()) if len(condition_trials) else np.nan
            )
            row[f"{condition}_mean_hit_rt_ms"] = (
                float(condition_rts.mean()) if len(condition_rts) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def save_mmn_behavior_by_block(fif_path: str, block_metrics: pd.DataFrame) -> tuple[str, str]:
    """Save a per-block behavior table and a compact three-panel figure."""
    out_prefix = make_output_prefix(fif_path, "mmn")
    out_csv = f"{out_prefix}_behavior_by_block.csv"
    out_png = f"{out_prefix}_behavior_by_block.png"
    metadata = parse_protocol_metadata(fif_path)
    block_export = block_metrics.assign(**{
        key: metadata[key]
        for key in ("environment", "subject", "session", "suffix", "run_dir")
    })
    contextualize_metric_columns(block_export, metadata).to_csv(out_csv, index=False)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    if block_metrics.empty:
        for axis in axes:
            axis.axis("off")
        axes[1].text(
            0.5, 0.5, "Per-block behavioral data unavailable",
            ha="center", va="center", fontsize=13,
        )
    else:
        x = np.arange(len(block_metrics))
        rate_specs = [
            ("hit_rate", "Overall", "black"),
            ("dev5_hit_rate", "5 ms", "goldenrod"),
            ("dev10_hit_rate", "10 ms", "darkorange"),
            ("dev15_hit_rate", "15 ms", "firebrick"),
        ]
        for column, label, color in rate_specs:
            axes[0].plot(x, block_metrics[column], marker="o", lw=1.8, label=label, color=color)
        axes[0].set_ylabel("Hit rate")
        axes[0].set_ylim(0, 1.05)
        axes[0].legend(ncol=4, fontsize=8)

        rt_specs = [
            ("mean_hit_rt_ms", "Overall", "black"),
            ("dev5_mean_hit_rt_ms", "5 ms", "goldenrod"),
            ("dev10_mean_hit_rt_ms", "10 ms", "darkorange"),
            ("dev15_mean_hit_rt_ms", "15 ms", "firebrick"),
        ]
        for column, label, color in rt_specs:
            axes[1].plot(x, block_metrics[column], marker="o", lw=1.8, label=label, color=color)
        axes[1].set_ylabel("Mean hit RT (ms)")

        axes[2].bar(x, block_metrics["false_alarms"], color="slategray", alpha=0.85)
        axes[2].set_ylabel("False alarms")
        axes[2].set_xlabel("Recorded MMN block")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels([f"Block {int(value)}" for value in block_metrics["block_idx"]])
        for axis in axes:
            axis.grid(True, axis="y", ls="--", alpha=0.3)
        fig.suptitle(f"Behavior by Block | {run_label_from_path(fif_path)}")
    fig.tight_layout()
    save_analysis_figure(fig, out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_csv


def make_output_prefix(fif_path: str, mode: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = run_label_from_path(fif_path)
    environment = parse_protocol_metadata(fif_path).get("environment", "unknown")
    environment_token = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(environment)
    ) or "unknown"
    return os.path.join(OUTPUT_DIR, f"{environment_token}_{base}_{mode}")


def save_raw_qc_plot(fif_path: str) -> tuple[str, str]:
    """Save a filtered whole-recording overview with stacked EEG/EOG traces."""
    raw = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)
    raw = correct_legacy_timebase(raw, fif_path)
    raw, eog_ch = add_derived_eog(raw)
    picks = list(mne.pick_types(raw.info, eeg=True, eog=True, stim=False))
    if not picks:
        raise ValueError(f"No EEG/EOG channels available for raw QC plot in {fif_path}")

    raw.filter(L_FREQ, H_FREQ, picks=picks, fir_window="hamming", verbose=False)
    raw_data = raw.get_data(picks=picks) * 1e6
    ch_names = [raw.ch_names[pick] for pick in picks]
    times = raw.times
    max_points = 25000
    step = max(1, int(np.ceil(raw_data.shape[1] / max_points)))
    data = raw_data[:, ::step]
    t = times[::step]

    robust_ptp = np.nanpercentile(data, 99, axis=1) - np.nanpercentile(data, 1, axis=1)
    spacing = max(100.0, float(np.nanpercentile(robust_ptp, 75) * 1.4))
    offsets = np.arange(len(ch_names))[::-1] * spacing

    fig_h = max(6, 0.8 * len(ch_names) + 2)
    fig, ax = plt.subplots(figsize=(16, fig_h))
    for idx, (name, y0) in enumerate(zip(ch_names, offsets)):
        ax.plot(t, data[idx] + y0, lw=0.45, color="black")
        ax.text(t[0], y0, f" {name}", va="center", ha="left", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))

    scale_uv = 100.0
    x_scale = t[-1] + 0.01 * (t[-1] - t[0])
    y_scale = offsets[-1]
    ax.plot([x_scale, x_scale], [y_scale, y_scale + scale_uv], color="crimson", lw=2)
    ax.text(x_scale, y_scale + scale_uv / 2, f" {scale_uv:.0f} µV", va="center", color="crimson")
    ax.set_xlim(t[0], t[-1] + 0.08 * (t[-1] - t[0]))
    ax.set_ylim(offsets[-1] - spacing, offsets[0] + spacing)
    ax.set_xlabel("Time (s)")
    ax.set_yticks([])
    ax.set_title(
        f"Filtered recording overview ({L_FREQ:g}-{H_FREQ:g} Hz) "
        f"[{run_label_from_path(fif_path)}]"
    )
    ax.grid(True, axis="x", ls="--", alpha=0.25)
    fig.tight_layout()

    out_prefix = make_output_prefix(fif_path, "raw_qc")
    out_png = f"{out_prefix}_whole_recording.png"
    out_csv = f"{out_prefix}_channel_ptp.csv"
    save_analysis_figure(fig, out_png, dpi=200, bbox_inches="tight")
    metadata = parse_protocol_metadata(fif_path)
    qc_row = {
        **metadata,
        "filter_highpass_hz": L_FREQ,
        "filter_lowpass_hz": H_FREQ,
    }
    absolute_max = np.nanmax(np.abs(raw_data), axis=1)
    for channel, channel_ptp, channel_max in zip(ch_names, robust_ptp, absolute_max):
        token = safe_column_token(channel)
        qc_row[f"{token}__robust_ptp_uV_p01_p99"] = float(channel_ptp)
        qc_row[f"{token}__absolute_max_uV"] = float(channel_max)
    contextualize_metric_columns(pd.DataFrame([qc_row]), metadata).to_csv(out_csv, index=False)
    plt.close(fig)
    return out_png, out_csv


def apply_standard_montage(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    try:
        mon = mne.channels.make_standard_montage("standard_1020")
        raw.set_montage(mon, on_missing="ignore", verbose=False)
    except Exception:
        pass
    return raw


def add_derived_eog(raw: mne.io.BaseRaw) -> tuple[mne.io.BaseRaw, str | None]:
    """Add EOG_DIFF = EOG1 - EOG2 when both source channels exist."""
    if "EOG_DIFF" in raw.ch_names:
        return raw, "EOG_DIFF"
    if "EOG1" not in raw.ch_names or "EOG2" not in raw.ch_names:
        print("[WARNING] EOG1/EOG2 not found; skipping derived EOG channel.")
        return raw, None

    eog_data = raw.get_data(picks=["EOG1"]) - raw.get_data(picks=["EOG2"])
    eog_info = mne.create_info(["EOG_DIFF"], raw.info["sfreq"], ["eog"])
    eog_raw = mne.io.RawArray(eog_data, eog_info, verbose=False)
    raw = raw.copy().add_channels([eog_raw], force_update_info=True)
    return raw, "EOG_DIFF"


def clean_eog_artifacts(
    raw: mne.io.BaseRaw,
    eog_ch: str | None,
) -> tuple[mne.io.BaseRaw, dict]:
    """Remove Picard ICA components that MNE identifies as EOG-linked."""
    cleanup = {
        "method": "none",
        "ica_method": None,
        "ica_excluded": [],
    }
    if eog_ch is None:
        return raw, cleanup

    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False)
    if len(eeg_picks) < 2:
        print("[WARNING] Ocular cleanup needs at least 2 EEG channels; skipping it.")
        return raw, cleanup
    duration_sec = raw.n_times / raw.info["sfreq"]
    if duration_sec < MIN_ICA_DURATION_SEC:
        print(f"[WARNING] Recording is only {duration_sec:.1f}s; skipping ocular cleanup.")
        return raw, cleanup

    n_components = min(len(eeg_picks), 6)
    ica_method = "picard"
    cleanup["ica_method"] = ica_method
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method=ica_method,
        random_state=97,
        max_iter="auto",
        verbose=False,
    )

    try:
        ica.fit(raw, picks=eeg_picks, verbose=False)
        eog_inds, eog_scores = ica.find_bads_eog(raw, ch_name=eog_ch, verbose=False)
    except Exception as exc:
        print(
            f"[WARNING] Picard ICA EOG detection failed ({exc}); continuing with "
            "epoch-level EEG/EOG rejection."
        )
        return raw, cleanup

    if eog_inds:
        ica.exclude = eog_inds
        cleaned = raw.copy()
        ica.apply(cleaned, verbose=False)
        scores_txt = ", ".join(
            f"{idx}:{eog_scores[idx]:.2f}" for idx in eog_inds if idx < len(eog_scores)
        )
        cleanup.update(method="ica", ica_excluded=list(eog_inds))
        print(f"ICA eye-artifact removal: excluded components {eog_inds} ({scores_txt}).")
        return cleaned, cleanup

    print(
        "Picard ICA eye-artifact removal: no EOG-linked components detected; "
        "continuing with epoch-level EEG/EOG rejection."
    )
    return raw, cleanup


def load_preprocessed_raw(
    fif_path: str,
    l_freq: float,
    h_freq: float,
    notch_freqs=(),
) -> tuple[mne.io.BaseRaw, mne.io.BaseRaw, str | None, dict]:
    raw = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)
    raw = correct_legacy_timebase(raw, fif_path)
    raw, eog_ch = add_derived_eog(raw)
    raw_events = raw.copy()
    raw = apply_standard_montage(raw)
    raw.filter(l_freq, h_freq, fir_window="hamming", verbose=False)
    filter_picks = list(mne.pick_types(raw.info, eeg=True, eog=True, stim=False))
    nyquist = float(raw.info["sfreq"]) / 2.0
    valid_notches = [
        float(frequency) for frequency in notch_freqs
        if 0 < float(frequency) < nyquist
    ]
    for frequency in valid_notches:
        raw.notch_filter(
            freqs=[frequency],
            picks=filter_picks,
            method="iir",
            verbose=False,
        )
    if valid_notches:
        print(f"Notch filter applied at {', '.join(f'{value:g}' for value in valid_notches)} Hz.")
    raw, eog_cleanup = clean_eog_artifacts(raw, eog_ch)
    return raw, raw_events, eog_ch, eog_cleanup


def average_epoch_time_frequency(
    epochs: mne.Epochs,
    conditions: list[str],
    cluster_channels: list[str],
):
    """Average Morlet power across selected epochs and cluster electrodes."""
    epoch_arrays = [
        epochs[condition].get_data(picks=cluster_channels)
        for condition in conditions
        if condition in epochs.event_id and len(epochs[condition]) > 0
    ]
    if not epoch_arrays:
        return None

    data = np.concatenate(epoch_arrays, axis=0)
    fs = float(epochs.info["sfreq"])
    frequencies = np.arange(TFR_FMIN, TFR_FMAX + TFR_FSTEP / 2.0, TFR_FSTEP)
    n_cycles = np.maximum(1.0, frequencies / 4.0)
    power_sum = None
    observation_count = 0
    for start in range(0, len(data), TFR_BATCH_SIZE):
        power = tfr_array_morlet(
            data[start:start + TFR_BATCH_SIZE],
            sfreq=fs,
            freqs=frequencies,
            n_cycles=n_cycles,
            zero_mean=True,
            use_fft=True,
            decim=TFR_DECIM,
            output="power",
            n_jobs=1,
            verbose=False,
        )
        batch_sum = power.sum(axis=(0, 1))
        power_sum = batch_sum if power_sum is None else power_sum + batch_sum
        observation_count += power.shape[0] * power.shape[1]
    mean_power = (power_sum / observation_count) * 1e12
    times = epochs.times[::TFR_DECIM]
    baseline_mask = (times >= BASELINE[0]) & (times <= BASELINE[1])
    baseline_power = mean_power[:, baseline_mask].mean(axis=1, keepdims=True)
    power_db = 10.0 * np.log10(
        np.maximum(mean_power, np.finfo(float).tiny)
        / np.maximum(baseline_power, np.finfo(float).tiny)
    )
    return {
        "frequencies_hz": frequencies,
        "times_sec": times,
        "power_db": power_db,
        "n_epochs": int(data.shape[0]),
    }


# =============================================================================
# Oddball / MMN analysis
# =============================================================================

def run_mmn_analysis(fif_path: str, show_plots: bool = True):
    print(f"\n{'='*60}")
    print(f"MMN analysis: {os.path.basename(fif_path)}")
    print(f"{'='*60}")

    raw_qc_png, raw_qc_csv = save_raw_qc_plot(fif_path)
    raw_clean, raw_events, eog_ch, eog_cleanup = load_preprocessed_raw(fif_path, L_FREQ, H_FREQ)
    event_id, epoch_conditions, diff_waves = mmn_event_spec(raw_events, fif_path, EVENT_ID)
    legacy_labels = {(deviant, standard): label for label, deviant, standard in DIFF_WAVES}
    diff_waves = [(legacy_labels.get((deviant, standard), label), deviant, standard)
                  for label, deviant, standard in diff_waves]
    events, event_source = find_events_from_raw(raw_events, event_id)

    # report event counts
    unique_ids, unique_counts = np.unique(events[:, 2], return_counts=True)
    code_to_name = {v: k for k, v in event_id.items()}
    print(f"\nEvent counts from {event_source}:")
    for uid, cnt in zip(unique_ids, unique_counts):
        label = code_to_name.get(int(uid), f"code_{uid}")
        print(f"  {label:<16s}  n={cnt}")
    behavior_metrics = extract_mmn_behavior_metrics(fif_path, events)
    behavior_by_block = extract_mmn_behavior_by_block(fif_path)
    behavior_by_block_png, behavior_by_block_csv = save_mmn_behavior_by_block(
        fif_path, behavior_by_block
    )
    behavior_metrics.update(table_summary_metrics(behavior_by_block, dimensions=("block_idx",)))
    print(
        "\nBehavior: "
        f"hits={behavior_metrics.get('hits', 0)}, "
        f"misses={behavior_metrics.get('misses', 0)}, "
        f"false alarms={behavior_metrics.get('false_alarms', 0)}, "
        f"hit rate={behavior_metrics.get('hit_rate', np.nan):.3f}"
    )
    print(f"Per-block behavior:\n  {behavior_by_block_png}\n  {behavior_by_block_csv}")

    # restrict event_id to conditions actually present in the file
    present_event_id = {k: v for k, v in event_id.items()
                        if v in unique_ids and k in epoch_conditions}
    if not present_event_id:
        print("[WARNING] No epoch conditions found in this file. "
              "Check that the STI channel was written correctly.")
        return

    # ── Epoch ────────────────────────────────────────────────────────────────
    epochs = make_mmn_epochs(raw_clean, events, present_event_id, eog_ch,
                              tmin=EPOCH_TMIN, tmax=EPOCH_TMAX, baseline=BASELINE,
                              reject_uv=REJECT_UV, eog_reject_uv=EOG_REJECT_UV)
    epochs_eeg = epochs.copy().pick_types(eeg=True, eog=False, stim=False)

    print(f"\nEpochs after rejection (EEG threshold {REJECT_UV} µV, EOG threshold {EOG_REJECT_UV} µV):")
    print(f"  EOG cleanup: {eog_cleanup}")
    for cond in present_event_id:
        n_total = sum(events[:, 2] == event_id[cond])
        n_kept  = len(epochs[cond])
        pct     = 100.0 * n_kept / n_total if n_total else 0
        print(f"  {cond:<16s}  kept {n_kept:3d}/{n_total:3d}  ({pct:.0f}%)")

    cluster_channels = [channel for channel in MMN_CLUSTER if channel in epochs_eeg.ch_names]
    missing_cluster_channels = [
        channel for channel in MMN_CLUSTER if channel not in epochs_eeg.ch_names
    ]
    if not cluster_channels:
        raise ValueError(
            f"None of the MMN cluster channels {MMN_CLUSTER} exist in {epochs_eeg.ch_names}."
        )
    if missing_cluster_channels:
        print(
            f"[WARNING] MMN cluster is missing {missing_cluster_channels}; "
            f"using {cluster_channels}."
        )
    cluster_signal_label = f"mean({','.join(cluster_channels)})"

    # ── Averages ─────────────────────────────────────────────────────────────
    evokeds = {}
    for cond in present_event_id:
        if len(epochs_eeg[cond]) > 0:
            evokeds[cond] = epochs_eeg[cond].average()

    # ── Difference waves ─────────────────────────────────────────────────────
    standard_names = [name for name in STANDARD_NAMES if name in epochs_eeg.event_id]
    standard_average = epochs_eeg[standard_names].average() if standard_names and len(epochs_eeg[standard_names]) else None
    diff_evokeds = {}
    for label, cond_a, cond_b in diff_waves:
        reference = standard_average if cond_b == STANDARD_REFERENCE else evokeds.get(cond_b)
        if cond_a in evokeds and reference is not None:
            diff_evokeds[label] = mne.combine_evoked(
                [evokeds[cond_a], reference], weights=[1, -1])
    pooled_inputs = [(diff_evokeds[label], len(epochs_eeg[deviant]))
                     for label, deviant, _ in diff_waves if label in diff_evokeds]
    if pooled_inputs:
        pooled_label = "All deviants pooled - all standards"
        waves, counts = zip(*pooled_inputs)
        diff_evokeds[pooled_label] = mne.combine_evoked(list(waves), weights=np.asarray(counts) / sum(counts))
        diff_waves.append((pooled_label, None, None))

    # Cluster waveforms used by the per-run and across-run difference plots.
    cluster_diff_waveforms = {}
    for label, _, _ in diff_waves:
        if label not in diff_evokeds:
            continue
        ev = diff_evokeds[label]
        cluster_idx = [ev.ch_names.index(channel) for channel in cluster_channels]
        waveform = ev.data[cluster_idx].mean(axis=0)
        cluster_diff_waveforms[label] = waveform

    # ── Wide amplitude/latency table: one recording/subject per row ──────────
    metadata = parse_protocol_metadata(fif_path)
    stability = save_mmn_stability(epochs_eeg, events, event_id, fif_path,
                                   make_output_prefix(fif_path, "mmn"), metadata, inference=True)
    if pooled_inputs:
        stability["summary_metrics"]["all_deviants_pooled__retained_deviant_epochs"] = sum(counts)
    summary_metrics = dict(stability["summary_metrics"])
    summary_metrics["MMN_difference_reference"] = REFERENCE_METHOD
    summary_metrics["MMN_reference_retained_standards"] = len(epochs_eeg[standard_names]) if standard_names else 0
    display_rows = []
    cluster_token = f"cluster_{'_'.join(cluster_channels)}"
    for response_name, evoked in {**evokeds, **diff_evokeds}.items():
        response_token = safe_column_token(response_name)
        channel_waveforms = {
            channel: evoked.data[evoked.ch_names.index(channel)]
            for channel in evoked.ch_names
        }
        channel_indices = [evoked.ch_names.index(channel) for channel in cluster_channels]
        channel_waveforms[cluster_token] = evoked.data[channel_indices].mean(axis=0)
        for signal_name, waveform in channel_waveforms.items():
            signal_token = safe_column_token(signal_name)
            component_metrics = mmn_p3_metrics(waveform, evoked.times)
            for measure, value in component_metrics.items():
                summary_metrics[f"{response_token}__{signal_token}__{measure}"] = value
            if signal_name == cluster_token:
                display_rows.append({
                    "response": response_name.strip(),
                    **{
                        key: value for key, value in component_metrics.items()
                        if "window_" not in key
                    },
                })
    for condition in present_event_id:
        summary_metrics[f"{safe_column_token(condition)}__retained_epochs"] = len(epochs[condition])
    summary_row = {**metadata, "fif_path": fif_path, **summary_metrics}
    summary_df = pd.DataFrame([summary_row])

    print(
        f"\nCluster amplitudes/latencies (MMN {int(MMN_WINDOW[0]*1000)}–"
        f"{int(MMN_WINDOW[1]*1000)} ms; P3 {int(P3_WINDOW[0]*1000)}–"
        f"{int(P3_WINDOW[1]*1000)} ms):"
    )
    print(pd.DataFrame(display_rows).set_index("response").round(2).to_string())

    # ── Standard-vs-deviant time-frequency power over the MMN cluster ───────
    standard_tfr = average_epoch_time_frequency(
        epochs_eeg,
        ["STANDARD", "STANDARD_PRE"],
        cluster_channels,
    )
    deviant_tfr = average_epoch_time_frequency(
        epochs_eeg,
        [name for name in epoch_conditions if name not in {"STANDARD", "STANDARD_PRE"}],
        cluster_channels,
    )
    if standard_tfr is None or deviant_tfr is None:
        print(
            "[WARNING] Standard/deviant time-frequency output is incomplete because one trial "
            "group has no retained epochs."
        )

    # ── Plots ─────────────────────────────────────────────────────────────────
    ch_names = epochs_eeg.ch_names
    times    = evokeds[next(iter(evokeds))].times * 1000  # ms

    # Colour map for conditions
    COND_COLORS = {
        "STANDARD":     "steelblue",
        "STANDARD_PRE": "royalblue",
        "DEV5":         "gold",
        "DEV10":        "darkorange",
        "DEV15":        "red",
    }
    DIFF_COLORS = [plt.get_cmap("tab10")(index % 10) for index in range(len(diff_waves))]
    for (label, condition, _), color in zip(diff_waves, DIFF_COLORS):
        COND_COLORS.setdefault(condition, color)

    # Figure 1: every EEG electrode, all response types.
    n_ch = len(ch_names)
    n_cols = 2 if n_ch > 1 else 1
    n_rows = int(np.ceil(n_ch / n_cols))
    fig_all, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.2 * n_rows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, ch in zip(axes, ch_names):
        for cond, ev in evokeds.items():
            idx = ev.ch_names.index(ch)
            ax.plot(times, ev.data[idx] * 1e6, lw=1.4,
                    color=COND_COLORS.get(cond, "gray"), label=cond)
        for (label, _, _), color in zip(diff_waves, DIFF_COLORS):
            if label not in diff_evokeds:
                continue
            ev = diff_evokeds[label]
            idx = ev.ch_names.index(ch)
            ax.plot(
                times,
                ev.data[idx] * 1e6,
                lw=1.5,
                ls="--",
                color=color,
                label=label.strip(),
            )
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.axhline(0, color="black", lw=0.5)
        ax.axvspan(*[t * 1000 for t in MMN_WINDOW], alpha=0.10, color="steelblue")
        ax.axvspan(*[t * 1000 for t in P3_WINDOW], alpha=0.10, color="salmon")
        ax.set_title(ch)
        ax.set_ylabel("µV")
        ax.grid(True, ls="--", alpha=0.3)
    for ax in axes[n_ch:]:
        ax.axis("off")
    axes[0].legend(fontsize=7, ncol=3)
    fig_all.suptitle(
        f"MMN ({MMN_WINDOW[0] * 1000:g}-{MMN_WINDOW[1] * 1000:g} ms) and "
        f"P3 ({P3_WINDOW[0] * 1000:g}-{P3_WINDOW[1] * 1000:g} ms) ERPs by Electrode"
    )
    fig_all.supxlabel("Time (ms)")
    fig_all.tight_layout()

    # Figure 2: MMN difference waves only.
    fig_diff, ax_diff = plt.subplots(figsize=(11, 6))
    for (label, _, _), color in zip(diff_waves, DIFF_COLORS):
        if label in diff_evokeds:
            ev = diff_evokeds[label]
            idx = [ev.ch_names.index(channel) for channel in cluster_channels]
            d_uV = ev.data[idx].mean(axis=0) * 1e6
            ax_diff.plot(
                times,
                d_uV,
                lw=2.0,
                color=color,
                label=f"{label.strip()} ({'/'.join(cluster_channels)})",
            )
            component_metrics = mmn_p3_metrics(d_uV * 1e-6, ev.times)
            for component, marker in (("MMN", "v"), ("P3", "^")):
                grid, area = window_curve(d_uV, ev.times, MMN_WINDOW if component == "MMN" else P3_WINDOW)
                ax_diff.fill_between(grid * 1000, 0, area, color=color, alpha=.09)
                ax_diff.plot(
                    component_metrics[f"{component}_peak_latency_ms"],
                    component_metrics[f"{component}_peak_uV"],
                    marker=marker, color=color, markersize=7, linestyle="none",
                )
            ax_diff.plot([component_metrics[f"{key}_peak_latency_ms"] for key in ("MMN", "P3")],
                         [component_metrics[f"{key}_peak_uV"] for key in ("MMN", "P3")],
                         color=color, ls=":", lw=1)
    ax_diff.axvline(0, color="black", lw=0.8, ls="--")
    ax_diff.axhline(0, color="black", lw=0.5)
    ax_diff.axvspan(*[t * 1000 for t in MMN_WINDOW], alpha=0.15, color="steelblue", label="MMN window")
    ax_diff.axvspan(*[t * 1000 for t in P3_WINDOW], alpha=0.15, color="salmon", label="P3 window")
    ax_diff.set_xlabel("Time (ms)")
    ax_diff.set_ylabel("Difference amplitude (µV)")
    ax_diff.set_title(f"MMN and P3 Difference Waves | {cluster_signal_label}\n"
                      "Shaded signed AUC | dotted peak-to-peak")
    ax_diff.legend(fontsize=8)
    ax_diff.grid(True, ls="--", alpha=0.3)
    fig_diff.tight_layout()

    # Figure 3: baseline-relative time-frequency power for standard/deviant epochs.
    fig_tfr, tfr_axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    available_tfr = [
        result["power_db"]
        for result in (standard_tfr, deviant_tfr)
        if result is not None
    ]
    condition_limit = (
        max(1.0, float(np.nanpercentile(np.abs(np.concatenate(
            [power.ravel() for power in available_tfr]
        )), 98)))
        if available_tfr else 1.0
    )
    condition_specs = [
        ("Standards", standard_tfr),
        ("Deviants", deviant_tfr),
    ]
    for axis, (label, result) in zip(tfr_axes[:2], condition_specs):
        if result is None:
            axis.text(0.5, 0.5, "No retained epochs", ha="center", va="center")
            continue
        mesh = axis.pcolormesh(
            result["times_sec"] * 1000.0,
            result["frequencies_hz"],
            result["power_db"],
            shading="auto",
            cmap="RdBu_r",
            vmin=-condition_limit,
            vmax=condition_limit,
        )
        axis.set_title(f"{label} (n={result['n_epochs']})")
        fig_tfr.colorbar(mesh, ax=axis, label="Power vs baseline (dB)")

    if standard_tfr is not None and deviant_tfr is not None:
        difference_power = deviant_tfr["power_db"] - standard_tfr["power_db"]
        difference_limit = max(
            0.5,
            float(np.nanpercentile(np.abs(difference_power), 98)),
        )
        difference_mesh = tfr_axes[2].pcolormesh(
            standard_tfr["times_sec"] * 1000.0,
            standard_tfr["frequencies_hz"],
            difference_power,
            shading="auto",
            cmap="RdBu_r",
            vmin=-difference_limit,
            vmax=difference_limit,
        )
        tfr_axes[2].set_title("Deviant - Standard")
        fig_tfr.colorbar(difference_mesh, ax=tfr_axes[2], label="Difference (dB)")
    else:
        difference_power = None
        tfr_axes[2].text(0.5, 0.5, "Difference unavailable", ha="center", va="center")

    for axis in tfr_axes:
        axis.axvline(0, color="black", lw=0.8, ls="--")
        axis.set_xlabel("Time (ms)")
    tfr_axes[0].set_ylabel("Frequency (Hz)")
    fig_tfr.suptitle(f"Standard vs Deviant Time-Frequency Power | {cluster_signal_label}")
    fig_tfr.tight_layout()

    tfr_template = standard_tfr or deviant_tfr
    tfr_row = {**metadata, "fif_path": fif_path, "cluster": ",".join(cluster_channels)}
    tfr_row["standard_n_epochs"] = standard_tfr["n_epochs"] if standard_tfr else 0
    tfr_row["deviant_n_epochs"] = deviant_tfr["n_epochs"] if deviant_tfr else 0
    if tfr_template is not None:
        power_groups = {
            "standard": standard_tfr["power_db"] if standard_tfr is not None else None,
            "deviant": deviant_tfr["power_db"] if deviant_tfr is not None else None,
            "deviant_minus_standard": difference_power,
        }
        for group_name, power_values in power_groups.items():
            if power_values is None:
                continue
            for frequency_index, frequency in enumerate(tfr_template["frequencies_hz"]):
                for time_index, time_sec in enumerate(tfr_template["times_sec"]):
                    column = (
                        f"{group_name}__f{frequency:g}Hz__"
                        f"t{time_sec * 1000.0:+.1f}ms__power_db"
                    )
                    tfr_row[column] = float(power_values[frequency_index, time_index])
    tfr_df = pd.DataFrame([tfr_row])

    # ── Save ─────────────────────────────────────────────────────────────────
    out_prefix = make_output_prefix(fif_path, "mmn")
    out_all = f"{out_prefix}_all_electrodes.png"
    out_diff = f"{out_prefix}_difference_waves.png"
    out_tfr = f"{out_prefix}_standard_deviant_time_frequency.png"
    out_summary = f"{out_prefix}_amplitudes_latencies_wide.csv"
    out_tfr_csv = f"{out_prefix}_standard_deviant_time_frequency.csv"

    save_analysis_figure(fig_all, out_all, dpi=200, bbox_inches="tight")
    save_analysis_figure(fig_diff, out_diff, dpi=200, bbox_inches="tight")
    save_analysis_figure(fig_tfr, out_tfr, dpi=200, bbox_inches="tight")
    contextualize_metric_columns(summary_df, metadata).to_csv(out_summary, index=False)
    contextualize_metric_columns(tfr_df, metadata).to_csv(out_tfr_csv, index=False)
    plt.close(fig_all)
    plt.close(fig_diff)
    plt.close(fig_tfr)

    print(
        f"\nSaved:\n  {raw_qc_png}\n  {raw_qc_csv}\n  {out_all}\n"
        f"  {out_diff}\n  {out_tfr}\n  {out_summary}\n  {out_tfr_csv}"
    )
    if show_plots:
        plt.show()

    compare_waveforms = {
        label.strip(): waveform.copy()
        for label, waveform in cluster_diff_waveforms.items()
    }
    return {
        **metadata,
        "fif_path": fif_path,
        "times_ms": times.copy(),
        "mmn_compare_waveforms_uV": {k: v * 1e6 for k, v in compare_waveforms.items()},
        "epoch_counts": {cond: len(epochs[cond]) for cond in present_event_id},
        "summary_metrics": summary_metrics,
        "behavior_metrics": behavior_metrics,
        "behavior_by_block_png": behavior_by_block_png,
        "behavior_by_block_csv": behavior_by_block_csv,
        "raw_qc_png": raw_qc_png,
        "mmn_stability_png": stability["figure_path"],
        "mmn_stability_csv": stability["metrics_path"],
        "mmn_permutation_csv": stability.get("permutation_csv"),
        "mmn_cluster_channels": cluster_channels,
    }


# =============================================================================
# Resting-state analysis
# =============================================================================

def run_rest_analysis(fif_path: str, show_plots: bool = True):
    print(f"\n{'='*60}")
    print(f"Resting-state analysis: {os.path.basename(fif_path)}")
    print(f"{'='*60}")

    raw_qc_png, raw_qc_csv = save_raw_qc_plot(fif_path)
    raw_info = mne.io.read_raw_fif(fif_path, preload=False, verbose=False)
    effective_sfreq = timestamp_derived_sfreq(fif_path)
    duration_sfreq = effective_sfreq or float(raw_info.info["sfreq"])
    duration_sec = raw_info.n_times / duration_sfreq
    metadata = parse_protocol_metadata(fif_path)
    out_prefix = make_output_prefix(fif_path, "rest")
    raw_clean = None
    eog_cleanup = {"method": "not_run"}
    if duration_sec >= REST_TIMECOURSE_WINDOW_SEC:
        raw_clean, _, eog_ch, eog_cleanup = load_preprocessed_raw(
            fif_path, REST_L_FREQ, REST_H_FREQ, notch_freqs=[REST_NOTCH_HZ],
        )
        print(f"EOG cleanup: {eog_cleanup}")
    timecourse_raw = raw_clean if raw_clean is not None else correct_legacy_timebase(raw_info, fif_path)
    timecourse = compute_rest_timecourse(
        timecourse_raw,
        window_sec=REST_TIMECOURSE_WINDOW_SEC, step_sec=REST_TIMECOURSE_STEP_SEC,
        reject_uv=REST_REJECT_UV, bands=REST_BANDS,
        frontal_band=REST_TIMECOURSE_FRONTAL_BAND,
        posterior_band=REST_TIMECOURSE_POSTERIOR_BAND,
        allow_parietal_proxy=REST_TIMECOURSE_ALLOW_PARIETAL_PROXY,
    )
    timecourse_paths = save_rest_timecourse(timecourse, out_prefix, {
        **metadata, "fif_path": fif_path,
        "timecourse_preprocessing": "continuous bandpass and notch" if raw_clean is not None else "no complete window",
        "eog_cleanup_method": eog_cleanup["method"],
        "highpass_hz": timecourse_raw.info["highpass"],
        "lowpass_hz": timecourse_raw.info["lowpass"],
        "notch_hz": REST_NOTCH_HZ if raw_clean is not None else 0.0,
        "sfreq_hz": timecourse_raw.info["sfreq"],
    })
    print("\nTime-course outputs:\n  " + "\n  ".join(timecourse_paths.values()))
    print(f"Time-course ROIs: {timecourse.frontal_label} / {timecourse.posterior_label}")
    raw_info.close()
    rest_summary_metrics = {
        f"{channel}__{band_name}_power_uV2": np.nan
        for channel in REST_CHANNELS
        for band_name in REST_BANDS
    }
    rest_summary_metrics["Fz_theta_over_Pz_alpha_ratio"] = np.nan
    rest_summary_metrics["duration_sec"] = duration_sec
    rest_summary_metrics["rest_windows_total"] = np.nan
    rest_summary_metrics["rest_windows_retained"] = np.nan
    rest_summary_metrics["rest_windows_rejected"] = np.nan
    rest_summary_metrics["rest_windows_retained_fraction"] = np.nan
    rest_summary_metrics["notch_filter_hz"] = REST_NOTCH_HZ
    if duration_sec < MIN_REST_RATIO_DURATION_SEC:
        print(f"[WARNING] Rest file is only {duration_sec:.1f}s; skipping whole-recording band-power summary (time-course exported separately).")
        out_prefix = make_output_prefix(fif_path, "rest")
        out_ratio_png = f"{out_prefix}_theta_alpha_ratio.png"
        out_summary_csv = f"{out_prefix}_band_power_wide.csv"
        summary_df = pd.DataFrame([{
            **metadata, "fif_path": fif_path, **rest_summary_metrics,
            "ratio_valid": False,
            "exclude_reason": f"duration < {MIN_REST_RATIO_DURATION_SEC:.0f}s",
        }])
        fig_ratio, ax_ratio = plt.subplots(figsize=(7, 4))
        ax_ratio.axis("off")
        ax_ratio.text(
            0.5, 0.55,
            f"{run_label_from_path(fif_path)}\n{duration_sec:.1f}s recording\nToo short for resting theta/alpha ratio",
            ha="center", va="center", fontsize=12,
        )
        fig_ratio.tight_layout()
        save_analysis_figure(fig_ratio, out_ratio_png, dpi=200, bbox_inches="tight")
        contextualize_metric_columns(summary_df, metadata).to_csv(out_summary_csv, index=False)
        plt.close(fig_ratio)
        print(f"\nSaved:\n  {raw_qc_png}\n  {raw_qc_csv}\n  {out_ratio_png}\n  {out_summary_csv}")
        return {
            **metadata,
            "fif_path": fif_path,
            "duration_sec": duration_sec,
            "theta_power_uV2": np.nan,
            "alpha_power_uV2": np.nan,
            "ratio": np.nan,
            "ratio_valid": False,
            "exclude_reason": f"duration < {MIN_REST_RATIO_DURATION_SEC:.0f}s",
            "summary_metrics": rest_summary_metrics,
            "raw_qc_png": raw_qc_png,
            **timecourse_paths,
        }

    raw_eeg = raw_clean.copy().pick_types(eeg=True, eog=False, stim=False)
    ch_names   = raw_eeg.ch_names
    fs         = raw_eeg.info["sfreq"]

    # Split into overlapping windows and reject large transients before Welch
    # averaging. A few acquisition-rail samples otherwise dominate squared power.
    rest_epochs = mne.make_fixed_length_epochs(
        raw_eeg,
        duration=REST_WINDOW_SEC,
        overlap=REST_WINDOW_OVERLAP_SEC,
        preload=True,
        reject_by_annotation=True,
        verbose=False,
    )
    windows_total = len(rest_epochs)
    rest_epochs.drop_bad(reject={"eeg": REST_REJECT_UV * 1e-6}, verbose=False)
    windows_retained = len(rest_epochs)
    windows_rejected = windows_total - windows_retained
    if windows_retained == 0:
        raise ValueError(
            f"All {windows_total} resting windows exceeded the {REST_REJECT_UV:g} µV "
            "EEG rejection threshold."
        )
    retained_fraction = windows_retained / windows_total
    rest_summary_metrics.update({
        "rest_windows_total": windows_total,
        "rest_windows_retained": windows_retained,
        "rest_windows_rejected": windows_rejected,
        "rest_windows_retained_fraction": retained_fraction,
    })
    print(
        f"Rest windows after artifact rejection ({REST_REJECT_UV:g} µV peak-to-peak): "
        f"{windows_retained}/{windows_total} retained "
        f"({100.0 * retained_fraction:.1f}%; {windows_rejected} rejected)."
    )

    n_fft = rest_epochs.get_data(copy=False).shape[-1]
    spectrum = rest_epochs.compute_psd(
        method="welch",
        fmin=REST_L_FREQ,
        fmax=REST_H_FREQ,
        n_fft=n_fft,
        n_per_seg=n_fft,
        n_overlap=0,
        average="mean",
        verbose=False,
    )
    epoch_psds, freqs = spectrum.get_data(return_freqs=True)  # epochs × channels × frequencies
    psds = epoch_psds.mean(axis=0)                            # channels × frequencies, V²/Hz
    psds_uV2 = psds * 1e12                               # convert to µV²/Hz
    component_paths, component_metrics = save_spectral_components(
        freqs, psds_uV2, ch_names, REST_BANDS, out_prefix,
        {**metadata, "retained_windows": windows_retained,
         "highpass_hz": REST_L_FREQ, "lowpass_hz": REST_H_FREQ, "notch_hz": REST_NOTCH_HZ},
    )
    rest_summary_metrics.update(component_metrics)

    # Band powers
    band_power = {}
    for band_name, (f_lo, f_hi) in REST_BANDS.items():
        mask   = (freqs >= f_lo) & (freqs <= f_hi)
        power  = np.trapezoid(psds_uV2[:, mask], freqs[mask], axis=1)  # (n_ch,)
        band_power[band_name] = power

    analysis_channels = [channel for channel in REST_CHANNELS if channel in ch_names]
    missing_rest_channels = [channel for channel in REST_CHANNELS if channel not in ch_names]
    if missing_rest_channels:
        print(f"[WARNING] Rest analysis is missing channels: {missing_rest_channels}")

    # Print a readable view; the saved table is one wide subject row.
    print(f"\nBand power (µV²):")
    header = f"{'Channel':<12}" + "".join(f"{b:>10}" for b in REST_BANDS)
    print(header)
    for ch in analysis_channels:
        ci = ch_names.index(ch)
        vals = [band_power[b][ci] for b in REST_BANDS]
        val_str = "".join(f"{v:10.3f}" for v in vals)
        print(f"{ch:<12}{val_str}")
        for band_name, value in zip(REST_BANDS, vals):
            rest_summary_metrics[f"{ch}__{band_name}_power_uV2"] = float(value)

    theta_ch, _ = REST_RATIO_NUMERATOR
    alpha_ch, _ = REST_RATIO_DENOMINATOR
    if theta_ch in ch_names and alpha_ch in ch_names:
        theta_idx = ch_names.index(theta_ch)
        alpha_idx = ch_names.index(alpha_ch)
        theta_power = float(band_power["theta"][theta_idx])
        alpha_power = float(band_power["alpha"][alpha_idx])
        ratio = theta_power / alpha_power if alpha_power > 0 else np.nan
    else:
        print(f"[WARNING] Rest ratio needs channels {theta_ch} and {alpha_ch}; found {ch_names}. Saving PSD with NaN ratio.")
        theta_power = np.nan
        alpha_power = np.nan
        ratio = np.nan
    ratio_valid = np.isfinite(ratio)
    exclude_reason = "" if ratio_valid else f"missing {theta_ch} or {alpha_ch}"
    rest_summary_metrics["Fz_theta_over_Pz_alpha_ratio"] = ratio
    summary_df = pd.DataFrame([{
        **metadata, "fif_path": fif_path, **rest_summary_metrics,
        "ratio_valid": ratio_valid,
        "exclude_reason": exclude_reason,
    }])

    print(f"\nResting ratio: {theta_ch} theta / {alpha_ch} alpha = {ratio:.4f}")
    print(f"  {theta_ch} theta: {theta_power:.3f} µV²")
    print(f"  {alpha_ch} alpha: {alpha_power:.3f} µV²")

    # ── Plots ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # PSD per channel
    ax = axes[0]
    for ch in analysis_channels:
        ci = ch_names.index(ch)
        ax.semilogy(freqs, psds_uV2[ci], lw=1.2, label=ch)
    for band_name, (f_lo, f_hi) in REST_BANDS.items():
        ax.axvspan(f_lo, f_hi, alpha=0.07)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title(f"Resting-state PSD [{os.path.basename(fif_path)}]")
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.3)

    # Band power bar chart
    ax2 = axes[1]
    x  = np.arange(len(analysis_channels))
    w  = 0.8 / len(REST_BANDS)
    colors = ["slateblue", "steelblue", "seagreen", "darkorange", "firebrick"]
    for bi, (band_name, color) in enumerate(zip(REST_BANDS, colors)):
        vals = [band_power[band_name][ch_names.index(ch)] for ch in analysis_channels]
        ax2.bar(x + bi * w, vals, w, label=band_name, color=color, alpha=0.8)
    ax2.set_xticks(x + (len(REST_BANDS) - 1) * w / 2.0)
    ax2.set_xticklabels(analysis_channels, rotation=30, ha="right")
    ax2.set_ylabel("Band power (µV²)")
    ax2.set_title(f"Band power per channel | ratio={ratio:.3f}")
    ax2.legend(fontsize=8)
    ax2.grid(True, ls="--", alpha=0.3, axis="y")

    fig.tight_layout()

    fig_ratio, ax_ratio = plt.subplots(figsize=(7, 4))
    bar_color = "steelblue" if np.isfinite(ratio) else "gray"
    ax_ratio.barh([0], [0 if not np.isfinite(ratio) else ratio], color=bar_color)
    ax_ratio.set_yticks([0])
    ax_ratio.set_yticklabels([f"{theta_ch} theta / {alpha_ch} alpha"])
    ax_ratio.set_xlabel("Ratio")
    ax_ratio.set_title("Resting-State Theta/Alpha Ratio")
    ax_ratio.grid(True, axis="x", ls="--", alpha=0.3)
    fig_ratio.tight_layout()

    # ── Save ─────────────────────────────────────────────────────────────────
    out_prefix = make_output_prefix(fif_path, "rest")
    out_png = f"{out_prefix}_psd_bandpower.png"
    out_ratio_png = f"{out_prefix}_theta_alpha_ratio.png"
    out_summary_csv = f"{out_prefix}_band_power_wide.csv"

    save_analysis_figure(fig, out_png, dpi=200, bbox_inches="tight")
    save_analysis_figure(fig_ratio, out_ratio_png, dpi=200, bbox_inches="tight")
    contextualize_metric_columns(summary_df, metadata).to_csv(out_summary_csv, index=False)
    plt.close(fig)
    plt.close(fig_ratio)

    print(f"\nSaved:\n  {raw_qc_png}\n  {raw_qc_csv}\n  {out_png}\n  {out_ratio_png}\n  {out_summary_csv}")
    if show_plots:
        plt.show()
    return {
        **metadata,
        "fif_path": fif_path,
        "duration_sec": duration_sec,
        "theta_power_uV2": theta_power,
        "alpha_power_uV2": alpha_power,
        "ratio": ratio,
        "ratio_valid": ratio_valid,
        "exclude_reason": exclude_reason,
        "summary_metrics": rest_summary_metrics,
        "raw_qc_png": raw_qc_png,
        **component_paths,
        **timecourse_paths,
    }


# =============================================================================
# Entry point
# =============================================================================

def results_to_subject_wide_table(
    results: list[dict],
    metrics_key: str = "summary_metrics",
) -> pd.DataFrame:
    """Pivot recording-level metrics so each subject occupies exactly one row."""
    subject_rows = {}
    for result in (result for result in results if result):
        environment = str(result.get("environment") or "unknown")
        subject = str(result.get("subject") or "unknown")
        subject_key = (environment, subject)
        row = subject_rows.setdefault(
            subject_key, {"environment": environment, "subject": subject}
        )
        run_level = result.get("run_dir")
        if not str(run_level or "").strip() and np.isfinite(result.get("run_number", np.nan)):
            run_level = f"run_{int(result['run_number']):02d}"
        # Subject-specific filenames must never enter column names: doing so
        # creates a different set of columns for every participant.
        level_parts = [recording_column_prefix(result), run_level]
        level_token = "__".join(
            safe_column_token(part) for part in level_parts if str(part or "").strip()
        ) or "recording"
        for metric_name, value in result.get(metrics_key, {}).items():
            column = f"{level_token}__{metric_name}"
            duplicate_number = 2
            while column in row:
                column = f"{level_token}_{duplicate_number}__{metric_name}"
                duplicate_number += 1
            row[column] = value
    return (
        pd.DataFrame(subject_rows.values()).sort_values(["environment", "subject"])
        if subject_rows else pd.DataFrame()
    )


def save_all_mmn_comparison(results: list[dict], grand_average: bool = False) -> str | None:
    all_rows = [result for result in results if result]
    usable = [result for result in all_rows if result.get("mmn_compare_waveforms_uV")]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_csv = os.path.join(OUTPUT_DIR, "all_subjects_mmn_amplitudes_latencies_wide.csv")
    out_behavior_csv = os.path.join(OUTPUT_DIR, "all_subjects_mmn_behavior_wide.csv")
    results_to_subject_wide_table(all_rows).to_csv(out_csv, index=False)
    results_to_subject_wide_table(
        all_rows, metrics_key="behavior_metrics"
    ).to_csv(out_behavior_csv, index=False)
    if not usable:
        print("[WARNING] No MMN waveforms available for across-subject comparison.")
        print(f"Saved MMN tables:\n  {out_csv}\n  {out_behavior_csv}")
        return None

    available = {label for r in usable for label in r["mmn_compare_waveforms_uV"]}
    ordered = [label.strip() for label, _, _ in DIFF_WAVES]
    labels = [label for label in ordered if label in available]
    labels.extend(sorted(available - set(labels)))

    fig, axes = plt.subplots(len(labels), 1, figsize=(13, 5 * len(labels)), squeeze=False)
    for ax, diff_label in zip(axes.ravel(), labels):
        waveform_results = []
        for result in usable:
            waveform = result["mmn_compare_waveforms_uV"].get(diff_label)
            if waveform is None:
                continue
            subject_key = f"{result.get('environment', 'unknown')}/{result['subject']}"
            waveform_results.append((subject_key, result["times_ms"], waveform))
            ax.plot(result["times_ms"], waveform, lw=1.8, label=result["label"])
        if grand_average and waveform_results:
            common_times = waveform_results[0][1]
            subject_waveforms = {}
            for subject, result_times, waveform in waveform_results:
                subject_waveforms.setdefault(subject, []).append(
                    np.interp(common_times, result_times, waveform)
                )
            subject_averages = [
                np.mean(np.stack(run_waveforms), axis=0)
                for run_waveforms in subject_waveforms.values()
            ]
            grand_waveform = np.mean(np.stack(subject_averages), axis=0)
            ax.plot(
                common_times, grand_waveform,
                color="black", lw=3.0,
                label=f"Grand average (n={len(subject_averages)} subjects)",
            )
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.axhline(0, color="black", lw=0.5)
        ax.axvspan(*[t * 1000 for t in MMN_WINDOW], alpha=0.15, color="steelblue")
        ax.axvspan(*[t * 1000 for t in P3_WINDOW], alpha=0.15, color="salmon")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (µV)")
        ax.set_title(
            f"Across-subject MMN/P3 comparison: {diff_label} | "
            f"mean({','.join(MMN_CLUSTER)})"
        )
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, ls="--", alpha=0.3)

    fig.tight_layout()
    out_png = os.path.join(
        OUTPUT_DIR,
        "all_subjects_mmn_grand_average.png" if grand_average
        else "all_subjects_mmn_comparison.png",
    )
    save_analysis_figure(fig, out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    if grand_average:
        save_pre_post_mmn(usable, OUTPUT_DIR)
    print(
        f"\nSaved across-subject MMN outputs:\n  {out_png}\n  {out_csv}\n"
        f"  {out_behavior_csv}"
    )
    return out_png


def save_all_rest_comparison(results: list[dict], *, suffix_pair=("pre", "post")) -> str | None:
    """Export aggregate measurements and explicit within-session suffix comparisons."""
    from tmda_pav.analysis.rest_comparison import save_rest_suffix_comparison

    all_rows = [result for result in results if result]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results_to_subject_wide_table(all_rows).to_csv(
        os.path.join(OUTPUT_DIR, "all_subjects_rest_band_power_wide.csv"), index=False
    )
    if suffix_pair is None:
        return None
    return save_rest_suffix_comparison(all_rows, OUTPUT_DIR, REST_CHANNELS, REST_BANDS,
                                       suffix_pair=suffix_pair)


# Backward-compatible imports for scripts using the old selector helpers.
from tmda_pav.analysis.recordings import COLUMNS as ANALYSIS_SELECTOR_COLUMNS
from tmda_pav.analysis.recordings import filter_sort_analysis_rows, natural_text_key as _natural_text_key


def select_analysis_runs(rest_only: bool = False) -> tuple[list[str], bool]:
    global PROTOCOL_DIR, DEFAULT_DIR, REST_COMPARISON_SUFFIXES
    from tmda_pav.ui.recording_selector import select_recordings

    selection = select_recordings(
        "rest" if rest_only else "mmn", PROTOCOL_DIR, search_dir=SEARCH_DIR,
        allow_grand_average=not rest_only,
        rest_suffix_pair=REST_COMPARISON_SUFFIXES,
    )
    if selection.paths and selection.database_dir:
        PROTOCOL_DIR = DEFAULT_DIR = selection.database_dir
    if selection.paths and rest_only:
        REST_COMPARISON_SUFFIXES = selection.rest_suffix_pair
    return list(selection.paths), selection.grand_average


def execute_analysis_run(fif_paths, *, analysis_key="mmn", rest=None, grand_average=False,
                         show_plots=False, progress_callback=None, rest_suffix_pair=("pre", "post")):
    """Save one isolated batch, keeping per-file failures visible in its summary."""
    global OUTPUT_DIR
    output_root = OUTPUT_DIR
    run = AnalysisRun(output_root, analysis_key, fif_paths, PROTOCOL_DIR, settings={
        "grand_average": grand_average, "mmn_filter_hz": [L_FREQ, H_FREQ],
        "rest_filter_hz": [REST_L_FREQ, REST_H_FREQ], "rest_notch_hz": REST_NOTCH_HZ,
        "mmn_window_sec": MMN_WINDOW, "p3_window_sec": P3_WINDOW,
        "rest_comparison_suffixes": rest_suffix_pair,
    })
    results, mmn_results, rest_results = [], [], []
    try:
        for index, record in enumerate(run.records):
            path = record["source_path"]
            if progress_callback:
                progress_callback(index, path)
            OUTPUT_DIR = run.recording_directory(index)
            try:
                is_rest = is_rest_recording(path, PROTOCOL_DIR) if rest is None else rest
                result = run_rest_analysis(path, show_plots=show_plots) if is_rest else run_mmn_analysis(path, show_plots=show_plots)
                run.record_result(index, result)
                result["analysis_run_dir"] = run.path
                results.append(result)
                (rest_results if is_rest else mmn_results).append(result)
            except Exception as exc:
                run.record_failure(index, exc)
                print(f"[ERROR] Failed on {path}: {exc}")
        OUTPUT_DIR = run.path
        if len(run.records) > 1 or grand_average:
            try:
                if mmn_results:
                    save_all_mmn_comparison(mmn_results, grand_average=grand_average)
                if rest_results:
                    save_all_rest_comparison(rest_results, suffix_pair=rest_suffix_pair)
                    by_path = {result.get("fif_path"): result for result in rest_results}
                    for index, record in enumerate(run.records):
                        result = by_path.get(record["source_path"])
                        if result is not None:
                            run.record_result(index, result)
            except Exception as exc:
                run.record_error("aggregate outputs", exc)
        run.finish()
    finally:
        OUTPUT_DIR = output_root
    return run, results


def run_selected_analyses_with_progress(
    fif_paths: list[str],
    grand_average: bool = False,
) -> None:
    """Process selected recordings with Qt progress and an isolated output run."""
    from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog

    app = QApplication.instance() or QApplication([])
    progress = QProgressDialog("Preparing analysis", "", 0, len(fif_paths) + 1)
    progress.setWindowTitle("Analysis progress")
    progress.setCancelButton(None)
    progress.setAutoClose(False)
    progress.setMinimumDuration(0)
    progress.resize(680, 150)
    progress.show()

    def update(index, path):
        progress.setLabelText(f"{index + 1} of {len(fif_paths)}: {os.path.basename(path)}")
        progress.setValue(index)
        app.processEvents()

    try:
        key = "rest" if all(is_rest_recording(path, PROTOCOL_DIR) for path in fif_paths) else "mmn"
        run, results = execute_analysis_run(fif_paths, analysis_key=key, grand_average=grand_average,
                                            progress_callback=update, rest_suffix_pair=REST_COMPARISON_SUFFIXES)
        progress.setValue(len(fif_paths) + 1)
    finally:
        progress.close()
    if run.errors:
        details = "\n".join(f"{os.path.basename(item['source_path'])}: {item['error']}" for item in run.errors[:6])
        QMessageBox.warning(None, "Analysis completed with errors", details + f"\nOutputs: {run.path}")
    else:
        QMessageBox.information(None, "Analysis complete", f"{len(results)} recordings processed.\nOutputs: {run.path}")


def run_all_analyses(
    rest: bool = False,
    fif_paths: list[str] | None = None,
    grand_average: bool = False,
):
    fif_paths = find_all_fifs(rest=rest) if fif_paths is None else fif_paths
    if not fif_paths:
        raise FileNotFoundError(f"No {'resting-state' if rest else 'MMN'} recordings found under {PROTOCOL_DIR}")
    run, results = execute_analysis_run(fif_paths, analysis_key="rest" if rest else "mmn",
                                       rest=rest, grand_average=grand_average, rest_suffix_pair=REST_COMPARISON_SUFFIXES)
    return results


def main():
    global PROTOCOL_DIR, DEFAULT_DIR, OUTPUT_DIR, SEARCH_DIR, REST_COMPARISON_SUFFIXES
    parser = argparse.ArgumentParser(description="MNE MMN / resting-state analysis")
    parser.add_argument("fif", nargs="?", default=None,
                        help="Explicit FIF/XDF file; otherwise open the shared recording selector")
    parser.add_argument("--rest", action="store_true",
                        help="Resting-state theta/alpha mode instead of oddball MMN mode")
    parser.add_argument("--all", action="store_true",
                        help="Analyze every matching FIF under the database and save one comparison plot")
    parser.add_argument("--select", action="store_true", help="Confirm matching files in the shared recording table, even with --all.")
    parser.add_argument("--no-gui", action="store_true",
                        help="Skip the interactive selector and use the legacy automatic file choice")
    parser.add_argument("--database-dir", default=PROTOCOL_DIR,
                        help="Database root containing Environment/Subject/Session folders")
    parser.add_argument("--search-dir", default=None,
                        help="Limit recording discovery to this folder while retaining database metadata")
    parser.add_argument("--output-dir", default=None,
                        help="Root for isolated analysis runs (default: database/_derivatives)")
    parser.add_argument("--rest-reference-suffix", default="pre", help="Reference suffix for within-session resting comparisons.")
    parser.add_argument("--rest-comparison-suffix", default="post", help="Suffix compared against the reference; changes are comparison minus reference.")
    parser.add_argument("--no-rest-comparison", action="store_true", help="Save individual resting analyses without a suffix comparison.")
    args = parser.parse_args()
    REST_COMPARISON_SUFFIXES = None if args.no_rest_comparison else (args.rest_reference_suffix, args.rest_comparison_suffix)
    if REST_COMPARISON_SUFFIXES is not None and REST_COMPARISON_SUFFIXES[0] == REST_COMPARISON_SUFFIXES[1]:
        parser.error("Reference and comparison suffixes must be different.")
    PROTOCOL_DIR = os.path.abspath(os.path.expanduser(args.database_dir))
    DEFAULT_DIR = PROTOCOL_DIR
    SEARCH_DIR = os.path.abspath(os.path.expanduser(args.search_dir or PROTOCOL_DIR))
    OUTPUT_DIR = os.path.abspath(os.path.expanduser(args.output_dir or os.path.join(PROTOCOL_DIR, "_derivatives")))

    if args.all and not args.select:
        run_all_analyses(rest=args.rest)
        return

    if args.fif is None and (args.select or not args.no_gui):
        selected_paths, grand_average = select_analysis_runs(rest_only=args.rest)
        if not selected_paths:
            print("Analysis cancelled; no recordings selected.")
            return
        if not args.output_dir:
            OUTPUT_DIR = os.path.join(PROTOCOL_DIR, "_derivatives")
        run_selected_analyses_with_progress(selected_paths, grand_average=grand_average)
        return

    if args.fif:
        fif_path = args.fif
    elif args.rest:
        # look for a rest FIF
        candidates = find_all_fifs(rest=True)
        if not candidates:
            raise FileNotFoundError(f"No resting-state recordings found in {SEARCH_DIR}")
        fif_path = max(candidates, key=os.path.getmtime)
        print(f"Auto-selected: {fif_path}")
    else:
        fif_path = find_latest_fif(SEARCH_DIR)
        print(f"Auto-selected: {fif_path}")

    if not os.path.isfile(fif_path):
        raise FileNotFoundError(f"Recording not found: {fif_path}")

    if fif_path.lower().endswith(".xdf"):
        from android_xdf_to_fif import convert_xdf

        converted = convert_xdf(fif_path)
        if args.rest:
            rest_files = [path for path in converted if "rest" in os.path.basename(path).lower()]
            if not rest_files:
                raise FileNotFoundError("The Android XDF does not contain a complete pre-task rest segment.")
            fif_path = rest_files[0]
        else:
            fif_path = next(path for path in converted if "rest" not in os.path.basename(path).lower())
        print(f"Converted Android XDF: {fif_path}")

    rest = args.rest or is_rest_recording(fif_path, PROTOCOL_DIR)
    execute_analysis_run([fif_path], analysis_key="rest" if rest else "mmn", rest=rest,
                         rest_suffix_pair=REST_COMPARISON_SUFFIXES)


if __name__ == "__main__":
    main()
