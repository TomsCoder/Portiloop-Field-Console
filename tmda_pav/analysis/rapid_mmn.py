# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Fast single-subject MMN precision review during an ongoing recording."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from tmda_pav.analysis.figures import save_analysis_figure
from .mmn_reference import REFERENCE_METHOD, difference_trials, difference_sem


def analytic_sme(single_trial_scores: np.ndarray) -> float:
    """Return Luck's analytic SME for a time-window mean-amplitude score."""
    scores = np.asarray(single_trial_scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if len(scores) < 2:
        return float("nan")
    return float(np.std(scores, ddof=1) / np.sqrt(len(scores)))


def _effect_assessment(mean_amplitude: float, sme: float) -> tuple[str, str]:
    """Describe the observed effect separately from measurement precision."""
    if not np.isfinite(sme) or sme <= 0:
        return "UNCERTAIN", "The effect cannot be assessed from the available trials."
    ci_high = mean_amplitude + 1.96 * sme
    ratio = abs(mean_amplitude) / sme
    if mean_amplitude < 0 and ci_high < 0 and ratio >= 3.0:
        return "DEFINED", "A clearly resolved negative MMN-window effect is present."
    if mean_amplitude < 0 and ratio >= 1.96:
        return "EMERGING", "A negative effect is present but remains moderately uncertain."
    return "UNCERTAIN", "No stable negative MMN-window effect is resolved yet."


def compute_rapid_mmn_qc(
    eeg_data: np.ndarray,
    eeg_timestamps: np.ndarray,
    trial_rows: list[dict],
    channel_names: list[str],
    channel_types: list[str],
    nominal_fs: float,
    *,
    deviant_types: list[str],
    cluster: tuple[str, ...] = ("Fz", "Cz", "FC1", "FC2"),
    l_freq: float = 1.0,
    h_freq: float = 25.0,
    epoch_window: tuple[float, float] = (-0.2, 0.5),
    baseline_window: tuple[float, float] = (-0.2, 0.0),
    measurement_window: tuple[float, float] = (0.1, 0.25),
    rejection_peak_to_peak_uv: float = 200.0,
    minimum_accepted_per_deviant: int = 10,
    sme_criterion_uv: float = 0.5,
    correction_factor: float = 1.0,
) -> dict:
    """Subtract all clean task standards; SME includes both condition means."""
    result = {
        "available": False,
        "status": "UNAVAILABLE",
        "message": "Rapid MMN QC could not be computed.",
        "sme_criterion_uV": float(sme_criterion_uv),
        "deviants": {},
        "reference_method": REFERENCE_METHOD,
    }
    data = np.asarray(eeg_data, dtype=float)
    timestamps = np.asarray(eeg_timestamps, dtype=float)
    if data.ndim != 2 or len(data) != len(timestamps) or len(timestamps) < 3:
        result["message"] = "Not enough EEG samples have arrived."
        return result

    cluster_channels = [name for name in cluster if name in channel_names]
    eeg_indices = [
        index for index, kind in enumerate(channel_types)
        if str(kind).lower() == "eeg"
    ]
    if not cluster_channels or not eeg_indices:
        result["message"] = "The configured MMN cluster is unavailable."
        return result

    finite = np.isfinite(timestamps) & np.all(np.isfinite(data), axis=1)
    data = data[finite]
    timestamps = timestamps[finite]
    order = np.argsort(timestamps, kind="stable")
    data = data[order]
    timestamps = timestamps[order]
    unique = np.concatenate(([True], np.diff(timestamps) > 0))
    data = data[unique]
    timestamps = timestamps[unique]
    if len(timestamps) < 3 or timestamps[-1] <= timestamps[0]:
        result["message"] = "EEG timestamps are not usable for epoching."
        return result

    effective_fs = float((len(timestamps) - 1) / (timestamps[-1] - timestamps[0]))
    fs = effective_fs if np.isfinite(effective_fs) and effective_fs > 0 else nominal_fs
    lowpass = min(float(h_freq), fs * 0.45)
    if fs <= 0 or float(l_freq) >= lowpass:
        result["message"] = f"Sampling rate {fs:.3f} Hz is too low for rapid MMN QC."
        return result

    eeg_uv = data[:, eeg_indices] * float(correction_factor)
    sos = butter(4, [float(l_freq), lowpass], btype="bandpass", fs=fs, output="sos")
    try:
        filtered = sosfiltfilt(sos, eeg_uv, axis=0)
    except ValueError as exc:
        result["message"] = f"The EEG snapshot is too short to filter: {exc}"
        return result

    eeg_lookup = {
        channel_names[physical_index]: filtered_index
        for filtered_index, physical_index in enumerate(eeg_indices)
    }
    cluster_indices = [eeg_lookup[name] for name in cluster_channels]
    epoch_times = np.arange(
        int(round(epoch_window[0] * fs)),
        int(round(epoch_window[1] * fs)) + 1,
        dtype=float,
    ) / fs
    baseline_mask = (
        (epoch_times >= baseline_window[0])
        & (epoch_times <= baseline_window[1])
    )
    score_mask = (
        (epoch_times >= measurement_window[0])
        & (epoch_times <= measurement_window[1])
    )
    if not np.any(baseline_mask) or not np.any(score_mask):
        result["message"] = "The baseline or MMN measurement window has no samples."
        return result

    def extract_epoch(onset: float):
        target_times = onset + epoch_times
        if target_times[0] < timestamps[0] or target_times[-1] > timestamps[-1]:
            return None, "gap"
        lo = max(0, int(np.searchsorted(timestamps, target_times[0])) - 1)
        hi = min(len(timestamps), int(np.searchsorted(timestamps, target_times[-1])) + 2)
        local_timestamps = timestamps[lo:hi]
        if len(local_timestamps) < 2 or np.max(np.diff(local_timestamps)) > 5.0 / fs:
            return None, "gap"
        epoch = np.column_stack([
            np.interp(target_times, timestamps, filtered[:, channel_index])
            for channel_index in range(filtered.shape[1])
        ])
        epoch -= epoch[baseline_mask].mean(axis=0, keepdims=True)
        if np.ptp(epoch, axis=0).max() > rejection_peak_to_peak_uv:
            return None, "artifact"
        return epoch[:, cluster_indices].mean(axis=1), None

    standard_values = []
    for row in trial_rows:
        habituation = str(row.get("is_habituation", False)).lower() in {"true", "1"}
        if str(row.get("stim_type", "")).lower() in {"standard", "standard_pre"} and not habituation:
            epoch, issue = extract_epoch(float(row["actual_onset_lsl"]))
            if issue is None:
                standard_values.append(epoch)
    standards = np.asarray(standard_values, dtype=float).reshape((-1, len(epoch_times)))
    grouped = {
        name: {
            "candidate_deviants": 0,
            "rejected_artifact_deviants": 0,
            "rejected_gap_deviants": 0,
            "deviants": [],
        }
        for name in deviant_types
    }
    for deviant in trial_rows:
        deviant_type = str(deviant.get("stim_type", ""))
        if deviant_type not in grouped:
            continue
        bucket = grouped[deviant_type]
        bucket["candidate_deviants"] += 1
        deviant_epoch, deviant_issue = extract_epoch(float(deviant["actual_onset_lsl"]))
        issue = deviant_issue
        if issue == "artifact":
            bucket["rejected_artifact_deviants"] += 1
            continue
        if issue:
            bucket["rejected_gap_deviants"] += 1
            continue
        bucket["deviants"].append(deviant_epoch)

    precision_met = []
    artifact_problems = []
    enough_trials = []
    for deviant_type in deviant_types:
        bucket = grouped[deviant_type]
        deviants = np.asarray(bucket.pop("deviants"), dtype=float).reshape((-1, len(epoch_times)))
        differences = difference_trials(deviants, standards)
        accepted = len(deviants)
        candidate = int(bucket["candidate_deviants"])
        accepted_fraction = accepted / candidate if candidate else 0.0
        deviant_result = {
            **bucket,
            "accepted_deviants": accepted,
            "accepted_standards": len(standards),
            "accepted_fraction": accepted_fraction,
            "available": min(accepted, len(standards)) >= 2,
        }
        enough = accepted >= int(minimum_accepted_per_deviant) and len(standards) >= 2
        enough_trials.append(enough)
        artifact_problems.append(candidate > 0 and accepted_fraction < 0.70)
        if min(accepted, len(standards)) < 2:
            deviant_result.update({
                "precision_status": "INSUFFICIENT TRIALS",
                "effect_status": "UNCERTAIN",
                "message": "At least two clean deviants and two clean standards are required.",
            })
            precision_met.append(False)
            result["deviants"][deviant_type] = deviant_result
            continue

        scores = differences[:, score_mask].mean(axis=1)
        amplitude = float(np.mean(scores))
        sme = float(difference_sem(deviants[:, score_mask].mean(axis=1), standards[:, score_mask].mean(axis=1)))
        ci_low = amplitude - 1.96 * sme
        ci_high = amplitude + 1.96 * sme
        difference_mean = differences.mean(axis=0)
        sem = difference_sem(deviants, standards)
        score_indices = np.flatnonzero(score_mask)
        peak_index = int(score_indices[np.argmin(difference_mean[score_mask])])
        meets_precision = bool(
            enough
            and accepted_fraction >= 0.70
            and sme <= float(sme_criterion_uv)
        )
        precision_met.append(meets_precision)
        if not enough:
            precision_status = "INSUFFICIENT TRIALS"
        elif accepted_fraction < 0.70:
            precision_status = "HIGH ARTIFACT RATE"
        elif meets_precision:
            precision_status = "SME TARGET MET"
        else:
            precision_status = "MORE DATA RECOMMENDED"
        effect_status, effect_message = _effect_assessment(amplitude, sme)
        deviant_result.update({
            "precision_status": precision_status,
            "effect_status": effect_status,
            "message": effect_message,
            "mmn_mean_amplitude_uV": amplitude,
            "analytic_sme_uV": sme,
            "mmn_ci95_low_uV": ci_low,
            "mmn_ci95_high_uV": ci_high,
            "amplitude_to_sme_ratio": (
                abs(amplitude) / sme if sme > np.finfo(float).eps else float("inf")
            ),
            "negative_deviant_fraction": float(np.mean(scores < 0)),
            "negative_peak_amplitude_uV": float(difference_mean[peak_index]),
            "negative_peak_latency_ms": float(epoch_times[peak_index] * 1000.0),
            "baseline_difference_rms_uV": float(
                np.sqrt(np.mean(differences[:, baseline_mask] ** 2))
            ),
            "standard_mean_uV": standards.mean(axis=0),
            "deviant_mean_uV": deviants.mean(axis=0),
            "difference_mean_uV": difference_mean,
            "difference_sem_uV": sem,
        })
        result["deviants"][deviant_type] = deviant_result

    result.update({
        "available": any(item.get("available") for item in result["deviants"].values()),
        "cluster_channels": cluster_channels,
        "effective_fs_hz": fs,
        "epoch_times_sec": epoch_times,
        "measurement_window_sec": list(measurement_window),
        "minimum_accepted_per_deviant": int(minimum_accepted_per_deviant),
    })
    if result["available"] and all(precision_met):
        result["status"] = "SME TARGET MET"
        result["message"] = "Every deviant meets the configured SME precision criterion."
    elif any(artifact_problems):
        result["status"] = "HIGH ARTIFACT RATE"
        result["message"] = "At least one deviant has more than 30% rejected trials."
    elif not all(enough_trials):
        result["status"] = "INSUFFICIENT TRIALS"
        result["message"] = "At least one deviant needs more clean trials."
    elif result["available"]:
        result["status"] = "MORE DATA RECOMMENDED"
        result["message"] = "At least one deviant remains above the SME criterion."
    return result


def save_rapid_mmn_qc_plot(qc: dict, path: str, checkpoint_number: int) -> None:
    """Save one ERP and one difference-wave panel for every deviant."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    deviant_items = list(qc.get("deviants", {}).items())
    row_count = max(1, len(deviant_items))
    fig = Figure(figsize=(13, max(4.0, 3.25 * row_count)))
    FigureCanvasAgg(fig)
    axes = np.asarray(fig.subplots(row_count, 2, sharex=True, squeeze=False))
    if not deviant_items:
        axes[0, 0].text(0.5, 0.5, qc.get("message", "Unavailable"), ha="center")
        axes[0, 1].axis("off")
    else:
        times_ms = np.asarray(qc["epoch_times_sec"]) * 1000.0
        window = qc.get("measurement_window_sec", (0.1, 0.25))
        criterion = qc.get("sme_criterion_uV", np.nan)
        for row, (deviant_type, item) in enumerate(deviant_items):
            erp_axis, difference_axis = axes[row]
            if not item.get("available"):
                erp_axis.text(0.5, 0.5, item.get("message", "Unavailable"), ha="center")
                difference_axis.axis("off")
                erp_axis.set_title(deviant_type)
                continue
            erp_axis.plot(times_ms, item["standard_mean_uV"], label="All clean standards")
            erp_axis.plot(times_ms, item["deviant_mean_uV"], label=deviant_type)
            erp_axis.axvline(0, color="black", ls="--", lw=0.8)
            erp_axis.set_ylabel("Amplitude (uV)")
            erp_axis.set_title(
                f"{deviant_type}: {item['accepted_deviants']}/{item['candidate_deviants']} clean deviants; "
                f"{item['accepted_standards']} standards"
            )
            erp_axis.legend(loc="upper right", fontsize=8)
            erp_axis.grid(True, ls="--", alpha=0.25)

            difference = np.asarray(item["difference_mean_uV"])
            ci = 1.96 * np.asarray(item["difference_sem_uV"])
            difference_axis.plot(times_ms, difference, color="firebrick", lw=1.8)
            difference_axis.fill_between(
                times_ms, difference - ci, difference + ci,
                color="firebrick", alpha=0.16,
            )
            difference_axis.axvspan(
                float(window[0]) * 1000.0,
                float(window[1]) * 1000.0,
                color="steelblue",
                alpha=0.12,
            )
            difference_axis.axvline(0, color="black", ls="--", lw=0.8)
            difference_axis.axhline(0, color="black", lw=0.7)
            difference_axis.set_ylabel("Deviant - standard (uV)")
            difference_axis.set_title(
                f"Mean {item['mmn_mean_amplitude_uV']:+.2f} uV | "
                f"aSME {item['analytic_sme_uV']:.2f} uV "
                f"(target <= {criterion:.2f}) | {item['effect_status']}"
            )
            difference_axis.grid(True, ls="--", alpha=0.25)
    for axis in axes[-1]:
        axis.set_xlabel("Time from sound onset (ms)")
    fig.suptitle(
        f"Rapid MMN QC checkpoint {checkpoint_number}: {qc.get('status', 'UNAVAILABLE')}\n"
        f"{qc.get('message', '')}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_analysis_figure(fig, path, dpi=145, bbox_inches="tight")


def serialize_rapid_mmn_qc(qc: dict) -> dict:
    """Remove plot arrays and convert NumPy values for durable JSON output."""
    array_keys = {
        "epoch_times_sec",
        "standard_mean_uV",
        "deviant_mean_uV",
        "difference_mean_uV",
        "difference_sem_uV",
    }

    def convert(value, key=""):
        if key in array_keys:
            return None
        if isinstance(value, dict):
            return {
                child_key: converted
                for child_key, child_value in value.items()
                if (converted := convert(child_value, child_key)) is not None
            }
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    return convert(qc)
