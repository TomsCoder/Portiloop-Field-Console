# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Electrical loopback detection and summaries for audio latency calibration."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, sosfiltfilt, spectrogram

from tmda_pav.analysis.figures import save_analysis_figure


def _robust_sd(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return 0.0
    median = float(np.median(finite))
    return float(1.4826 * np.median(np.abs(finite - median)))


def filter_latency_signal(
    signal: np.ndarray,
    timestamps: np.ndarray,
    *,
    low_hz: float = 1.0,
    high_hz: float = 40.0,
) -> np.ndarray:
    """Band-pass one latency trace while preserving its sample alignment."""
    values = np.asarray(signal, dtype=float).reshape(-1)
    times = np.asarray(timestamps, dtype=float).reshape(-1)
    if len(values) != len(times):
        raise ValueError("Signal and timestamps must have matching lengths.")
    filtered = np.full(values.shape, np.nan, dtype=float)
    finite_times = np.isfinite(times)
    if np.count_nonzero(finite_times) < 12:
        return filtered

    valid_indices = np.flatnonzero(finite_times)
    valid_times = times[valid_indices]
    order = np.argsort(valid_times)
    valid_indices = valid_indices[order]
    valid_times = valid_times[order]
    valid_values = values[valid_indices]
    finite_values = np.isfinite(valid_values)
    if np.count_nonzero(finite_values) < 12:
        return filtered
    if not np.all(finite_values):
        valid_values = np.interp(
            valid_times,
            valid_times[finite_values],
            valid_values[finite_values],
        )

    deltas = np.diff(valid_times)
    deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
    if not len(deltas):
        return filtered
    sample_rate = 1.0 / float(np.median(deltas))
    requested_low = float(low_hz)
    requested_high = float(high_hz)
    if requested_low < 0.0 or requested_high < 0.0:
        raise ValueError("Latency filter frequencies cannot be negative.")
    nyquist_guard = sample_rate * 0.45
    effective_low = requested_low
    effective_high = min(requested_high, nyquist_guard) if requested_high > 0.0 else 0.0
    if effective_low > 0.0 and effective_low >= nyquist_guard:
        raise ValueError("The high-pass frequency must be below the signal Nyquist limit.")
    if effective_low > 0.0 and effective_high > 0.0 and effective_low >= effective_high:
        raise ValueError("High-pass frequency must be lower than low-pass frequency.")

    if effective_low <= 0.0 and effective_high <= 0.0:
        valid_filtered = valid_values.copy()
    else:
        if effective_low <= 0.0:
            critical = effective_high
            filter_type = "lowpass"
        elif effective_high <= 0.0:
            critical = effective_low
            filter_type = "highpass"
        else:
            critical = (effective_low, effective_high)
            filter_type = "bandpass"
        sos = butter(4, critical, btype=filter_type, fs=sample_rate, output="sos")
        try:
            valid_filtered = sosfiltfilt(sos, valid_values)
        except ValueError:
            return filtered
    filtered[valid_indices] = valid_filtered
    return filtered


def compute_latency_spectrogram(
    signal: np.ndarray,
    relative_times_sec: np.ndarray,
) -> dict:
    """Compute a time-frequency power map for one trigger-aligned trace."""
    values = np.asarray(signal, dtype=float).reshape(-1)
    times = np.asarray(relative_times_sec, dtype=float).reshape(-1)
    finite = np.isfinite(values) & np.isfinite(times)
    if len(values) != len(times) or np.count_nonzero(finite) < 16:
        return {
            "frequencies_hz": np.empty(0),
            "times_sec": np.empty(0),
            "power_db": np.empty((0, 0)),
        }
    finite_times = times[finite]
    finite_values = values[finite]
    order = np.argsort(finite_times)
    finite_times = finite_times[order]
    finite_values = finite_values[order]
    deltas = np.diff(finite_times)
    deltas = deltas[np.isfinite(deltas) & (deltas > 0.0)]
    if not len(deltas):
        return {
            "frequencies_hz": np.empty(0),
            "times_sec": np.empty(0),
            "power_db": np.empty((0, 0)),
        }
    sample_rate = 1.0 / float(np.median(deltas))
    segment_samples = min(
        len(finite_values),
        max(16, int(round(sample_rate * 0.100))),
    )
    overlap_samples = min(segment_samples - 1, int(round(segment_samples * 0.85)))
    nfft = max(256, 1 << int(np.ceil(np.log2(segment_samples))))
    frequencies, segment_times, power = spectrogram(
        finite_values,
        fs=sample_rate,
        window="hann",
        detrend="constant",
        nperseg=segment_samples,
        noverlap=overlap_samples,
        nfft=nfft,
        scaling="density",
        mode="psd",
    )
    largest_power = max(float(np.max(power)), np.finfo(float).tiny)
    floor = largest_power * 1e-12
    return {
        "frequencies_hz": frequencies,
        "times_sec": float(finite_times[0]) + segment_times,
        "power_db": 10.0 * np.log10(np.maximum(power, floor)),
    }


def _edge_peaks(slope: np.ndarray, threshold: float, valid_mask: np.ndarray) -> list[int]:
    crossing = (np.abs(slope) >= float(threshold)) & valid_mask & np.isfinite(slope)
    indices = np.flatnonzero(crossing)
    if not len(indices):
        return []
    sign_changes = np.sign(slope[indices[1:]]) != np.sign(slope[indices[:-1]])
    splits = np.flatnonzero((np.diff(indices) > 1) | sign_changes) + 1
    runs = np.split(indices, splits)
    return [int(run[np.argmax(np.abs(slope[run]))]) for run in runs if len(run)]


def _edge_start(
    slope: np.ndarray,
    peak_index: int,
    *,
    lower_bound: int,
    noise_sd: float,
) -> int:
    direction = 1.0 if slope[peak_index] >= 0 else -1.0
    floor = max(2.5 * float(noise_sd), 0.12 * abs(float(slope[peak_index])))
    index = int(peak_index)
    while index > int(lower_bound) and direction * slope[index - 1] >= floor:
        index -= 1
    return index


def detect_electrical_onset(
    data: np.ndarray,
    timestamps: np.ndarray,
    *,
    trigger_lsl: float,
    channel_index: int,
    search_end_lsl: float,
    baseline_sec: float = 0.20,
    baseline_guard_sec: float = 0.02,
    threshold_sigma: float = 8.0,
    minimum_threshold: float = 20.0,
    expected_signal_duration_sec: float = 0.020,
    filter_low_hz: float = 1.0,
    filter_high_hz: float = 40.0,
) -> dict:
    """Detect a bounded loopback pulse from paired, opposite-polarity edges.

    Detection uses a band-passed analysis copy. A candidate must contain an
    initial steep transition, a sustained displacement, and an opposite return
    transition whose spacing is compatible with the emitted pulse duration.
    """
    values = np.asarray(data, dtype=float)
    times = np.asarray(timestamps, dtype=float).reshape(-1)
    if values.ndim != 2 or len(values) != len(times):
        raise ValueError("Latency detection requires matching 2D data and timestamps.")
    if not 0 <= int(channel_index) < values.shape[1]:
        raise ValueError("The selected latency channel is outside the EEG data.")

    signal = values[:, int(channel_index)]
    treatment_mask = (
        (times >= float(trigger_lsl) - max(0.75, float(baseline_sec) * 3.0))
        & (times <= float(search_end_lsl))
    )
    treatment_indices = np.flatnonzero(treatment_mask)
    filtered_signal = np.full(signal.shape, np.nan, dtype=float)
    if len(treatment_indices):
        filtered_signal[treatment_indices] = filter_latency_signal(
            signal[treatment_indices],
            times[treatment_indices],
            low_hz=filter_low_hz,
            high_hz=filter_high_hz,
        )
    baseline_mask = (
        (times >= float(trigger_lsl) - float(baseline_sec))
        & (times < float(trigger_lsl) - float(baseline_guard_sec))
    )
    baseline = signal[baseline_mask]
    baseline = baseline[np.isfinite(baseline)]
    if len(baseline) < 8:
        return {
            "onset_lsl": None,
            "baseline_median": None,
            "baseline_robust_sd": None,
            "threshold": None,
            "peak_deviation": None,
            "reason": "not_enough_baseline",
        }

    baseline_median = float(np.median(baseline))
    robust_sd = _robust_sd(baseline)
    threshold = max(
        float(minimum_threshold),
        float(threshold_sigma) * max(robust_sd, np.finfo(float).eps),
    )
    search_mask = (
        (times >= float(trigger_lsl))
        & (times <= float(search_end_lsl))
        & np.isfinite(signal)
    )
    search_indices = np.flatnonzero(search_mask)
    if not len(search_indices):
        return {
            "onset_lsl": None,
            "baseline_median": baseline_median,
            "baseline_robust_sd": robust_sd,
            "threshold": threshold,
            "peak_deviation": None,
            "reason": "waiting_for_post_trigger_data",
            "filtered_signal": filtered_signal,
        }

    finite_filtered = np.isfinite(filtered_signal) & np.isfinite(times)
    finite_times = times[finite_filtered]
    if len(finite_times) < 12:
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "baseline_median": baseline_median,
            "baseline_robust_sd": robust_sd,
            "threshold": threshold,
            "slope_threshold": None,
            "peak_deviation": None,
            "reason": "not_enough_filtered_data",
            "filtered_signal": filtered_signal,
        }
    sample_interval = float(np.median(np.diff(finite_times)))
    sample_rate = 1.0 / sample_interval
    slope = np.gradient(filtered_signal) / sample_interval
    smooth_samples = max(1, int(round(sample_rate * 0.003)))
    if smooth_samples > 1:
        kernel = np.ones(smooth_samples, dtype=float) / smooth_samples
        slope = np.convolve(np.nan_to_num(slope), kernel, mode="same")

    baseline_slope = slope[baseline_mask & np.isfinite(slope)]
    slope_noise_sd = _robust_sd(baseline_slope)
    slope_threshold = max(
        float(threshold_sigma) * max(slope_noise_sd, np.finfo(float).eps),
        np.finfo(float).eps,
    )
    valid_search = (
        (times >= float(trigger_lsl))
        & (times <= float(search_end_lsl))
        & finite_filtered
    )
    peaks = _edge_peaks(slope, slope_threshold, valid_search)
    expected_duration = max(float(expected_signal_duration_sec), sample_interval)
    minimum_duration = max(0.50 * expected_duration, 2.0 * sample_interval)
    maximum_duration = max(2.0 * expected_duration, minimum_duration + sample_interval)
    peak_deviation = (
        float(np.nanmax(np.abs(signal[search_indices] - baseline_median)))
        if len(search_indices)
        else None
    )

    selected = None
    for first_position, first_peak in enumerate(peaks):
        first_sign = np.sign(slope[first_peak])
        if not first_sign:
            continue
        for second_peak in peaks[first_position + 1:]:
            edge_spacing = float(times[second_peak] - times[first_peak])
            if edge_spacing < minimum_duration:
                continue
            if edge_spacing > maximum_duration:
                break
            if np.sign(slope[second_peak]) != -first_sign:
                continue

            between = (
                (times > times[first_peak] + sample_interval)
                & (times < times[second_peak] - sample_interval)
                & np.isfinite(signal)
            )
            if np.count_nonzero(between) < 2:
                continue
            displacement = float(np.median(signal[between]) - baseline_median)
            if np.sign(displacement) != first_sign or abs(displacement) < threshold:
                continue

            post_return = (
                (times >= times[second_peak] + 2.0 * sample_interval)
                & (times <= times[second_peak] + max(0.025, expected_duration))
                & np.isfinite(signal)
            )
            if np.count_nonzero(post_return) >= 2:
                return_error = abs(float(np.median(signal[post_return])) - baseline_median)
                return_limit = max(threshold, 0.65 * abs(displacement))
                if return_error > return_limit:
                    continue
            selected = (first_peak, second_peak, first_sign, displacement)
            break
        if selected is not None:
            break

    onset_lsl = None
    offset_lsl = None
    signal_duration_ms = None
    if selected is not None:
        first_peak, second_peak, first_sign, displacement = selected
        trigger_index = int(np.searchsorted(times, float(trigger_lsl), side="left"))
        amplitude_floor = max(
            3.0 * robust_sd,
            0.10 * abs(float(displacement)),
            0.25 * threshold,
        )
        onset_search = (
            (times >= max(float(trigger_lsl), times[first_peak] - expected_duration))
            & (times <= times[second_peak])
            & np.isfinite(signal)
            & (first_sign * (signal - baseline_median) >= amplitude_floor)
        )
        onset_candidates = np.flatnonzero(onset_search)
        onset_index = int(onset_candidates[0]) if len(onset_candidates) else _edge_start(
            slope,
            first_peak,
            lower_bound=max(0, trigger_index),
            noise_sd=slope_noise_sd,
        )
        offset_search = (
            (
                times
                >= max(
                    times[onset_index]
                    + max(0.35 * expected_duration, 2.0 * sample_interval),
                    times[second_peak] - expected_duration,
                )
            )
            & (times <= times[second_peak] + expected_duration)
            & np.isfinite(signal)
            & (first_sign * (signal - baseline_median) < amplitude_floor)
        )
        offset_candidates = np.flatnonzero(offset_search)
        offset_index = int(offset_candidates[0]) if len(offset_candidates) else _edge_start(
            slope,
            second_peak,
            lower_bound=first_peak + 1,
            noise_sd=slope_noise_sd,
        )
        onset_lsl = float(times[onset_index])
        offset_lsl = float(times[offset_index])
        signal_duration_ms = (offset_lsl - onset_lsl) * 1000.0
    return {
        "onset_lsl": onset_lsl,
        "offset_lsl": offset_lsl,
        "signal_duration_ms": signal_duration_ms,
        "baseline_median": baseline_median,
        "baseline_robust_sd": robust_sd,
        "threshold": threshold,
        "slope_threshold": slope_threshold,
        "peak_deviation": peak_deviation,
        "reason": "detected" if onset_lsl is not None else "no_matching_pulse_pair",
        "filtered_signal": filtered_signal,
        "filter_low_hz": float(filter_low_hz),
        "filter_high_hz": float(filter_high_hz),
    }


def detect_filtered_transient(
    data: np.ndarray,
    timestamps: np.ndarray,
    *,
    trigger_lsl: float,
    channel_index: int,
    search_end_lsl: float,
    onset_search_end_lsl: float | None = None,
    baseline_sec: float = 0.20,
    baseline_guard_sec: float = 0.02,
    threshold_sigma: float = 8.0,
    minimum_threshold: float = 1.0,
    minimum_duration_sec: float = 0.004,
    maximum_duration_sec: float = 0.080,
    merge_gap_sec: float = 0.020,
    filter_low_hz: float = 1.0,
    filter_high_hz: float = 40.0,
) -> dict:
    """Detect the first short filtered excursion above a robust baseline."""
    values = np.asarray(data, dtype=float)
    times = np.asarray(timestamps, dtype=float).reshape(-1)
    if values.ndim != 2 or len(values) != len(times):
        raise ValueError("Latency detection requires matching 2D data and timestamps.")
    if not 0 <= int(channel_index) < values.shape[1]:
        raise ValueError("The selected latency channel is outside the EEG data.")

    signal = values[:, int(channel_index)]
    treatment_mask = (
        (times >= float(trigger_lsl) - max(0.75, float(baseline_sec) * 3.0))
        & (times <= float(search_end_lsl))
    )
    treatment_indices = np.flatnonzero(treatment_mask)
    filtered_signal = np.full(signal.shape, np.nan, dtype=float)
    if len(treatment_indices):
        filtered_signal[treatment_indices] = filter_latency_signal(
            signal[treatment_indices],
            times[treatment_indices],
            low_hz=filter_low_hz,
            high_hz=filter_high_hz,
        )
    detection_signal = filtered_signal
    if onset_search_end_lsl is not None:
        detection_treatment_mask = (
            (times >= float(trigger_lsl) - max(0.75, float(baseline_sec) * 3.0))
            & (times <= min(float(search_end_lsl), float(onset_search_end_lsl)))
        )
        detection_indices = np.flatnonzero(detection_treatment_mask)
        detection_signal = np.full(signal.shape, np.nan, dtype=float)
        if len(detection_indices):
            detection_signal[detection_indices] = filter_latency_signal(
                signal[detection_indices],
                times[detection_indices],
                low_hz=filter_low_hz,
                high_hz=filter_high_hz,
            )
    finite_filtered = np.isfinite(detection_signal) & np.isfinite(times)
    finite_times = times[finite_filtered]
    if len(finite_times) < 12:
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "reason": "not_enough_filtered_data",
            "filtered_signal": filtered_signal,
        }

    sample_interval = float(np.median(np.diff(finite_times)))
    sample_rate = 1.0 / sample_interval
    baseline_mask = (
        (times >= float(trigger_lsl) - float(baseline_sec))
        & (times < float(trigger_lsl) - float(baseline_guard_sec))
        & finite_filtered
    )
    baseline_values = detection_signal[baseline_mask]
    if len(baseline_values) < 8:
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "reason": "not_enough_baseline",
            "filtered_signal": filtered_signal,
        }
    baseline_median = float(np.median(baseline_values))
    baseline_robust_sd = _robust_sd(baseline_values)
    threshold = max(
        float(minimum_threshold),
        float(threshold_sigma) * max(baseline_robust_sd, np.finfo(float).eps),
    )
    lower_threshold = max(
        2.5 * baseline_robust_sd,
        0.25 * threshold,
    )
    deviation = np.abs(detection_signal - baseline_median)
    onset_search_end = min(
        float(search_end_lsl),
        float(onset_search_end_lsl)
        if onset_search_end_lsl is not None
        else float(search_end_lsl),
    )
    search_mask = (
        (times >= float(trigger_lsl))
        & (times <= onset_search_end)
        & finite_filtered
    )
    required_samples = max(2, int(np.ceil(sample_rate * float(minimum_duration_sec))))
    above_indices = np.flatnonzero((deviation >= threshold) & search_mask)
    runs = []
    if len(above_indices):
        splits = np.flatnonzero(np.diff(above_indices) > 1) + 1
        runs = [run for run in np.split(above_indices, splits) if len(run) >= required_samples]

    selected = None
    complexes: list[list[np.ndarray]] = []
    for run in runs:
        if (
            complexes
            and times[int(run[0])] - times[int(complexes[-1][-1][-1])]
            <= float(merge_gap_sec)
        ):
            complexes[-1].append(run)
        else:
            complexes.append([run])
    for transient_runs in complexes:
        strongest_run = max(
            transient_runs,
            key=lambda run: float(np.max(deviation[run])),
        )
        transient_start_index = int(transient_runs[0][0])
        onset_index = int(strongest_run[0])
        peak_index = int(strongest_run[np.argmax(deviation[strongest_run])])
        maximum_end_time = times[transient_start_index] + float(maximum_duration_sec)
        offset_index = int(transient_runs[-1][-1])
        while (
            offset_index + 1 < len(times)
            and times[offset_index + 1] <= maximum_end_time
            and search_mask[offset_index + 1]
            and deviation[offset_index + 1] > lower_threshold
        ):
            offset_index += 1
        duration_sec = float(
            times[offset_index] - times[transient_start_index] + sample_interval
        )
        if duration_sec > float(maximum_duration_sec) + sample_interval:
            continue
        selected = (transient_start_index, onset_index, peak_index, offset_index)
        break

    transient_start_lsl = None
    onset_lsl = None
    offset_lsl = None
    peak_lsl = None
    peak_delay_ms = None
    transient_polarity = None
    signal_duration_ms = None
    if selected is not None:
        transient_start_index, onset_index, peak_index, offset_index = selected
        transient_start_lsl = float(times[transient_start_index])
        onset_lsl = float(times[onset_index])
        peak_lsl = float(times[peak_index])
        offset_lsl = float(times[offset_index])
        peak_delay_ms = (peak_lsl - float(trigger_lsl)) * 1000.0
        signal_duration_ms = (
            offset_lsl - transient_start_lsl + sample_interval
        ) * 1000.0
        transient_polarity = (
            "positive" if detection_signal[peak_index] >= baseline_median else "negative"
        )
    search_values = deviation[search_mask]
    return {
        "onset_lsl": onset_lsl,
        "offset_lsl": offset_lsl,
        "transient_start_lsl": transient_start_lsl,
        "transient_peak_lsl": peak_lsl,
        "transient_peak_delay_ms": peak_delay_ms,
        "transient_polarity": transient_polarity,
        "signal_duration_ms": signal_duration_ms,
        "baseline_median": baseline_median,
        "baseline_robust_sd": baseline_robust_sd,
        "threshold": threshold,
        "slope_threshold": None,
        "peak_deviation": (
            float(np.max(search_values)) if len(search_values) else None
        ),
        "reason": "detected" if onset_lsl is not None else "no_filtered_transient",
        "filtered_signal": filtered_signal,
        "filter_low_hz": float(filter_low_hz),
        "filter_high_hz": float(filter_high_hz),
        "detection_method": "first_sustained_filtered_excursion",
    }


def detect_sustained_broadband_signal(
    data: np.ndarray,
    timestamps: np.ndarray,
    *,
    trigger_lsl: float,
    excluded_channel_index: int | None,
    search_end_lsl: float,
    expected_duration_sec: float,
    channel_names: list[str] | None = None,
    baseline_sec: float = 0.20,
    baseline_guard_sec: float = 0.02,
    threshold_sigma: float = 6.0,
    minimum_threshold: float = 1.0,
    minimum_energy_ratio: float = 3.0,
    envelope_window_sec: float = 0.040,
    maximum_onset_delay_sec: float = 0.250,
    minimum_duration_fraction: float = 0.45,
    maximum_duration_fraction: float = 1.75,
    merge_gap_sec: float = 0.060,
    filter_low_hz: float = 1.0,
    filter_high_hz: float = 40.0,
) -> dict:
    """Find a sustained broadband artifact on channels other than the cable input.

    Each candidate channel is filtered independently and converted to a short-window
    RMS envelope. The detector then looks for a large, sustained increase relative to
    that channel's own pre-trigger baseline. This is intentionally complementary to
    :func:`detect_filtered_transient`: it is useful when the cable input is flat but
    the emitted audio couples into one or more of the remaining EEG channels.
    """
    values = np.asarray(data, dtype=float)
    times = np.asarray(timestamps, dtype=float).reshape(-1)
    if values.ndim != 2 or len(values) != len(times):
        raise ValueError("Latency detection requires matching 2D data and timestamps.")
    if float(expected_duration_sec) <= 0.0:
        raise ValueError("Expected stimulus duration must be positive.")

    excluded = None if excluded_channel_index is None else int(excluded_channel_index)
    candidate_indices = [
        index for index in range(values.shape[1]) if index != excluded
    ]
    if not candidate_indices:
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "reason": "no_other_channels",
            "filtered_signal": np.full(len(times), np.nan),
            "detection_method": "sustained_broadband_other_channels",
        }

    treatment_mask = (
        (times >= float(trigger_lsl) - max(0.75, float(baseline_sec) * 3.0))
        & (times <= float(search_end_lsl))
        & np.isfinite(times)
    )
    treatment_indices = np.flatnonzero(treatment_mask)
    if len(treatment_indices) < 12:
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "reason": "not_enough_filtered_data",
            "filtered_signal": np.full(len(times), np.nan),
            "detection_method": "sustained_broadband_other_channels",
        }
    finite_times = times[treatment_indices]
    deltas = np.diff(finite_times)
    deltas = deltas[np.isfinite(deltas) & (deltas > 0.0)]
    if not len(deltas):
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "reason": "invalid_timestamps",
            "filtered_signal": np.full(len(times), np.nan),
            "detection_method": "sustained_broadband_other_channels",
        }
    sample_interval = float(np.median(deltas))
    sample_rate = 1.0 / sample_interval
    envelope_samples = max(3, int(round(sample_rate * float(envelope_window_sec))))
    if envelope_samples % 2 == 0:
        envelope_samples += 1
    envelope_kernel = np.full(envelope_samples, 1.0 / envelope_samples)

    baseline_mask = (
        (times >= float(trigger_lsl) - float(baseline_sec))
        & (times < float(trigger_lsl) - float(baseline_guard_sec))
        & treatment_mask
    )
    if np.count_nonzero(baseline_mask) < 8:
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "reason": "not_enough_baseline",
            "filtered_signal": np.full(len(times), np.nan),
            "detection_method": "sustained_broadband_other_channels",
        }

    filtered_by_channel: dict[int, np.ndarray] = {}
    envelope_by_channel: dict[int, np.ndarray] = {}
    active_by_channel: dict[int, np.ndarray] = {}
    channel_metrics: dict[int, dict] = {}
    for channel_index in candidate_indices:
        filtered = np.full(len(times), np.nan, dtype=float)
        filtered[treatment_indices] = filter_latency_signal(
            values[treatment_indices, channel_index],
            times[treatment_indices],
            low_hz=filter_low_hz,
            high_hz=filter_high_hz,
        )
        finite_filtered = np.isfinite(filtered)
        if np.count_nonzero(finite_filtered & baseline_mask) < 8:
            continue
        baseline_values = filtered[finite_filtered & baseline_mask]
        center = float(np.median(baseline_values))
        centered = np.where(finite_filtered, filtered - center, 0.0)
        envelope = np.sqrt(
            np.maximum(0.0, np.convolve(centered * centered, envelope_kernel, mode="same"))
        )
        envelope[~finite_filtered] = np.nan
        baseline_envelope = envelope[baseline_mask & np.isfinite(envelope)]
        baseline_level = float(np.median(baseline_envelope))
        baseline_sd = _robust_sd(baseline_envelope)
        threshold = max(
            baseline_level + float(threshold_sigma) * baseline_sd,
            baseline_level * float(minimum_energy_ratio),
            baseline_level + float(minimum_threshold),
        )
        active = np.isfinite(envelope) & (envelope >= threshold)
        filtered_by_channel[channel_index] = filtered
        envelope_by_channel[channel_index] = envelope
        active_by_channel[channel_index] = active
        channel_metrics[channel_index] = {
            "baseline_median": center,
            "baseline_robust_sd": _robust_sd(baseline_values),
            "baseline_envelope": baseline_level,
            "envelope_robust_sd": baseline_sd,
            "threshold": threshold,
        }

    if not active_by_channel:
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "reason": "no_usable_other_channels",
            "filtered_signal": np.full(len(times), np.nan),
            "detection_method": "sustained_broadband_other_channels",
        }

    combined_active = np.logical_or.reduce(list(active_by_channel.values()))
    search_mask = (
        (times >= float(trigger_lsl))
        & (times <= float(search_end_lsl))
        & treatment_mask
    )
    active_indices = np.flatnonzero(combined_active & search_mask)
    runs: list[np.ndarray] = []
    if len(active_indices):
        split_points = np.flatnonzero(
            np.diff(times[active_indices]) > float(merge_gap_sec)
        ) + 1
        runs = [run for run in np.split(active_indices, split_points) if len(run)]

    minimum_duration = max(
        float(envelope_window_sec),
        float(expected_duration_sec) * float(minimum_duration_fraction),
    )
    maximum_duration = max(
        minimum_duration,
        float(expected_duration_sec) * float(maximum_duration_fraction),
    )
    selected_run = None
    for run in runs:
        onset = float(times[int(run[0])])
        offset = float(times[int(run[-1])])
        if onset > float(trigger_lsl) + float(maximum_onset_delay_sec):
            continue
        duration = offset - onset + sample_interval
        if duration < minimum_duration or duration > maximum_duration:
            continue
        selected_run = run
        break

    if selected_run is None:
        post_mask = search_mask & (
            times <= float(trigger_lsl) + float(expected_duration_sec)
        )
        fallback_scores = {}
        for channel_index, envelope in envelope_by_channel.items():
            metrics = channel_metrics[channel_index]
            fallback_scores[channel_index] = float(
                np.nanmedian(envelope[post_mask]) - metrics["baseline_envelope"]
            )
        source_index = max(fallback_scores, key=fallback_scores.get)
        names = list(channel_names or [])
        source_name = (
            names[source_index]
            if source_index < len(names)
            else f"Channel {source_index + 1}"
        )
        return {
            "onset_lsl": None,
            "offset_lsl": None,
            "signal_duration_ms": None,
            "reason": "no_sustained_broadband_signal",
            "filtered_signal": filtered_by_channel[source_index],
            "detection_method": "sustained_broadband_other_channels",
            "source_channel_index": int(source_index),
            "source_channel_name": source_name,
            "contributing_channels": [],
        }

    run_start = int(selected_run[0])
    run_end = int(selected_run[-1])
    scores = {}
    for channel_index, envelope in envelope_by_channel.items():
        metrics = channel_metrics[channel_index]
        scale = max(
            metrics["envelope_robust_sd"],
            metrics["baseline_envelope"] * 0.10,
            np.finfo(float).eps,
        )
        scores[channel_index] = float(
            np.nanmedian(
                (envelope[selected_run] - metrics["baseline_envelope"]) / scale
            )
        )
    source_index = max(scores, key=scores.get)
    source_envelope = envelope_by_channel[source_index]
    source_active = active_by_channel[source_index]

    # Refine the OR-combined boundaries to the strongest channel when possible.
    source_indices = np.flatnonzero(source_active & search_mask)
    source_near = source_indices[
        (source_indices >= run_start - envelope_samples)
        & (source_indices <= run_end + envelope_samples)
    ]
    if len(source_near):
        run_start = int(source_near[0])
        run_end = int(source_near[-1])
    onset_lsl = max(float(trigger_lsl), float(times[run_start]))
    offset_lsl = float(times[run_end])
    peak_index = int(
        selected_run[np.nanargmax(source_envelope[selected_run])]
    )
    contributing_indices = [
        channel_index
        for channel_index, active in active_by_channel.items()
        if np.mean(active[selected_run]) >= 0.25
    ]
    names = list(channel_names or [])

    def channel_name(index: int) -> str:
        return names[index] if index < len(names) else f"Channel {index + 1}"

    source_metrics = channel_metrics[source_index]
    return {
        "onset_lsl": onset_lsl,
        "offset_lsl": offset_lsl,
        "transient_start_lsl": onset_lsl,
        "transient_peak_lsl": float(times[peak_index]),
        "transient_peak_delay_ms": (float(times[peak_index]) - float(trigger_lsl)) * 1000.0,
        "transient_polarity": None,
        "signal_duration_ms": (offset_lsl - onset_lsl + sample_interval) * 1000.0,
        "baseline_median": source_metrics["baseline_median"],
        "baseline_robust_sd": source_metrics["baseline_robust_sd"],
        "threshold": source_metrics["threshold"],
        "slope_threshold": None,
        "peak_deviation": float(np.nanmax(source_envelope[selected_run])),
        "reason": "detected",
        "filtered_signal": filtered_by_channel[source_index],
        "filter_low_hz": float(filter_low_hz),
        "filter_high_hz": float(filter_high_hz),
        "detection_method": "sustained_broadband_other_channels",
        "source_channel_index": int(source_index),
        "source_channel_name": channel_name(source_index),
        "contributing_channels": [channel_name(index) for index in contributing_indices],
    }


def extract_aligned_erp(
    signal: np.ndarray,
    timestamps: np.ndarray,
    *,
    trigger_lsl: float,
    relative_times_sec: np.ndarray,
) -> np.ndarray:
    """Interpolate one signal onto a fixed trigger-relative ERP time grid."""
    values = np.asarray(signal, dtype=float).reshape(-1)
    times = np.asarray(timestamps, dtype=float).reshape(-1)
    relative_times = np.asarray(relative_times_sec, dtype=float).reshape(-1)
    finite = np.isfinite(values) & np.isfinite(times)
    if np.count_nonzero(finite) < 2:
        return np.full(relative_times.shape, np.nan, dtype=float)
    times = times[finite]
    values = values[finite]
    order = np.argsort(times)
    return np.interp(
        float(trigger_lsl) + relative_times,
        times[order],
        values[order],
        left=np.nan,
        right=np.nan,
    )


def summarize_latency(delays_ms) -> dict:
    """Describe detected trigger-to-electrode delays and flag wide ranges."""
    delays = np.asarray(delays_ms, dtype=float).reshape(-1)
    delays = delays[np.isfinite(delays)]
    if not len(delays):
        return {
            "successful_trials": 0,
            "mean_delay_ms": None,
            "median_delay_ms": None,
            "standard_deviation_ms": None,
            "minimum_delay_ms": None,
            "maximum_delay_ms": None,
            "range_ms": None,
            "variability_warning": True,
        }
    delay_range = float(np.max(delays) - np.min(delays))
    return {
        "successful_trials": int(len(delays)),
        "mean_delay_ms": float(np.mean(delays)),
        "median_delay_ms": float(np.median(delays)),
        "standard_deviation_ms": float(np.std(delays, ddof=1)) if len(delays) > 1 else 0.0,
        "minimum_delay_ms": float(np.min(delays)),
        "maximum_delay_ms": float(np.max(delays)),
        "range_ms": delay_range,
        "variability_warning": bool(delay_range > 10.0),
    }


def save_latency_summary_figure(
    path: str,
    *,
    delays_ms: np.ndarray,
    trial_numbers: np.ndarray,
    erps: np.ndarray,
    erp_times_sec: np.ndarray,
    channel_name: str,
    laptop_id: str,
    offsets_ms: np.ndarray | None = None,
) -> str:
    """Save histogram, per-trial delays, and a trigger-aligned ERP heatmap."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    delays = np.asarray(delays_ms, dtype=float).reshape(-1)
    trials = np.asarray(trial_numbers, dtype=int).reshape(-1)
    erp_values = np.asarray(erps, dtype=float)
    times_ms = np.asarray(erp_times_sec, dtype=float).reshape(-1) * 1000.0
    valid = np.isfinite(delays)
    summary = summarize_latency(delays[valid])
    offsets = (
        np.asarray(offsets_ms, dtype=float).reshape(-1)
        if offsets_ms is not None
        else np.full(delays.shape, np.nan, dtype=float)
    )

    figure = Figure(figsize=(13, 8), dpi=150, constrained_layout=True)
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2, height_ratios=(1.0, 1.35))
    histogram_axis = figure.add_subplot(grid[0, 0])
    trial_axis = figure.add_subplot(grid[0, 1])
    erp_axis = figure.add_subplot(grid[1, :])

    if np.any(valid):
        bin_count = max(5, min(20, int(math.ceil(math.sqrt(np.count_nonzero(valid))))))
        histogram_axis.hist(delays[valid], bins=bin_count, color="#3977A8", edgecolor="white")
        histogram_axis.axvline(
            summary["mean_delay_ms"],
            color="#B42318",
            linewidth=1.5,
            label=f"Mean {summary['mean_delay_ms']:.2f} ms",
        )
        histogram_axis.legend(fontsize=8)
        trial_axis.bar(trials[valid], delays[valid], color="#5B9A6F", width=0.8)
        trial_axis.axhline(summary["mean_delay_ms"], color="#B42318", linewidth=1.2)
    histogram_axis.set_title("Trigger-to-electrode delay distribution", loc="left")
    histogram_axis.set_xlabel("Delay (ms)")
    histogram_axis.set_ylabel("Trials")
    trial_axis.set_title("Delay by trial", loc="left")
    trial_axis.set_xlabel("Trial")
    trial_axis.set_ylabel("Delay (ms)")

    if erp_values.ndim == 2 and erp_values.size:
        finite_erps = erp_values[np.isfinite(erp_values)]
        if len(finite_erps):
            color_limit = float(np.percentile(np.abs(finite_erps), 99.0))
            color_limit = max(color_limit, np.finfo(float).eps)
            image = erp_axis.imshow(
                erp_values,
                aspect="auto",
                interpolation="nearest",
                origin="lower",
                extent=(times_ms[0], times_ms[-1], 0.5, len(erp_values) + 0.5),
                cmap="RdBu_r",
                vmin=-color_limit,
                vmax=color_limit,
            )
            figure.colorbar(image, ax=erp_axis, label="Signal amplitude (uV)")
    erp_axis.axvline(0.0, color="#20252B", linewidth=1.0, linestyle="--")
    if summary["mean_delay_ms"] is not None:
        valid_offsets = offsets[np.isfinite(offsets)]
        if len(valid_offsets):
            erp_axis.axvspan(
                summary["mean_delay_ms"],
                float(np.mean(valid_offsets)),
                color="#E8A23A",
                alpha=0.20,
                label="Mean detected signal window",
            )
        erp_axis.axvline(
            summary["mean_delay_ms"],
            color="#B42318",
            linewidth=1.2,
            label="Mean electrical onset",
        )
        erp_axis.legend(fontsize=8, loc="upper right")
    erp_axis.set_title(f"Trigger-aligned single-trial responses on {channel_name}", loc="left")
    erp_axis.set_xlabel("Time from software sound trigger (ms)")
    erp_axis.set_ylabel("Recorded trial")

    warning = " | WARNING: range > 10 ms" if summary["variability_warning"] else ""
    figure.suptitle(
        f"Audio latency calibration | laptop {laptop_id} | "
        f"n={summary['successful_trials']}{warning}",
        fontsize=13,
    )
    for axis in (histogram_axis, trial_axis, erp_axis):
        axis.grid(axis="y", alpha=0.2)
    save_analysis_figure(figure, path, format="png", dpi=150)
    return path
