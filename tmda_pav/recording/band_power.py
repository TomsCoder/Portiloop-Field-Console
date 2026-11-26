# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Welch band power from timestamped EEG windows, without UI or storage dependencies."""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import filtfilt, iirnotch, welch

DEFAULT_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 55.0),
}
BAND_COLORS = {
    "delta": "#0072b2", "theta": "#e69f00", "alpha": "#009e73",
    "beta": "#cc79a7", "gamma": "#777777",
}


def spectral_background(frequencies, spectra, *, notch_hz=0.):
    """Exploratory fixed 1/f fit, rejecting high outliers in log power.

    Return the fitted background and positive excess, not fitted Gaussian peaks.
    Do not extrapolate beyond available support within the 1-55 Hz fit band.
    """
    frequencies, spectra = np.asarray(frequencies), np.asarray(spectra)
    background = np.full(spectra.shape, np.nan)
    fit_band = (frequencies >= 1 - 1e-8) & (frequencies <= 55 + 1e-8)
    eligible = fit_band & (abs(frequencies - notch_hz) > 2 if notch_hz else True)
    # Include adjacent positive bins for interpolation at the band edges.
    spacing = frequencies[1] - frequencies[0]
    support = (frequencies > 0) & (frequencies >= 1 - spacing) & (frequencies <= 55 + spacing)
    for channel, power in enumerate(spectra.T):
        valid = eligible & np.isfinite(power) & (power > 0)
        if valid.sum() < 10:
            continue
        x, y = np.log10(frequencies[valid]), np.log10(power[valid])
        keep = np.ones(len(x), dtype=bool)
        for _ in range(5):
            slope, offset = np.polyfit(x[keep], y[keep], 1)
            slope = min(slope, 0.)
            offset = np.mean(y[keep] - slope * x[keep])
            residual = y - (offset + slope * x)
            center = np.median(residual[keep])
            spread = 1.4826 * np.median(abs(residual[keep] - center))
            updated = residual <= center + max(.1, 2 * spread)
            if updated.sum() < 10 or np.array_equal(updated, keep):
                break
            keep = updated
        with np.errstate(over="ignore"):
            fitted = 10 ** (offset + slope * np.log10(frequencies[support]))
        if np.all(np.isfinite(fitted)):
            background[support, channel] = fitted
    return background, np.maximum(spectra - background, 0.)


def integrate_bands(frequencies, psd, bands):
    powers = np.full((psd.shape[1], len(bands)), np.nan)
    for index, (name, (low, high)) in enumerate(bands.items()):
        if not 0 < low < high:
            raise ValueError(f"Invalid frequency limits for {name}.")
        if high > frequencies[-1] + 1e-8:
            continue
        inside = (frequencies > low) & (frequencies < high)
        grid = np.r_[low, frequencies[inside], high]
        for channel, column in enumerate(psd.T):
            finite = np.isfinite(column)
            if finite.any() and frequencies[finite][0] <= low + (frequencies[1] - frequencies[0]) * .1:
                if frequencies[finite][-1] >= high - 1e-8 and np.all(finite[inside]):
                    powers[channel, index] = max(trapezoid(np.interp(grid, frequencies[finite], column[finite]), grid), 0.)
    return powers


def band_amplitude_window(
    data_uv: np.ndarray,
    timestamps: np.ndarray,
    nominal_rate: float,
    *,
    end_lsl: float,
    window_sec: float = 5.0,
    notch_hz: float = 60.0,
    bands: dict | None = None,
    separate=False,
) -> dict:
    """Estimate integrated PSD and RMS amplitude on one complete EEG window.

    Input columns are in microvolts. Older samples provide notch-filter context;
    only samples in (end-window, end] enter Welch's PSD. Dropouts are represented
    by NaN measurements rather than interpolated neural activity. Each band's
    RMS amplitude is sqrt(integrated PSD), not sinusoidal peak amplitude.
    """
    values = np.asarray(data_uv, dtype=float)
    times = np.asarray(timestamps, dtype=float)
    bands = dict(DEFAULT_BANDS if bands is None else bands)
    if values.ndim != 2 or times.ndim != 1 or len(values) != len(times):
        raise ValueError("EEG must be samples x channels with one timestamp per sample.")
    if not math.isfinite(nominal_rate) or nominal_rate <= 0 or window_sec <= 0:
        raise ValueError("Sampling rate and analysis window must be positive.")
    result = {
        "window_start_lsl": float(end_lsl - window_sec),
        "window_end_lsl": float(end_lsl),
        "valid": False,
        "reason": "Waiting for a complete window",
        "sfreq_hz": float(nominal_rate),
        "rms_uV": np.full((values.shape[1], len(bands)), np.nan).tolist(),
        "power_uV2": np.full((values.shape[1], len(bands)), np.nan).tolist(),
    }
    if separate:
        for key in ("aperiodic_rms_uV", "periodic_rms_uV"):
            result[key] = result["rms_uV"]
    mask = (times > end_lsl - window_sec) & (times <= end_lsl)
    window_times = times[mask]
    if len(window_times) < 16 or not np.all(np.isfinite(window_times)):
        return result
    deltas = np.diff(window_times)
    if np.any(deltas <= 0):
        result["reason"] = "Non-monotonic EEG timestamps"
        return result
    fs = 1.0 / float(np.median(deltas))
    tolerance = max(2.0 / fs, 0.01)
    if (
        window_times[0] - (end_lsl - window_sec) > tolerance
        or end_lsl - window_times[-1] > tolerance
        or len(window_times) < 0.95 * fs * window_sec
        or np.max(deltas) > 3.0 / fs
    ):
        result["reason"] = "Incomplete window or EEG timestamp gap"
        return result
    if not np.all(np.isfinite(values)):
        result["reason"] = "Non-finite EEG samples"
        return result
    fs = float(fs)
    filtered = values - np.mean(values, axis=0, keepdims=True)
    if 0.0 < notch_hz < fs / 2.0:
        b, a = iirnotch(notch_hz, Q=30.0, fs=fs)
        filtered = filtfilt(b, a, filtered, axis=0)
    window_data = filtered[mask]
    segment_samples = min(len(window_data), max(16, int(round(2.0 * fs))))
    frequencies, psd = welch(
        window_data, fs=fs, nperseg=segment_samples,
        noverlap=segment_samples // 2, detrend="constant", axis=0,
        scaling="density",
    )
    powers = integrate_bands(frequencies, psd, bands)
    unavailable = [name for name, (_, high) in bands.items() if high > frequencies[-1] + 1e-8]
    result.update({
        "valid": True,
        "reason": f"Above Nyquist: {', '.join(unavailable)}" if unavailable else "",
        "sfreq_hz": fs,
        "rms_uV": np.sqrt(powers).tolist(),
        "power_uV2": powers.tolist(),
    })
    if separate:
        background, excess = spectral_background(frequencies, psd, notch_hz=notch_hz)
        result["aperiodic_rms_uV"] = np.sqrt(integrate_bands(frequencies, background, bands)).tolist()
        result["periodic_rms_uV"] = np.sqrt(integrate_bands(frequencies, excess, bands)).tolist()
        if not np.isfinite(background).any():
            result["reason"] = "1/f fit unavailable"
    return result
