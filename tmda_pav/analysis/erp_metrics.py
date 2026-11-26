# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Window-based MMN and P3 amplitude and latency measurements."""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid


MMN_WINDOW = (0.150, 0.250)
P3_WINDOW = (0.250, 0.350)


def window_curve(values, times, window):
    """Interpolate exact integration boundaries without extrapolating."""
    low, high = window
    if not len(times) or times[0] > low + 1e-10 or times[-1] < high - 1e-10:
        return np.array([]), np.array([])
    grid = np.r_[low, times[(times > low) & (times < high)], high]
    return grid, np.interp(grid, times, values)


def signed_area_uv_ms(values, times, window):
    grid, curve = window_curve(values, times, window)
    return float(trapezoid(curve, grid * 1000)) if len(grid) else np.nan


def waveform_window_stats(
    waveform_v: np.ndarray,
    times_s: np.ndarray,
    window: tuple[float, float],
    peak_polarity: str,
) -> dict[str, float]:
    """Measure a window mean and its signed extremum in microvolts.

    Latencies are in milliseconds. Missing or non-finite samples yield NaN
    rather than assigning a spurious peak to the edge of a window.
    """
    if peak_polarity not in {"negative", "positive"}:
        raise ValueError("Peak polarity must be negative or positive.")
    waveform = np.asarray(waveform_v, dtype=float)
    times = np.asarray(times_s, dtype=float)
    if waveform.ndim != 1 or waveform.shape != times.shape:
        raise ValueError("Waveform and times must be matching one-dimensional arrays.")
    mask = (times >= window[0]) & (times <= window[1])
    missing = {"mean_uV": np.nan, "peak_uV": np.nan, "peak_latency_ms": np.nan,
               "signed_auc_uV_ms": np.nan}
    if not np.any(mask) or not np.all(np.isfinite(waveform[mask])):
        return missing
    values_uv = waveform[mask] * 1e6
    window_times_ms = times[mask] * 1000.0
    peak_index = int(np.argmin(values_uv) if peak_polarity == "negative" else np.argmax(values_uv))
    return {
        "mean_uV": float(np.mean(values_uv)),
        "peak_uV": float(values_uv[peak_index]),
        "peak_latency_ms": float(window_times_ms[peak_index]),
        "signed_auc_uV_ms": signed_area_uv_ms(waveform * 1e6, times, window),
    }


def mmn_p3_metrics(waveform_v: np.ndarray, times_s: np.ndarray) -> dict[str, float]:
    """Measure both components and the signed P3-maximum minus MMN-minimum.

    Values describe extrema in the prescribed windows; they do not by
    themselves establish that a physiological component is present.
    """
    mmn = waveform_window_stats(waveform_v, times_s, MMN_WINDOW, "negative")
    p3 = waveform_window_stats(waveform_v, times_s, P3_WINDOW, "positive")
    return {
        **{f"MMN_{name}": value for name, value in mmn.items()},
        **{f"P3_{name}": value for name, value in p3.items()},
        "MMN_P3_peak_to_peak_uV": p3["peak_uV"] - mmn["peak_uV"],
        "MMN_window_start_ms": MMN_WINDOW[0] * 1000.0,
        "MMN_window_end_ms": MMN_WINDOW[1] * 1000.0,
        "P3_window_start_ms": P3_WINDOW[0] * 1000.0,
        "P3_window_end_ms": P3_WINDOW[1] * 1000.0,
    }
