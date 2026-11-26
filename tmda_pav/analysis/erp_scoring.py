# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Mean scores and genuine local peaks, never window-edge extrema by default."""

import numpy as np
from scipy.signal import find_peaks
from .erp_metrics import signed_area_uv_ms


def score_component(wave_uv, times, component, settings):
    low, high = np.array(settings.component_windows_ms[component]) / 1000
    wave, times = np.asarray(wave_uv, float), np.asarray(times, float)
    if wave.ndim != 1 or times.ndim != 1 or wave.shape != times.shape:
        raise ValueError("Waveform and times must be matching one-dimensional arrays.")
    mask = (times >= low - 1e-10) & (times <= high + 1e-10)
    output = {"mean_uV": np.nan, "peak_uV": np.nan, "peak_latency_ms": np.nan,
              "signed_auc_uV_ms": np.nan,
              "peak_found": False, "peak_at_window_edge": False, "expected_peak_sign": False,
              "window_start_ms": low * 1000, "window_end_ms": high * 1000}
    if not mask.any() or times[0] > low or times[-1] < high or not np.all(np.isfinite(wave)):
        return output
    output["mean_uV"] = float(wave[mask].mean())
    output["signed_auc_uV_ms"] = signed_area_uv_ms(wave, times, (low, high))
    sign = -1 if component in {"N1", "MMN"} else 1
    # Require two samples descending away from the extremum on each side,
    # following the local-peak rationale in McArthur et al. (2003).
    candidates, _ = find_peaks(sign * wave)
    candidates = [i for i in candidates if mask[i] and i >= 2 and i + 2 < len(wave)
                  and sign * wave[i] > sign * wave[i - 1] > sign * wave[i - 2]
                  and sign * wave[i] > sign * wave[i + 1] > sign * wave[i + 2]]
    if not candidates:
        return output
    index = max(candidates, key=lambda i: sign * wave[i])
    edges = np.flatnonzero(mask)
    output.update(peak_uV=float(wave[index]), peak_latency_ms=float(times[index] * 1000),
                  peak_found=True, peak_at_window_edge=index in (edges[0], edges[-1]),
                  expected_peak_sign=bool(sign * wave[index] > 0))
    return output
