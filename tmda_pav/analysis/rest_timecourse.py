# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Offline rolling band amplitudes and explicitly labelled resting-state ROIs.

Pass a continuously filtered/notched MNE Raw, in volts. No filtering is done on
individual windows: the surrounding recording provides the filter context.
ROI power is the mean of electrode powers, not the power of averaged voltages.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from tmda_pav.analysis.figures import save_analysis_figure
from tmda_pav.analysis.oscillations import (
    BAND_COLORS, DEFAULT_BANDS, band_amplitude_window,
)
from tmda_pav.analysis.tables import contextualize_metric_columns
from tmda_pav.analysis.timecourse_plots import plot_band_areas, plot_power_ratio
from tmda_pav.experiment.task_session import atomic_write_csv


FRONTAL_CHANNELS = ("Fz", "F1", "F2", "F3", "F4")
OCCIPITAL_CHANNELS = ("O1", "Oz", "O2")
TIME_COLUMNS = ("window_index", "window_start_sec", "window_end_sec", "window_center_sec")
QUALITY_COLUMNS = ("valid", "reason", "ratio_valid", "ratio_reason")


@dataclass
class RestTimecourse:
    table: pd.DataFrame
    channels: tuple[str, ...]
    bands: dict
    frontal_channels: tuple[str, ...]
    posterior_channels: tuple[str, ...]
    posterior_region: str
    frontal_band: str
    posterior_band: str
    window_sec: float
    step_sec: float
    duration_sec: float
    reject_uv: float

    @property
    def frontal_label(self) -> str:
        return f"Frontal {self.frontal_band} ({', '.join(self.frontal_channels) or 'unavailable'})"

    @property
    def posterior_label(self) -> str:
        return f"{self.posterior_region} {self.posterior_band} ({', '.join(self.posterior_channels) or 'unavailable'})"


def compute_rest_timecourse(
    raw,
    *,
    window_sec: float = 1.0,
    step_sec: float = 1.0,
    reject_uv: float = 500.0,
    bands: dict | None = None,
    frontal_channels=FRONTAL_CHANNELS,
    occipital_channels=OCCIPITAL_CHANNELS,
    allow_parietal_proxy: bool = True,
    frontal_band: str = "theta",
    posterior_band: str = "alpha",
) -> RestTimecourse:
    """Track RMS (uV), power (uV2), and frontal/posterior power ratio.

    One-second windows advance by one second by default. BAD/EDGE annotation
    overlaps, non-finite data, and peak-to-peak artifacts invalidate a window
    across all electrodes. These rows remain in the table with NaN measurements
    so exclusions never shorten the time axis. Marked bad electrodes are omitted.
    If enabled, Pz is a labelled *parietal proxy*, never an occipital electrode.
    """
    if any(not math.isfinite(value) or value <= 0 for value in (window_sec, step_sec, reject_uv)):
        raise ValueError("Window, step, and rejection threshold must be finite and positive.")
    bands = dict(DEFAULT_BANDS if bands is None else bands)
    if frontal_band not in bands or posterior_band not in bands:
        raise ValueError("ROI bands must be present in the band definitions.")
    for low, high in bands.values():
        if not 0 < low < high or not math.isfinite(high):
            raise ValueError("Band limits must be finite, positive, and increasing.")
    good_eeg = [
        name for name, kind in zip(raw.ch_names, raw.get_channel_types())
        if kind == "eeg" and name not in raw.info["bads"]
    ]
    if not good_eeg:
        raise ValueError("No usable EEG electrodes for resting-state time courses.")
    fs = float(raw.info["sfreq"])
    window_samples = max(1, int(round(window_sec * fs)))
    step_samples = max(1, int(round(step_sec * fs)))
    channels = tuple(good_eeg)
    frontal = tuple(name for name in frontal_channels if name in channels)
    posterior = tuple(name for name in occipital_channels if name in channels)
    region = "Occipital"
    if not posterior and allow_parietal_proxy and "Pz" in channels:
        posterior, region = ("Pz",), "Parietal proxy"
    measurement_columns = [
        f"{channel}__{band}__{metric}"
        for channel in channels for band in bands for metric in ("rms_uV", "power_uV2")
    ] + [
        "frontal_rms_uV", "posterior_rms_uV", "frontal_power_uV2",
        "posterior_power_uV2", "frontal_over_posterior_power_ratio",
    ]
    records = []
    # Avoid loading samples when there is no complete measurement window.
    data_uv = raw.get_data(picks=good_eeg) * 1e6 if raw.n_times >= window_samples else None
    relative_times = np.arange(1, window_samples + 1) / fs
    bad_intervals = [
        (float(onset - raw.first_time), float(onset - raw.first_time + duration), str(description))
        for onset, duration, description in zip(
            raw.annotations.onset, raw.annotations.duration, raw.annotations.description,
        )
        if str(description).lower().startswith(("bad", "edge"))
    ]
    band_names = list(bands)
    for index, start in enumerate(range(0, raw.n_times - window_samples + 1, step_samples)):
        stop = start + window_samples
        start_sec, end_sec = start / fs, stop / fs
        row = dict.fromkeys(measurement_columns, np.nan)
        row.update({
            "window_index": index, "window_start_sec": start_sec,
            "window_end_sec": end_sec, "window_center_sec": (start_sec + end_sec) / 2,
            "valid": False, "reason": "", "ratio_valid": False, "ratio_reason": "",
        })
        window = data_uv[:, start:stop]
        overlaps = [
            description for onset, end, description in bad_intervals
            if (onset < end_sec and end > start_sec)
            or (onset == end and start_sec <= onset < end_sec)
        ]
        if overlaps:
            row["reason"] = "; ".join(dict.fromkeys(overlaps))
        elif not np.all(np.isfinite(window)):
            row["reason"] = "Non-finite EEG samples"
        elif np.any(np.ptp(window, axis=1) > reject_uv):
            row["reason"] = f"EEG peak-to-peak > {reject_uv:g} uV"
        else:
            result = band_amplitude_window(
                window.T, relative_times, fs, end_lsl=window_samples / fs,
                window_sec=window_samples / fs, notch_hz=0.0, bands=bands,
            )
            row.update(valid=result["valid"], reason=result["reason"])
            if result["valid"]:
                powers = np.asarray(result["power_uV2"])
                for channel_index, channel in enumerate(channels):
                    for band_index, band in enumerate(bands):
                        row[f"{channel}__{band}__power_uV2"] = powers[channel_index, band_index]
                        row[f"{channel}__{band}__rms_uV"] = result["rms_uV"][channel_index][band_index]
                for roi, names, band in (
                    ("frontal", frontal, frontal_band), ("posterior", posterior, posterior_band),
                ):
                    if names:
                        power = float(np.mean(powers[[channels.index(name) for name in names], band_names.index(band)]))
                        row[f"{roi}_power_uV2"] = power
                        row[f"{roi}_rms_uV"] = np.sqrt(power)
                numerator, denominator = row["frontal_power_uV2"], row["posterior_power_uV2"]
                if not frontal:
                    row["ratio_reason"] = "Missing frontal ROI electrodes"
                elif not posterior:
                    row["ratio_reason"] = "Missing posterior ROI electrodes"
                elif not np.isfinite(numerator):
                    row["ratio_reason"] = f"Frontal {frontal_band} band unavailable"
                elif not np.isfinite(denominator):
                    row["ratio_reason"] = f"Posterior {posterior_band} band unavailable"
                elif denominator <= 0:
                    row["ratio_reason"] = f"Posterior {posterior_band} power is zero"
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        ratio = np.divide(numerator, denominator)
                    if np.isfinite(ratio):
                        row["frontal_over_posterior_power_ratio"] = ratio
                        row["ratio_valid"] = True
                    else:
                        row["ratio_reason"] = "Non-finite power ratio"
        if not row["valid"]:
            row["ratio_reason"] = row["reason"]
        records.append(row)
    table = pd.DataFrame(records, columns=[*TIME_COLUMNS, *QUALITY_COLUMNS, *measurement_columns])
    return RestTimecourse(
        table, channels, bands, frontal, posterior, region, frontal_band, posterior_band,
        window_samples / fs, step_samples / fs, raw.n_times / fs, reject_uv,
    )


def save_rest_timecourse(result: RestTimecourse, output_prefix: str, metadata: dict) -> dict:
    """Write an ROI overview, stacked electrode band areas, and auditable CSV.

    PNG and editable SVG share a stem; CSV measurement columns retain Session ID
    and suffix. Missing ROIs are labelled unavailable instead of substituted
    without notice. The existing Fz-theta/Pz-alpha summary is not changed here.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    png_path = f"{output_prefix}_bands_over_time.png"
    csv_path = f"{output_prefix}_bands_over_time.csv"
    provenance = {
        **metadata,
        "frontal_channels": ",".join(result.frontal_channels),
        "posterior_channels": ",".join(result.posterior_channels),
        "posterior_region": result.posterior_region,
        "frontal_band": result.frontal_band, "posterior_band": result.posterior_band,
        "ratio_definition": "mean frontal band power / mean posterior band power",
        "window_sec": result.window_sec, "step_sec": result.step_sec,
        "reject_peak_to_peak_uV": result.reject_uv,
    }
    table = result.table.assign(**provenance)
    table = contextualize_metric_columns(
        table, provenance, identifier_columns=(*TIME_COLUMNS, *QUALITY_COLUMNS),
    )
    atomic_write_csv(csv_path, table.to_dict("records"), list(table.columns))

    figure = Figure(figsize=(14, 3.0 + 2.1 * len(result.channels)), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(len(result.channels) + 1, 2)
    overview = figure.add_subplot(grid[0, 0])
    ratio_axis = figure.add_subplot(grid[0, 1], sharex=overview)
    times = result.table["window_center_sec"].to_numpy(dtype=float)
    cell_width = min(result.window_sec, result.step_sec)
    starts, ends = times - cell_width / 2, times + cell_width / 2
    for column, label, color in (
        ("frontal_rms_uV", result.frontal_label, BAND_COLORS.get(result.frontal_band)),
        ("posterior_rms_uV", result.posterior_label, BAND_COLORS.get(result.posterior_band)),
    ):
        overview.plot(times, result.table[column].to_numpy(dtype=float), color=color, label=label)
    overview.set(title="Regional band amplitudes", ylabel="RMS (uV)")
    overview.legend(fontsize=8, loc="upper right")
    plot_power_ratio(ratio_axis, starts, ends, result.table["frontal_over_posterior_power_ratio"].to_numpy(dtype=float))
    ratio_axis.set_title(f"Power ratio: frontal {result.frontal_band} / posterior {result.posterior_band}")
    if not result.frontal_channels or not result.posterior_channels:
        ratio_axis.text(.5, .5, "Ratio unavailable: missing ROI electrodes", transform=ratio_axis.transAxes, ha="center")
    elif not result.table["ratio_valid"].any():
        ratio_axis.text(.5, .5, "No usable ratio values; see CSV ratio_reason", transform=ratio_axis.transAxes, ha="center", fontsize=8)
    axes = [overview, ratio_axis]
    for channel_index, channel in enumerate(result.channels):
        axis = figure.add_subplot(grid[channel_index + 1, :], sharex=overview)
        values = result.table[[f"{channel}__{band}__rms_uV" for band in result.bands]].to_numpy(dtype=float)
        areas = plot_band_areas(axis, starts, ends, values, result.bands)
        axis.set(title=channel, ylabel="Stacked band RMS (uV)")
        if channel_index == 0 and areas:
            axis.legend(ncol=5, fontsize=8, loc="upper right")
        axes.append(axis)
    for axis in axes:
        axis.grid(alpha=.2)
        axis.set_xlim(0, max(result.duration_sec, result.window_sec))
        if axis is not ratio_axis:
            axis.set_ylim(bottom=0)
    axes[-1].set_xlabel("Recording time (s; window centers)")
    label = str(metadata.get("label") or metadata.get("subject") or "Resting state")
    accepted = int(result.table["valid"].sum())
    figure.suptitle(
        f"{label} | {result.window_sec:.3g}s windows, {result.step_sec:.3g}s step | "
        f"{accepted}/{len(result.table)} windows retained\n"
        f"{result.frontal_label} / {result.posterior_label}; rejected windows remain gaps\n"
        "Stack thickness = band RMS; stack height is not total EEG RMS",
        fontsize=11,
    )
    if not accepted:
        overview.text(.5, .5, "No complete usable windows", transform=overview.transAxes, ha="center")
    svg_path = save_analysis_figure(figure, png_path, dpi=160, bbox_inches="tight")
    figure.clear()
    return {"band_timecourse_png": png_path, "band_timecourse_svg": svg_path, "band_timecourse_csv": csv_path}
