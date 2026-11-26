# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Rolling EEG band amplitudes and durable time-series outputs."""

from __future__ import annotations

import json
import os
import sqlite3

import numpy as np
import pandas as pd

from tmda_pav.analysis.figures import save_analysis_figure
from tmda_pav.analysis.tables import contextualize_metric_columns
from tmda_pav.experiment.task_session import atomic_write_csv
from tmda_pav.recording.band_power import BAND_COLORS, DEFAULT_BANDS, band_amplitude_window

def eeg_signal_names(montage: dict) -> list[str]:
    """List physical and calculated EEG signals in saved montage order."""
    names = [
        name for name, kind in zip(montage["channel_names"], montage["channel_types"])
        if kind == "eeg"
    ]
    return names + [
        item["name"] for item in montage.get("derived_channels", [])
        if item["type"] == "eeg"
    ]


def eeg_signal_matrix(data_uv: np.ndarray, montage: dict) -> np.ndarray:
    """Apply montage calculations before estimating their spectral amplitudes."""
    names = montage["channel_names"]
    columns = [
        data_uv[:, index]
        for index, kind in enumerate(montage["channel_types"]) if kind == "eeg"
    ]
    for item in montage.get("derived_channels", []):
        if item["type"] != "eeg":
            continue
        indices = [names.index(name) for name in item["inputs"]]
        if item["operation"] == "average":
            columns.append(data_uv[:, indices].mean(axis=1))
        else:
            columns.append(data_uv[:, indices[0]] - data_uv[:, indices[1]])
    return np.column_stack(columns) if columns else np.empty((len(data_uv), 0))


class OscillationStore:
    """Commit each spectral window independently and restore it after a stop."""

    def __init__(self, output_dir: str):
        self.path = os.path.join(output_dir, "oscillations_bands.sqlite3")
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS windows ("
            "window_index INTEGER PRIMARY KEY, elapsed_sec REAL NOT NULL, payload_json TEXT NOT NULL)"
        )
        self.connection.commit()

    def append(self, row: dict) -> None:
        self.connection.execute(
            "INSERT INTO windows VALUES (?, ?, ?)",
            (row["window_index"], row["elapsed_sec"], json.dumps(row)),
        )
        self.connection.commit()

    def rows(self, *, history_sec: float | None = None) -> list[dict]:
        if history_sec is None:
            cursor = self.connection.execute("SELECT payload_json FROM windows ORDER BY window_index")
        else:
            cursor = self.connection.execute(
                "SELECT payload_json FROM windows WHERE elapsed_sec >= "
                "(SELECT COALESCE(MAX(elapsed_sec), 0) FROM windows) - ? ORDER BY window_index",
                (float(history_sec),),
            )
        return [json.loads(payload) for (payload,) in cursor]

    def export_csv(self, path: str, metadata: dict, channel_names: list[str], bands: dict) -> None:
        rows = []
        for record in self.rows():
            row = {
                **metadata,
                **{key: record[key] for key in (
                    "window_index", "segment_index", "elapsed_sec", "window_start_lsl",
                    "window_end_lsl", "valid", "reason", "sfreq_hz",
                )},
            }
            for channel_index, channel in enumerate(channel_names):
                for band_index, band in enumerate(bands):
                    row[f"{channel}__{band}__rms_uV"] = record["rms_uV"][channel_index][band_index]
                    row[f"{channel}__{band}__power_uV2"] = record["power_uV2"][channel_index][band_index]
            rows.append(row)
        table = contextualize_metric_columns(
            pd.DataFrame(rows), metadata,
            identifier_columns=("window_index", "segment_index", "elapsed_sec", "window_start_lsl", "window_end_lsl"),
        )
        atomic_write_csv(path, table.to_dict("records"), list(table.columns))

    def close(self) -> None:
        self.connection.close()


def save_oscillation_summary(rows: list[dict], channel_names: list[str], bands: dict, path: str) -> None:
    """Save stacked band areas, keeping rejected windows and segment gaps."""
    if not rows or not channel_names:
        return
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from tmda_pav.analysis.timecourse_plots import plot_band_areas

    figure = Figure(figsize=(13, max(3.0, 2.8 * len(channel_names))))
    FigureCanvasAgg(figure)
    axes = np.atleast_1d(figure.subplots(len(channel_names), 1, sharex=True))
    times = np.asarray([row["elapsed_sec"] for row in rows])
    # Use update-width cells, not the full overlapping analysis-window width.
    # Estimate spacing within each acquisition segment so a pause is never filled.
    segments = np.asarray([row["segment_index"] for row in rows])
    widths = np.empty(len(rows))
    for segment in np.unique(segments):
        indices = np.flatnonzero(segments == segment)
        deltas = np.diff(times[indices])
        positive_deltas = deltas[deltas > 0]
        step = float(np.median(positive_deltas)) if positive_deltas.size else 1.
        durations = np.asarray([rows[index]["window_end_lsl"] - rows[index]["window_start_lsl"] for index in indices])
        widths[indices] = np.minimum(step, durations)
    starts, ends = times - widths / 2, times + widths / 2
    breaks = np.r_[False, segments[1:] != segments[:-1]]
    for channel_index, (channel, axis) in enumerate(zip(channel_names, axes)):
        values = np.asarray([row["rms_uV"][channel_index] for row in rows], dtype=float)
        values[~np.asarray([row.get("valid", True) for row in rows], dtype=bool)] = np.nan
        plot_band_areas(axis, starts, ends, values, bands, break_before=breaks)
        axis.set(title=channel, ylabel="Stacked band RMS (uV)")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.2)
    if axes[0].collections:
        axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("Recording time (s; window ends)")
    figure.suptitle("Stack thickness = band RMS; stack height is not total EEG RMS", fontsize=10)
    figure.tight_layout()
    save_analysis_figure(figure, path, dpi=160, bbox_inches="tight")
