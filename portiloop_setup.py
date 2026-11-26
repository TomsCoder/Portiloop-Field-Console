# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""
Portiloop Setup and Signal Check
================================

Live, waveform-based setup checks for the FatigueMMN Portiloop montage.
The monitor reads the LSL stream without modifying or recording the MMN task.
It does not measure electrode impedance.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import queue
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

try:
    from PySide6.QtCore import QTimer, Qt, Slot
    from PySide6.QtGui import QColor, QCloseEvent
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QFileDialog,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSplitter,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit(
        "PySide6 is required for the Portiloop setup console. Install the project "
        "dependencies with: python -m pip install -r requirements.txt"
    ) from exc

from tmda_pav.config.montage import (
    BIAS_LOCATION,
    CHANNEL_NAMES,
    CHANNEL_TYPES,
    CONSOLE_VIEW_FILENAME,
    DEFAULT_FILTER_SETTINGS,
    HARDWARE_REFERENCE,
    SESSION_MONTAGE_FILENAME,
    TARGET_LSL_STREAM,
    VALID_CHANNEL_TYPES,
    VALID_DERIVED_OPERATIONS,
    load_recording_montage,
    load_session_montage,
    save_session_montage,
    validate_filter_settings,
    validate_derived_channels,
    validate_hidden_channels,
    validate_montage,
)
from tmda_pav.config.console_settings import DEFAULT_CONSOLE_SETTINGS, read_console_settings, update_console_settings
from tmda_pav.config.database import requested_database_dir, session_directory
from tmda_pav.experiment.session import clean_identifier
from tmda_pav.setup.scaling import adaptive_axis_limits
from tmda_pav.ui.montage_editor import MontageEditor
from tmda_pav.ui.theme import DARK_THEME, LIGHT_THEME, palette_for, stylesheet, theme_colors


DEPENDENCY_ERROR = None
try:
    import numpy as np
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch
    import pylsl
    from tmda_pav.recording.band_power import band_amplitude_window, spectral_background
    from tmda_pav.setup.oscillation_panel import OscillationPanel
    from tmda_pav.setup.receiver import LSLReceiver
except ImportError as exc:
    DEPENDENCY_ERROR = str(exc)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DISPLAY_SECONDS = 10.0
FILTER_CONTEXT_SECONDS = 30.0
FILTER_EDGE_GUARD_SECONDS = 2.0
PSD_SECONDS = 30.0
METRIC_SECONDS = 2.0
DRIFT_METRIC_SECONDS = 10.0
HIGH_PTP_UV = 200.0
UI_REFRESH_MS = 50
PROCESSING_REFRESH_SEC = 0.20
DIAGNOSTIC_REFRESH_SEC = 1.0
AXIS_SHRINK_FRACTION = 0.45
AXIS_CENTER_FRACTION = 0.45

# Colours and the base stylesheet are shared with the experimenter console.


def portiloop_stylesheet(c: dict[str, str]) -> str:
    """Extra rules for widgets that only exist in the Portiloop setup window."""
    return f"""
        QWidget#diagnosticsPanel {{ background: {c['background']}; }}
        QLabel#sectionTitle {{ color: {c['text']}; font-size: 13px; font-weight: 700; }}
        QLabel#identityLabel {{ color: {c['muted']}; }}
        QLabel#statusPrimary {{ color: {c['text']}; font-weight: 600; }}
        QLabel#dangerLabel {{ color: {c['danger']}; font-weight: 600; }}
        QWidget#statusPanel {{
            background: {c['surface']};
            border: 1px solid {c['hairline']};
            border-radius: 10px;
        }}
        QTabWidget::pane {{
            border: 1px solid {c['hairline']}; border-radius: 10px;
            background: {c['surface']}; top: -1px;
        }}
        QTabWidget > QWidget {{ background: transparent; }}
    """


class ValueLabel(QLabel):
    """QLabel with small get/set aliases used by the acquisition controller."""

    def get(self) -> str:
        return self.text()

    def set(self, value) -> None:
        self.setText(str(value))


class ValueLineEdit(QLineEdit):
    """QLineEdit with get/set aliases used by the validation code."""

    def get(self) -> str:
        return self.text()

    def set(self, value) -> None:
        self.setText(str(value))


class ValueCheckBox(QCheckBox):
    """QCheckBox with a Tk-variable-compatible boolean surface."""

    def get(self) -> bool:
        return self.isChecked()

    def set(self, value) -> None:
        self.setChecked(bool(value))


CHECK_DEFINITIONS = {
    "quiet": {
        "label": "Quiet check",
        "duration": 20.0,
        "instruction": "Relax, look forward, and remain as still as possible.",
    },
    "blink": {
        "label": "Blink check",
        "duration": 12.0,
        "instruction": "Blink firmly three times, with a short pause between blinks.",
    },
    "eyes_closed": {
        "label": "Eyes-closed check",
        "duration": 20.0,
        "instruction": "Close your eyes, relax, and remain still until the countdown ends.",
    },
}

def band_power(signal: np.ndarray, fs: float, low: float, high: float) -> float:
    values = np.asarray(signal, dtype=float)
    values = values[np.isfinite(values)]
    if fs <= 0 or len(values) < max(16, int(fs * 2)):
        return float("nan")
    values = values - np.median(values)
    windowed = values * np.hanning(len(values))
    frequencies = np.fft.rfftfreq(len(windowed), d=1.0 / fs)
    spectrum = np.abs(np.fft.rfft(windowed)) ** 2
    mask = (frequencies >= low) & (frequencies <= high)
    if np.count_nonzero(mask) < 2:
        return float("nan")
    return float(np.trapz(spectrum[mask], frequencies[mask]))


def safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        return float("nan")
    return float(numerator / denominator)


def compute_channel_metrics(
    data: np.ndarray,
    fs: float,
    channel_names=None,
    channel_types=None,
    drift_data=None,
    filter_applied=False,
    filter_settings=None,
) -> list[dict]:
    channel_names = list(channel_names or CHANNEL_NAMES)
    channel_types = list(channel_types or CHANNEL_TYPES)
    if data.ndim != 2 or data.shape[1] != len(channel_names):
        return []

    drift_values_by_channel = np.asarray(
        drift_data if drift_data is not None else data,
        dtype=float,
    )
    settings = validate_filter_settings(filter_settings)
    line_removed = filter_applied and (
        settings["lowpass_hz"] < 58.0
        or (58.0 <= settings["notch_hz"] <= 62.0)
    )
    drift_removed = filter_applied and settings["highpass_hz"] >= 1.0
    high_frequency_removed = filter_applied and settings["lowpass_hz"] <= 30.0

    metrics = []
    for index, (name, channel_type) in enumerate(zip(channel_names, channel_types)):
        values = np.asarray(data[:, index], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 4:
            metrics.append({
                "channel": name,
                "type": channel_type.upper(),
                "status": "WAIT",
                "reason": "Not enough data",
            })
            continue

        q01, q99 = np.percentile(values, [1.0, 99.0])
        robust_range = float(q99 - q01)
        peak_to_peak = float(np.max(values) - np.min(values))
        median = float(np.median(values))
        robust_sd = float(1.4826 * np.median(np.abs(values - median)))

        differences = np.diff(values)
        comparison_scale = max(float(np.max(np.abs(values))), 1.0)
        equality_tolerance = np.finfo(float).eps * comparison_scale * 16.0
        repeated_fraction = float(np.mean(np.abs(differences) <= equality_tolerance))
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        clipped_fraction = float(max(
            np.mean(np.abs(values - minimum) <= equality_tolerance),
            np.mean(np.abs(values - maximum) <= equality_tolerance),
        ))

        neural_power = band_power(values, fs, 1.0, min(30.0, fs * 0.45))
        channel_drift_values = np.asarray(
            drift_values_by_channel[:, index],
            dtype=float,
        )
        drift_power = (
            float("nan")
            if drift_removed
            else band_power(channel_drift_values, fs, 0.1, min(1.0, fs * 0.45))
        )
        high_power = band_power(values, fs, 30.0, min(45.0, fs * 0.45))
        line_power = (
            float("nan")
            if line_removed
            else band_power(values, fs, 58.0, min(62.0, fs * 0.49))
        )
        alpha_power = band_power(values, fs, 8.0, min(13.0, fs * 0.45))

        metrics.append({
            "channel": name,
            "type": channel_type.upper(),
            "robust_range": robust_range,
            "peak_to_peak_uV": peak_to_peak,
            "robust_sd": robust_sd,
            "repeated_fraction": repeated_fraction,
            "clipped_fraction": clipped_fraction,
            "drift_ratio": safe_ratio(drift_power, neural_power),
            "line_60hz_ratio": safe_ratio(line_power, neural_power),
            "high_frequency_ratio": (
                float("nan")
                if high_frequency_removed
                else safe_ratio(high_power, neural_power)
            ),
            "alpha_ratio": safe_ratio(alpha_power, neural_power),
            "metric_basis": "filtered" if filter_applied else "unfiltered",
        })

    eeg_ranges = [
        row["robust_range"]
        for row in metrics
        if row.get("type") == "EEG" and np.isfinite(row.get("robust_range", np.nan))
    ]
    typical_eeg_range = float(np.median(eeg_ranges)) if eeg_ranges else float("nan")

    for row in metrics:
        if "robust_range" not in row:
            continue
        issues = []
        severity = "OK"

        if row["robust_range"] <= 0 or row["repeated_fraction"] > 0.98:
            issues.append("flat or frozen")
            severity = "BAD"
        if row["clipped_fraction"] > 0.02:
            issues.append("possible clipping")
            severity = "BAD"
        if row["peak_to_peak_uV"] > HIGH_PTP_UV:
            issues.append(f"peak-to-peak > {HIGH_PTP_UV:.0f} uV")
            severity = "CHECK" if severity == "OK" else severity

        if row["type"] == "EEG" and typical_eeg_range > 0:
            relative_range = row["robust_range"] / typical_eeg_range
            row["relative_eeg_range"] = float(relative_range)
            if relative_range < 0.10:
                issues.append("very small vs EEG channels")
                severity = "BAD"
            elif relative_range > 5.0:
                issues.append("very large vs EEG channels")
                severity = "CHECK" if severity == "OK" else severity

        if np.isfinite(row["line_60hz_ratio"]) and row["line_60hz_ratio"] > 0.5:
            issues.append("60 Hz dominates")
            severity = "CHECK" if severity == "OK" else severity
        if np.isfinite(row["drift_ratio"]) and row["drift_ratio"] > 3.0:
            issues.append("strong slow drift")
            severity = "CHECK" if severity == "OK" else severity
        if (
            np.isfinite(row["high_frequency_ratio"])
            and row["high_frequency_ratio"] > 1.0
        ):
            issues.append("high-frequency noise")
            severity = "CHECK" if severity == "OK" else severity

        row["status"] = severity
        row["reason"] = ", ".join(issues) if issues else "waveform looks plausible"

    return metrics


def display_filter(
    data: np.ndarray,
    fs: float,
    filter_settings=None,
) -> np.ndarray:
    """Stable zero-phase filter used by traces and filter-aware diagnostics."""
    if len(data) < max(64, int(fs * 4)) or fs <= 0:
        return data.copy()
    settings = validate_filter_settings(filter_settings)
    filtered = data - np.median(data, axis=0, keepdims=True)
    try:
        notch_hz = settings["notch_hz"]
        if 0 < notch_hz < fs * 0.5:
            notch_b, notch_a = iirnotch(notch_hz, 30.0, fs=fs)
            filtered = filtfilt(notch_b, notch_a, filtered, axis=0)
        highpass = settings["highpass_hz"]
        lowpass = min(settings["lowpass_hz"], fs * 0.45)
        if highpass > 0 and highpass < lowpass:
            sos = butter(4, [highpass, lowpass], btype="bandpass", fs=fs, output="sos")
        elif highpass > 0 and highpass < fs * 0.45:
            sos = butter(4, highpass, btype="highpass", fs=fs, output="sos")
        elif lowpass < fs * 0.5:
            sos = butter(4, lowpass, btype="lowpass", fs=fs, output="sos")
        else:
            return filtered
        return sosfiltfilt(sos, filtered, axis=0)
    except ValueError:
        return filtered


def append_calculated_signals(
    data: np.ndarray,
    channel_names,
    derived_channels,
) -> np.ndarray:
    """Append configured calculations without altering the physical LSL columns."""
    values = np.asarray(data, dtype=float)
    if values.ndim != 2:
        return values
    if not derived_channels:
        return values.copy()

    name_to_index = {
        str(name).strip().casefold(): index
        for index, name in enumerate(channel_names)
    }
    calculated = []
    for definition in derived_channels:
        indices = [
            name_to_index[input_name.casefold()]
            for input_name in definition["inputs"]
        ]
        if definition["operation"] == "average":
            signal = np.mean(values[:, indices], axis=1)
        else:
            signal = values[:, indices[0]] - values[:, indices[1]]
        calculated.append(signal)
    return np.column_stack([values, *calculated])


def process_signal_snapshot(
    data: np.ndarray,
    timestamps: np.ndarray,
    fs: float,
    channel_names,
    channel_types,
    derived_channels,
    hidden_channels,
    filtered_display: bool,
    filter_settings,
    compute_diagnostics: bool,
    oscillation_end=None,
    separate_spectra=False,
) -> dict:
    """Run filtering and spectral calculations away from Qt's event thread."""
    if len(timestamps) < 2 or fs <= 0:
        return {}

    all_names = list(channel_names) + [
        definition["name"] for definition in derived_channels
    ]
    all_types = list(channel_types) + [
        definition["type"] for definition in derived_channels
    ]
    all_data = append_calculated_signals(data, channel_names, derived_channels)
    hidden = {name.casefold() for name in hidden_channels}
    display_indices = [
        index for index, name in enumerate(all_names)
        if name.casefold() not in hidden
    ]
    display_names = [all_names[index] for index in display_indices]
    display_types = [all_types[index] for index in display_indices]
    display_data = all_data[:, display_indices]
    end = float(timestamps[-1])

    treatment_mask = timestamps >= end - FILTER_CONTEXT_SECONDS
    treatment_data = display_data[treatment_mask]
    treatment_timestamps = timestamps[treatment_mask]
    if filtered_display:
        treatment_data = display_filter(treatment_data, fs, filter_settings)

    visible_end = end - FILTER_EDGE_GUARD_SECONDS
    visible_mask = (
        (treatment_timestamps >= visible_end - DISPLAY_SECONDS)
        & (treatment_timestamps <= visible_end)
    )
    result = {
        "plot_data": treatment_data[visible_mask],
        "plot_timestamps": treatment_timestamps[visible_mask] - visible_end,
        "display_names": display_names,
        "display_types": display_types,
    }
    if oscillation_end is not None:
        eeg = [index for index, kind in enumerate(display_types) if kind == "eeg"]
        notch = filter_settings["notch_hz"] if filtered_display else 0.
        context = (timestamps > oscillation_end - 3.) & (timestamps <= oscillation_end)
        bands = (band_amplitude_window(display_data[context][:, eeg], timestamps[context], fs,
                                       end_lsl=oscillation_end, window_sec=1., notch_hz=notch,
                                       separate=separate_spectra)
                 if eeg else {"sfreq_hz": fs})
        bands["notch_hz"] = notch if notch < bands["sfreq_hz"] / 2 else 0.
        result["oscillations"] = ([display_names[index] for index in eeg], bands)

    if not compute_diagnostics:
        return result

    metric_mask = (
        (treatment_timestamps >= visible_end - METRIC_SECONDS)
        & (treatment_timestamps <= visible_end)
    )
    if np.count_nonzero(metric_mask) >= max(16, int(fs * 2)):
        result["metrics"] = compute_channel_metrics(
            treatment_data[metric_mask],
            fs,
            display_names,
            display_types,
            drift_data=treatment_data[
                (treatment_timestamps >= visible_end - DRIFT_METRIC_SECONDS)
                & (treatment_timestamps <= visible_end)
            ],
            filter_applied=filtered_display,
            filter_settings=filter_settings,
        )

    psd_mask = treatment_timestamps >= visible_end - PSD_SECONDS
    psd_data = treatment_data[psd_mask]
    if len(psd_data) >= max(32, int(fs * 2)):
        n_per_segment = min(len(psd_data), max(32, int(fs * 4)))
        frequencies, spectra = welch(
            psd_data,
            fs=fs,
            axis=0,
            nperseg=n_per_segment,
            noverlap=n_per_segment // 2,
            detrend="linear",
            scaling="density",
        )
        result["psd"] = {
            "frequencies": frequencies,
            "spectra": spectra,
            "duration": min(PSD_SECONDS, end - float(timestamps[0])),
            "basis": "filtered" if filtered_display else "unfiltered",
        }
        if separate_spectra:
            raw_psd_data = display_data[treatment_mask][psd_mask]
            notch_hz = filter_settings["notch_hz"] if filtered_display else 0.
            if 0 < notch_hz < fs / 2:
                b, a = iirnotch(notch_hz, 30., fs=fs)
                raw_psd_data = filtfilt(b, a, raw_psd_data, axis=0)
            frequencies, spectra = welch(raw_psd_data, fs=fs, axis=0, nperseg=n_per_segment,
                                         noverlap=n_per_segment // 2, detrend="linear", scaling="density")
            background, excess = spectral_background(frequencies, spectra, notch_hz=notch_hz)
            result["psd"].update(frequencies=frequencies, spectra=spectra, background=background,
                                 excess=excess, basis=f"{notch_hz:g} Hz notch" if notch_hz else "unfiltered")
    return result


def serialize_metrics(metrics: list[dict]) -> list[dict]:
    rows = []
    for metric in metrics:
        row = {}
        for key, value in metric.items():
            if isinstance(value, (np.floating, np.integer)):
                value = value.item()
            if isinstance(value, float) and not np.isfinite(value):
                value = None
            row[key] = value
        rows.append(row)
    return rows


class PortiloopSetupWindow(QMainWindow):
    def __init__(
        self,
        database_dir: str,
        environment_id: str,
        subject_id: str,
        session_id: str,
        stream_name: str,
        laptop_id: str = "",
        *,
        quick=False,
        console_settings=None,
        fallback_montage=None,
    ):
        super().__init__()
        self.database_dir = os.path.abspath(os.path.expanduser(database_dir))
        self.quick = quick
        self.console_settings = console_settings or DEFAULT_CONSOLE_SETTINGS
        self.initial_quick_montage = (load_recording_montage(console_map=fallback_montage)
                                      if quick else None)
        self.environment_id = "" if quick else clean_identifier(environment_id)
        self.subject_id = "" if quick else clean_identifier(subject_id)
        self.session_id = "" if quick else clean_identifier(session_id)
        self.stream_name = stream_name
        self.laptop_id = clean_identifier(laptop_id or platform.node() or "Computer")
        self.session_dir = None if quick else session_directory(
            self.database_dir,
            self.environment_id,
            self.subject_id,
            self.session_id,
        )
        saved_map = read_console_settings(self.console_settings).get("eeg_montage") if quick else None
        session_montage = (load_recording_montage(console_map=saved_map) if saved_map is not None
                           else self.initial_quick_montage if quick else load_recording_montage(self.session_dir))
        self.console_montage_active = bool(session_montage.get("console_override"))
        self.montage_filename = CONSOLE_VIEW_FILENAME if self.console_montage_active else SESSION_MONTAGE_FILENAME
        self.channel_names = list(session_montage["channel_names"])
        self.channel_types = list(session_montage["channel_types"])
        self.hardware_reference = session_montage.get("hardware_reference", HARDWARE_REFERENCE)
        self.derived_channels = list(session_montage["derived_channels"])
        self.hidden_channels = list(session_montage["hidden_channels"])
        self.filter_settings = dict(session_montage["filter_settings"])

        self.setWindowTitle("FatigueMMN Portiloop Setup")
        self.resize(1450, 900)
        self.setMinimumSize(1100, 720)

        self.receiver = LSLReceiver(stream_name)
        self.data = np.empty((0, len(self.channel_names)), dtype=float)
        self.timestamps = np.empty(0, dtype=float)
        self.current_metrics = []
        self.axis_limits = [None] * len(self._display_channel_names())
        self.processing_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="PortiloopSignalProcessing",
        )
        self.processing_future = None
        self.processing_generation = 0
        self.last_processing_submit = 0.0
        self.last_diagnostic_submit = 0.0
        self.last_oscillation_end = None
        self.active_check = None
        self.check_chunks = []
        self.check_timestamp_chunks = []
        self.check_results = []
        self.report_dirty = False
        self.recording_active = False
        self.recording_chunks = []
        self.recording_timestamp_chunks = []
        self.recording_started_at = None
        self.recording_saved_path = None

        self.stream_status_var = ValueLabel("Searching for Portiloop LSL stream...")
        self.data_status_var = ValueLabel("Waiting for samples.")
        self.check_status_var = ValueLabel(
            "Begin with the quiet check after all electrodes are connected."
        )
        self.filtered_var = ValueCheckBox("Apply filter")
        self.filtered_var.setChecked(True)
        self.separate_spectra = QCheckBox("Separate periodic / aperiodic")
        self.separate_spectra.setToolTip("Live 1/f fit and positive excess, estimated over 1-55 Hz")
        self.highpass_var = ValueLineEdit(f"{self.filter_settings['highpass_hz']:g}")
        self.lowpass_var = ValueLineEdit(f"{self.filter_settings['lowpass_hz']:g}")
        self.notch_var = ValueLineEdit(f"{self.filter_settings['notch_hz']:g}")
        self.diagnostics_basis_var = ValueLabel()
        self.global_warning_var = ValueLabel()
        self.timing_warning_var = ValueLabel()
        self.recording_status_var = ValueLabel("Not recording")
        self.montage_var = ValueLabel(self._montage_summary())

        self._build_ui()
        self._update_diagnostics_basis_text()
        style_hints = QApplication.styleHints()
        if hasattr(style_hints, "colorSchemeChanged"):
            style_hints.colorSchemeChanged.connect(self._apply_theme)
        self.receiver.start()
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(UI_REFRESH_MS)
        self.refresh_timer.timeout.connect(self._refresh)
        self.refresh_timer.start()

    def _montage_summary(self):
        channels = " | ".join(
            f"CH{index + 1} {name} ({channel_type.upper()})"
            for index, (name, channel_type) in enumerate(
                zip(self.channel_names, self.channel_types)
            )
        )
        if self.derived_channels:
            channels += " | Calculated: " + ", ".join(
                definition["name"] for definition in self.derived_channels
            )
        if self.hidden_channels:
            channels += " | Hidden in setup: " + ", ".join(self.hidden_channels)
        return f"{channels} | REF {self.hardware_reference} | BIAS {BIAS_LOCATION}"

    def _display_channel_names(self):
        names = self.channel_names + [
            definition["name"] for definition in self.derived_channels
        ]
        hidden = {name.casefold() for name in self.hidden_channels}
        return [name for name in names if name.casefold() not in hidden]

    def _display_channel_types(self):
        names = self.channel_names + [
            definition["name"] for definition in self.derived_channels
        ]
        types = self.channel_types + [
            definition["type"] for definition in self.derived_channels
        ]
        hidden = {name.casefold() for name in self.hidden_channels}
        return [kind for name, kind in zip(names, types) if name.casefold() not in hidden]

    def _update_diagnostics_basis_text(self):
        if self.filtered_var.get():
            settings = self.filter_settings
            notch = (
                f"{settings['notch_hz']:g} Hz"
                if settings["notch_hz"] > 0
                else "off"
            )
            basis = (
                f"Filtered QC: HP {settings['highpass_hz']:g} Hz, "
                f"LP {settings['lowpass_hz']:g} Hz, notch {notch}"
            )
        else:
            basis = "Unfiltered QC"
        self.diagnostics_basis_var.set(
            f"{basis} | channel metrics {METRIC_SECONDS:g} s | "
            f"drift {DRIFT_METRIC_SECONDS:g} s"
        )

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("content")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(7)

        title_row = QHBoxLayout()
        title = QLabel("Portiloop EEG Monitor" if self.quick else "Portiloop Signal Check")
        title.setObjectName("pageTitle")
        title_row.addWidget(title)
        title_row.addStretch(1)
        identity = QLabel(
            f"Environment {self.environment_id}  |  Subject {self.subject_id}  |  "
            f"Session {self.session_id}"
        )
        identity.setObjectName("identityLabel")
        if not self.quick:
            title_row.addWidget(identity)
        layout.addLayout(title_row)

        self.montage_var.setObjectName("mutedLabel")
        self.montage_var.setWordWrap(True)
        layout.addWidget(self.montage_var)

        status_panel = QWidget()
        status_panel.setObjectName("statusPanel")
        status_layout = QHBoxLayout(status_panel)
        status_layout.setContentsMargins(10, 7, 10, 7)
        self.stream_status_var.setObjectName("statusPrimary")
        self.data_status_var.setObjectName("mutedLabel")
        self.data_status_var.setAlignment(Qt.AlignmentFlag.AlignRight)
        status_layout.addWidget(self.stream_status_var, 1)
        status_layout.addWidget(self.data_status_var)
        layout.addWidget(status_panel)

        self.timing_warning_var.setObjectName("dangerLabel")
        self.timing_warning_var.setWordWrap(True)
        layout.addWidget(self.timing_warning_var)

        controls = QHBoxLayout()
        reconnect_button = QPushButton("Reconnect")
        reconnect_button.clicked.connect(self._reconnect)
        controls.addWidget(reconnect_button)
        montage_button = QPushButton("Edit Montage")
        montage_button.clicked.connect(self._edit_console_montage)
        controls.addWidget(montage_button)
        if not self.quick:
            session_montage_button = QPushButton("Session Montage")
            session_montage_button.clicked.connect(self._edit_montage)
            controls.addWidget(session_montage_button)
        controls.addSpacing(8)
        self.filtered_var.toggled.connect(self._on_filter_toggle)
        controls.addWidget(self.filtered_var)
        controls.addSpacing(12)
        for label, field in (
            ("HP (Hz)", self.highpass_var),
            ("LP (Hz)", self.lowpass_var),
            ("Notch (Hz)", self.notch_var),
        ):
            controls.addWidget(QLabel(label))
            field.setFixedWidth(65)
            controls.addWidget(field)
        apply_filter_button = QPushButton("Apply Values")
        apply_filter_button.clicked.connect(self._apply_filter_values)
        controls.addWidget(apply_filter_button)
        controls.addStretch(1)
        layout.addLayout(controls)
        layout.addWidget(self.separate_spectra)

        self.diagnostics_basis_var.setObjectName("mutedLabel")
        layout.addWidget(self.diagnostics_basis_var)

        recording_row = QHBoxLayout()
        self.start_recording_button = QPushButton("Start Recording")
        self.start_recording_button.setObjectName("primaryButton")
        self.start_recording_button.clicked.connect(self._start_recording)
        recording_row.addWidget(self.start_recording_button)
        self.stop_recording_button = QPushButton("Stop")
        self.stop_recording_button.clicked.connect(self._stop_recording)
        self.stop_recording_button.setEnabled(False)
        recording_row.addWidget(self.stop_recording_button)
        self.save_recording_button = QPushButton("Save Recording")
        self.save_recording_button.clicked.connect(self._save_recording)
        self.save_recording_button.setEnabled(False)
        recording_row.addWidget(self.save_recording_button)
        self.recording_status_var.setObjectName("mutedLabel")
        recording_row.addWidget(self.recording_status_var, 1)
        if not self.quick:
            layout.addLayout(recording_row)
        else:
            for index in range(recording_row.count()):
                widget = recording_row.itemAt(index).widget()
                widget.setParent(root)
                widget.hide()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        tabs = self.signal_tabs = QTabWidget()
        splitter.addWidget(tabs)
        traces_tab = QWidget()
        traces_layout = QVBoxLayout(traces_tab)
        traces_layout.setContentsMargins(0, 0, 0, 0)
        psd_tab = QWidget()
        psd_layout = QVBoxLayout(psd_tab)
        psd_layout.setContentsMargins(0, 0, 0, 0)
        tabs.addTab(traces_tab, "Traces")
        tabs.addTab(psd_tab, "PSD")
        self.oscillations = OscillationPanel()
        self.oscillations.set_electrodes([name for name, kind in zip(
            self._display_channel_names(), self._display_channel_types()) if kind == "eeg"],
            self.channel_names)
        tabs.addTab(self.oscillations, "Oscillations")
        self.separate_spectra.toggled.connect(self._toggle_spectral_components)

        self.figure = Figure(figsize=(9, 7), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        traces_layout.addWidget(self.canvas)
        self._rebuild_trace_axes()

        self.psd_figure = Figure(figsize=(9, 7), dpi=100)
        self.psd_axes = self.psd_figure.subplots(2, 1, sharex=True)
        self.psd_figure.subplots_adjust(
            left=0.10,
            right=0.98,
            top=0.95,
            bottom=0.09,
            hspace=0.28,
        )
        self.psd_canvas = FigureCanvasQTAgg(self.psd_figure)
        self.psd_canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        psd_layout.addWidget(self.psd_canvas)

        diagnostics_scroll = QScrollArea()
        diagnostics_scroll.setWidgetResizable(True)
        diagnostics_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        diagnostics_panel = QWidget()
        diagnostics_panel.setObjectName("diagnosticsPanel")
        diagnostics_scroll.setWidget(diagnostics_panel)
        diagnostics_layout = QVBoxLayout(diagnostics_panel)
        diagnostics_layout.setContentsMargins(8, 2, 2, 2)
        diagnostics_layout.setSpacing(7)
        splitter.addWidget(diagnostics_scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([900, 500])

        diagnostics_title = QLabel("Channel diagnostics")
        diagnostics_title.setObjectName("sectionTitle")
        diagnostics_layout.addWidget(diagnostics_title)
        headings = ["Channel", "Type", "Status", "P-P uV", "Drift", "60 Hz", "HF"]
        self.metrics_table = QTableWidget(0, len(headings))
        self.metrics_table.setHorizontalHeaderLabels(headings)
        self.metrics_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.metrics_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.metrics_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.metrics_table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        header = self.metrics_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        diagnostics_layout.addWidget(self.metrics_table)
        self._resize_metrics_table()

        self.global_warning_var.setObjectName("dangerLabel")
        self.global_warning_var.setWordWrap(True)
        diagnostics_layout.addWidget(self.global_warning_var)
        self.check_buttons = {}
        if self.quick:
            diagnostics_layout.addStretch(1)
            self._apply_theme()
            return

        checks_title = QLabel("Guided checks")
        checks_title.setObjectName("sectionTitle")
        diagnostics_layout.addWidget(checks_title)
        self.check_status_var.setWordWrap(True)
        diagnostics_layout.addWidget(self.check_status_var)

        for mode in ("quiet", "blink", "eyes_closed"):
            definition = CHECK_DEFINITIONS[mode]
            button = QPushButton(definition["label"])
            button.clicked.connect(
                lambda _checked=False, selected=mode: self._start_check(selected)
            )
            diagnostics_layout.addWidget(button)
            self.check_buttons[mode] = button

        save_report_button = QPushButton("Save QC Report")
        save_report_button.clicked.connect(self._save_report)
        diagnostics_layout.addWidget(save_report_button)

        note = QLabel(
            "Quality labels are based on waveform plausibility and relative channel "
            "behavior. They are not electrode impedance measurements. "
            "P-P is measured over the current 2 s QC window."
        )
        note.setObjectName("mutedLabel")
        note.setWordWrap(True)
        diagnostics_layout.addWidget(note)
        diagnostics_layout.addStretch(1)

        self._apply_theme()

    @Slot()
    def _apply_theme(self, *_args):
        colors = theme_colors()
        self.setProperty("tmdaThemed", True)
        self.setPalette(palette_for(colors, self.palette()))
        self.setStyleSheet(stylesheet(colors) + portiloop_stylesheet(colors))
        self._style_figures(colors)
        if hasattr(self, "metrics_table") and self.current_metrics:
            self._render_metrics_table()

    def _style_figures(self, colors):
        for figure in (getattr(self, "figure", None), getattr(self, "psd_figure", None)):
            if figure is None:
                continue
            figure.set_facecolor(colors["surface"])
            for axis in figure.axes:
                axis.set_facecolor(colors["surface"])
                axis.tick_params(colors=colors["label"])
                axis.xaxis.label.set_color(colors["label"])
                axis.yaxis.label.set_color(colors["label"])
                axis.title.set_color(colors["text"])
                for spine in axis.spines.values():
                    spine.set_color(colors["border"])
        display_types = self._display_channel_types()
        for line, channel_type in zip(getattr(self, "lines", []), display_types):
            line.set_color(colors["eeg"] if channel_type == "eeg" else colors["other"])
        if hasattr(self, "canvas"):
            self.canvas.draw_idle()
        if hasattr(self, "psd_canvas"):
            self.psd_canvas.draw_idle()
        if hasattr(self, "oscillations"):
            self.oscillations.style(colors)

    def _on_filter_toggle(self):
        self.processing_generation += 1
        self.last_processing_submit = 0.0
        self.last_diagnostic_submit = 0.0
        self.last_oscillation_end = None
        self.oscillations.reset()
        self.axis_limits = [None] * len(self._display_channel_names())
        self._update_diagnostics_basis_text()

    def _toggle_spectral_components(self, enabled):
        self.oscillations.set_separate(enabled)
        for axis in self.psd_axes:
            axis.clear()
        self.psd_axes[0].set_title("Waiting for spectrum")
        self._style_figures(theme_colors())
        self._on_filter_toggle()

    def _edit_console_montage(self):
        if self.active_check is not None or self.recording_active or (
            self.recording_chunks and self.recording_saved_path is None
        ):
            QMessageBox.warning(self, "Montage In Use", "Finish the check or save the current recording before changing its montage.")
            return
        current = {"channel_names": self.channel_names, "channel_types": self.channel_types,
                   "hardware_reference": self.hardware_reference}
        dialog = MontageEditor(current, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            loaded = dialog.mapping or (self.initial_quick_montage if self.quick else load_session_montage(self.session_dir))
            update_console_settings(self.console_settings, eeg_montage=dialog.mapping)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Could Not Save Montage", str(exc))
            return
        if dialog.mapping is None:
            self.derived_channels = list(loaded["derived_channels"])
            self.hidden_channels = list(loaded["hidden_channels"])
        elif set(loaded["channel_names"]) != set(self.channel_names):
            self.derived_channels = []
            self.hidden_channels = []
        self.channel_names = list(loaded["channel_names"])
        self.channel_types = list(loaded["channel_types"])
        self.hardware_reference = loaded.get("hardware_reference", HARDWARE_REFERENCE)
        self.console_montage_active = dialog.mapping is not None
        self.montage_filename = CONSOLE_VIEW_FILENAME if self.console_montage_active else SESSION_MONTAGE_FILENAME
        self.montage_var.set(self._montage_summary())
        self.current_metrics = []
        self._toggle_spectral_components(self.separate_spectra.isChecked())
        self.oscillations.set_electrodes([name for name, kind in zip(
            self._display_channel_names(), self._display_channel_types()) if kind == "eeg"],
            self.channel_names)
        self._rebuild_trace_axes()
        self._render_metrics_table()

    def _apply_filter_values(self):
        try:
            settings = validate_filter_settings({
                "highpass_hz": self.highpass_var.get(),
                "lowpass_hz": self.lowpass_var.get(),
                "notch_hz": self.notch_var.get(),
            })
            if not self.quick:
                save_session_montage(
                    self.session_dir, self.channel_names, self.channel_types, self.derived_channels,
                    self.hidden_channels, settings, filename=self.montage_filename,
                    hardware_reference=self.hardware_reference,
                )
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid filter", str(exc))
            return
        self.filter_settings = settings
        self.highpass_var.set(f"{settings['highpass_hz']:g}")
        self.lowpass_var.set(f"{settings['lowpass_hz']:g}")
        self.notch_var.set(f"{settings['notch_hz']:g}")
        self._on_filter_toggle()
        if not self.quick:
            self.check_status_var.set("Filter settings saved for this session.")

    def _rebuild_trace_axes(self):
        display_names = self._display_channel_names()
        display_types = self._display_channel_types()
        colors = theme_colors()
        self.figure.clear()
        self.axes = self.figure.subplots(len(display_names), 1, sharex=True)
        self.axes = np.atleast_1d(self.axes)
        self.lines = []
        for index, (axis, name, channel_type) in enumerate(
            zip(self.axes, display_names, display_types)
        ):
            color = colors["eeg"] if channel_type == "eeg" else colors["other"]
            line, = axis.plot([], [], color=color, linewidth=0.9)
            self.lines.append(line)
            axis.set_xlim(-DISPLAY_SECONDS, 0)
            axis.set_ylabel(
                name,
                rotation=0,
                horizontalalignment="right",
                verticalalignment="center",
                labelpad=28,
                fontsize=9,
                fontweight="bold",
            )
            axis.grid(True, axis="x", color=colors["border"], linewidth=0.6)
            axis.tick_params(axis="both", labelsize=7, length=2)
            if index < len(display_names) - 1:
                axis.tick_params(labelbottom=False)
        self.axes[-1].set_xlabel("Seconds before now")
        self.figure.subplots_adjust(
            left=0.14,
            right=0.99,
            top=0.99,
            bottom=0.07,
            hspace=0.15,
        )
        self.axis_limits = [None] * len(display_names)
        self._style_figures(colors)
        self.canvas.draw_idle()

    def _edit_montage(self):
        if self.active_check is not None or self.recording_active:
            QMessageBox.warning(
                self,
                "Acquisition in progress",
                "Finish the current check or recording before editing the montage.",
            )
            return
        if self.recording_chunks and self.recording_saved_path is None:
            QMessageBox.warning(
                self,
                "Unsaved recording",
                "Save or discard the current setup recording before editing its channel labels.",
            )
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Edit Portiloop Montage")
        dialog.resize(950, 680)
        dialog.setMinimumSize(760, 540)
        dialog_layout = QVBoxLayout(dialog)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll.setWidget(scroll_content)
        dialog_layout.addWidget(scroll, 1)

        physical_group = QGroupBox("Physical LSL inputs")
        if self.console_montage_active:
            physical_group.setTitle("Physical LSL inputs (experiment console mapping)")
        physical_layout = QGridLayout(physical_group)
        for column, heading in enumerate(("Input", "Electrode name", "Signal type", "Display")):
            label = QLabel(heading)
            label.setObjectName("sectionTitle")
            physical_layout.addWidget(label, 0, column)
        scroll_layout.addWidget(physical_group)

        name_fields = []
        type_fields = []
        display_fields = []
        for index, (name, channel_type) in enumerate(
            zip(self.channel_names, self.channel_types),
            start=1,
        ):
            name_field = QLineEdit(name)
            type_field = QComboBox()
            type_field.addItems(VALID_CHANNEL_TYPES)
            type_field.setCurrentText(channel_type)
            name_field.setReadOnly(self.console_montage_active)
            type_field.setEnabled(not self.console_montage_active)
            display_field = QCheckBox()
            display_field.setChecked(name not in self.hidden_channels)
            name_fields.append(name_field)
            type_fields.append(type_field)
            display_fields.append(display_field)
            physical_layout.addWidget(QLabel(f"CH{index}"), index, 0)
            physical_layout.addWidget(name_field, index, 1)
            physical_layout.addWidget(type_field, index, 2)
            physical_layout.addWidget(display_field, index, 3, Qt.AlignmentFlag.AlignCenter)
        physical_layout.setColumnStretch(1, 1)

        calculated_group = QGroupBox("Calculated signals")
        calculated_layout = QVBoxLayout(calculated_group)
        heading_row = QGridLayout()
        headings = (
            "Name",
            "Calculation",
            "Physical inputs (comma separated)",
            "Type",
            "Display",
            "",
        )
        for column, heading in enumerate(headings):
            label = QLabel(heading)
            label.setObjectName("sectionTitle")
            heading_row.addWidget(label, 0, column)
        heading_row.setColumnStretch(2, 1)
        calculated_layout.addLayout(heading_row)
        rows_layout = QVBoxLayout()
        calculated_layout.addLayout(rows_layout)
        scroll_layout.addWidget(calculated_group)

        calculated_rows = []

        def remove_calculated_row(row):
            calculated_rows.remove(row)
            row["widget"].deleteLater()

        def add_calculated_row(definition=None):
            if isinstance(definition, bool):
                definition = None
            definition = definition or {
                "name": "",
                "operation": "average",
                "inputs": [],
                "type": "eeg",
            }
            row_widget = QWidget()
            row_layout = QGridLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            name_field = QLineEdit(definition.get("name", ""))
            operation_field = QComboBox()
            operation_field.addItems(VALID_DERIVED_OPERATIONS)
            operation_field.setCurrentText(definition.get("operation", "average"))
            inputs_field = QLineEdit(", ".join(definition.get("inputs", [])))
            type_field = QComboBox()
            type_field.addItems(VALID_CHANNEL_TYPES)
            type_field.setCurrentText(definition.get("type", "eeg"))
            display_field = QCheckBox()
            display_field.setChecked(
                definition.get("name", "") not in self.hidden_channels
            )
            remove_button = QPushButton("Remove")
            row = {
                "widget": row_widget,
                "name": name_field,
                "operation": operation_field,
                "inputs": inputs_field,
                "type": type_field,
                "display": display_field,
            }
            remove_button.clicked.connect(lambda _checked=False: remove_calculated_row(row))
            for column, widget in enumerate((
                name_field,
                operation_field,
                inputs_field,
                type_field,
                display_field,
                remove_button,
            )):
                alignment = (
                    Qt.AlignmentFlag.AlignCenter
                    if widget is display_field
                    else Qt.AlignmentFlag(0)
                )
                row_layout.addWidget(widget, 0, column, alignment)
            row_layout.setColumnStretch(2, 1)
            calculated_rows.append(row)
            rows_layout.addWidget(row_widget)

        for definition in self.derived_channels:
            add_calculated_row(definition)

        add_button = QPushButton("Add Calculated Signal")
        add_button.clicked.connect(add_calculated_row)
        calculated_layout.addWidget(add_button, alignment=Qt.AlignmentFlag.AlignLeft)
        example = QLabel(
            "Examples: FC_CLUSTER = average of Fz, Cz, FC1, FC2; "
            "EOG_DIFF = EOG1 - EOG2."
        )
        example.setObjectName("mutedLabel")
        example.setWordWrap(True)
        calculated_layout.addWidget(example)

        note = QLabel(
            "Physical labels and types are used by the MMN recorder. Calculated "
            "signals are added only in this setup console, its QC reports, and "
            "saved setup recordings."
        )
        note.setObjectName("mutedLabel")
        note.setWordWrap(True)
        scroll_layout.addWidget(note)
        scroll_layout.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        dialog_layout.addWidget(buttons)

        def save_changes():
            try:
                names = [field.text() for field in name_fields]
                types = [field.currentText() for field in type_fields]
                calculated = []
                for row in calculated_rows:
                    calculated.append({
                        "name": row["name"].text(),
                        "operation": row["operation"].currentText(),
                        "inputs": [
                            value.strip()
                            for value in row["inputs"].text().split(",")
                            if value.strip()
                        ],
                        "type": row["type"].currentText(),
                    })
                hidden = [
                    name for name, visible in zip(names, display_fields)
                    if not visible.isChecked()
                ]
                hidden.extend(
                    definition["name"]
                    for definition, row in zip(calculated, calculated_rows)
                    if not row["display"].isChecked()
                )
                if self.quick:
                    names, types = validate_montage(names, types)
                    calculated = validate_derived_channels(calculated, names)
                    hidden = validate_hidden_channels(hidden, names, calculated)
                    loaded = dict(channel_names=names, channel_types=types, derived_channels=calculated,
                                  hidden_channels=hidden, filter_settings=self.filter_settings)
                else:
                    path = save_session_montage(
                        self.session_dir, names, types, calculated, hidden, self.filter_settings,
                        filename=self.montage_filename,
                        hardware_reference=self.hardware_reference,
                    )
                    loaded = load_session_montage(self.session_dir, filename=self.montage_filename)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                QMessageBox.critical(dialog, "Invalid montage", str(exc))
                return

            self.channel_names = list(loaded["channel_names"])
            self.channel_types = list(loaded["channel_types"])
            self.derived_channels = list(loaded["derived_channels"])
            self.hidden_channels = list(loaded["hidden_channels"])
            self.filter_settings = dict(loaded["filter_settings"])
            self.montage_var.set(self._montage_summary())
            self.current_metrics = []
            self._on_filter_toggle()
            self._rebuild_trace_axes()
            self._render_metrics_table()
            if not self.quick:
                self.check_status_var.set(f"Montage saved: {os.path.basename(path)}")
            dialog.accept()

        buttons.accepted.connect(save_changes)
        buttons.rejected.connect(dialog.reject)
        dialog.setStyleSheet(self.styleSheet())
        dialog.exec()

    def _start_recording(self):
        state = self.receiver.snapshot()
        if state.get("phase") != "connected" or not len(self.timestamps):
            QMessageBox.critical(self, "No signal", "Connect to the Portiloop stream first.")
            return
        if state.get("n_channels") != len(self.channel_names):
            QMessageBox.critical(
                self,
                "Channel mismatch",
                f"The stream has {state.get('n_channels')} channels; "
                f"the montage defines {len(self.channel_names)}.",
            )
            return
        if self.recording_chunks and self.recording_saved_path is None:
            discard = QMessageBox.question(
                self,
                "Unsaved recording",
                "Starting a new recording will discard the unsaved previous recording. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            ) == QMessageBox.StandardButton.Yes
            if not discard:
                return
        self.recording_chunks = []
        self.recording_timestamp_chunks = []
        self.recording_started_at = datetime.now(timezone.utc)
        self.recording_saved_path = None
        self.recording_active = True
        self.start_recording_button.setEnabled(False)
        self.stop_recording_button.setEnabled(True)
        self.save_recording_button.setEnabled(False)
        self.recording_status_var.set("Recording raw LSL samples...")

    def _stop_recording(self):
        if not self.recording_active:
            return
        self.recording_active = False
        self.start_recording_button.setEnabled(True)
        self.stop_recording_button.setEnabled(False)
        has_data = bool(self.recording_chunks)
        self.save_recording_button.setEnabled(has_data)
        if has_data:
            timestamps = np.concatenate(self.recording_timestamp_chunks)
            duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0
            self.recording_status_var.set(
                f"Recording stopped: {duration:.1f} s ready to save"
            )
        else:
            self.recording_status_var.set("Recording stopped: no samples received")

    def _save_recording(self):
        if self.recording_active:
            QMessageBox.warning(self, "Recording active", "Stop the recording before saving.")
            return False
        if not self.recording_chunks:
            QMessageBox.critical(self, "No recording", "There is no setup recording to save.")
            return False

        os.makedirs(self.session_dir, exist_ok=True)
        default_stamp = (
            self.recording_started_at or datetime.now(timezone.utc)
        ).strftime("%Y%m%d_%H%M%S")
        default_name = (
            f"{self.subject_id}_{self.session_id}_portiloop_setup_{default_stamp}.npz"
        )
        path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Portiloop setup recording",
            os.path.join(self.session_dir, default_name),
            "NumPy recording (*.npz)",
        )
        if not path:
            return False
        if not path.lower().endswith(".npz"):
            path += ".npz"

        data = np.concatenate(self.recording_chunks, axis=0)
        timestamps = np.concatenate(self.recording_timestamp_chunks)
        display_data = append_calculated_signals(
            data,
            self.channel_names,
            self.derived_channels,
        )
        state = self.receiver.snapshot()
        temporary_path = f"{path}.tmp.npz"
        np.savez_compressed(
            temporary_path,
            data=data,
            calculated_data=display_data[:, len(self.channel_names):],
            timestamps=timestamps,
            channel_names=np.asarray(self.channel_names),
            channel_types=np.asarray(self.channel_types),
            calculated_channel_names=np.asarray(
                [definition["name"] for definition in self.derived_channels]
            ),
            calculated_channel_types=np.asarray(
                [definition["type"] for definition in self.derived_channels]
            ),
            calculated_definitions_json=json.dumps(self.derived_channels),
            hidden_setup_channels=np.asarray(self.hidden_channels),
            display_filter_enabled=bool(self.filtered_var.get()),
            display_filter_settings_json=json.dumps(self.filter_settings),
            nominal_sample_rate_hz=float(state.get("fs", 0.0)),
            stream_name=str(state.get("stream_name", "")),
            source_id=str(state.get("source_id", "")),
            hardware_reference=self.hardware_reference,
            bias_location=BIAS_LOCATION,
            environment_id=self.environment_id,
            subject_id=self.subject_id,
            session_id=self.session_id,
            laptop_id=self.laptop_id,
            recorded_at_utc=(
                self.recording_started_at.isoformat()
                if self.recording_started_at is not None
                else ""
            ),
        )
        os.replace(temporary_path, path)
        self.recording_saved_path = path
        self.recording_status_var.set(f"Saved: {os.path.basename(path)}")
        return True

    def _reconnect(self):
        if self.active_check is not None or self.recording_active:
            QMessageBox.warning(
                self,
                "Acquisition in progress",
                "Finish the current check or recording before reconnecting.",
            )
            return
        self.receiver.stop()
        self.receiver = LSLReceiver(self.stream_name)
        self.data = np.empty((0, len(self.channel_names)), dtype=float)
        self.timestamps = np.empty(0, dtype=float)
        self.current_metrics = []
        self.axis_limits = [None] * len(self._display_channel_names())
        self.processing_generation += 1
        self.last_oscillation_end = None
        self.oscillations.reset("Waiting for EEG")
        for line in self.lines:
            line.set_data([], [])
        self.canvas.draw_idle()
        self.receiver.start()
        self.stream_status_var.set("Searching for Portiloop LSL stream...")
        self.data_status_var.set("Waiting for samples.")
        self.timing_warning_var.set("")

    def _drain_chunks(self):
        fs = self.receiver.snapshot().get("fs", 0.0)
        received_data = []
        received_timestamps = []
        while True:
            try:
                chunk, timestamps = self.receiver.chunks.get_nowait()
            except queue.Empty:
                break
            if chunk.ndim != 2 or chunk.shape[1] != len(self.channel_names):
                continue
            received_data.append(chunk)
            received_timestamps.append(timestamps)

        if not received_data:
            return

        new_data = np.concatenate(received_data, axis=0)
        new_timestamps = np.concatenate(received_timestamps)
        self.data = np.concatenate([self.data, new_data], axis=0)
        self.timestamps = np.concatenate([self.timestamps, new_timestamps])

        if self.active_check is not None:
            mask = new_timestamps >= self.active_check["start_timestamp"]
            if np.any(mask):
                self.check_chunks.append(new_data[mask])
                self.check_timestamp_chunks.append(new_timestamps[mask])

        if self.recording_active:
            self.recording_chunks.append(new_data.copy())
            self.recording_timestamp_chunks.append(new_timestamps.copy())

        if fs > 0 and len(self.timestamps):
            cutoff = self.timestamps[-1] - max(
                FILTER_CONTEXT_SECONDS + 2.0,
                PSD_SECONDS + 2.0,
            )
            keep = self.timestamps >= cutoff
            self.data = self.data[keep]
            self.timestamps = self.timestamps[keep]

    def _refresh(self):
        self._drain_chunks()
        state = self.receiver.snapshot()
        self._update_stream_status(state)
        live = (state["phase"] == "connected" and len(self.timestamps)
                and pylsl.local_clock() - self.timestamps[-1] < 2.)
        if not live and self.last_oscillation_end is not None:
            self.last_oscillation_end = None
            self.processing_generation += 1
            self.oscillations.reset("Waiting for EEG")
        self._collect_processing_result()
        self._submit_processing(state, live=live)
        self._update_active_check()
        self._update_recording_status()

    def _submit_processing(self, state: dict, *, live):
        if (
            self.processing_future is not None
            or len(self.timestamps) < 2
            or state.get("fs", 0.0) <= 0
        ):
            return
        now = time.monotonic()
        if now - self.last_processing_submit < PROCESSING_REFRESH_SEC:
            return

        compute_diagnostics = (
            now - self.last_diagnostic_submit >= DIAGNOSTIC_REFRESH_SEC
        )
        if compute_diagnostics:
            self.last_diagnostic_submit = now
        self.last_processing_submit = now
        generation = self.processing_generation
        oscillation_end = None
        if live:
            end = int(np.floor(self.timestamps[-1]))
            if self.last_oscillation_end is None or end > self.last_oscillation_end:
                oscillation_end = self.last_oscillation_end = end
        future = self.processing_executor.submit(
            process_signal_snapshot,
            self.data.copy(),
            self.timestamps.copy(),
            float(state["fs"]),
            list(self.channel_names),
            list(self.channel_types),
            [dict(definition) for definition in self.derived_channels],
            list(self.hidden_channels),
            bool(self.filtered_var.get()),
            dict(self.filter_settings),
            compute_diagnostics,
            oscillation_end,
            self.separate_spectra.isChecked(),
        )
        self.processing_future = (future, generation)

    def _collect_processing_result(self):
        if self.processing_future is None:
            return
        future, generation = self.processing_future
        if not future.done():
            return
        self.processing_future = None
        try:
            result = future.result()
        except Exception as exc:
            self.data_status_var.set(f"Signal processing error: {exc}")
            return
        if not result or generation != self.processing_generation:
            return

        self._apply_plot_result(result)
        if "metrics" in result:
            self.current_metrics = result["metrics"]
            self._render_metrics_table()
        if "psd" in result:
            self._apply_psd_result(result)
        if "oscillations" in result:
            self.oscillations.append(*result["oscillations"], physical_names=self.channel_names)

    def _update_stream_status(self, state: dict):
        phase = state["phase"]
        if phase == "searching":
            self.stream_status_var.set(f"Searching for '{self.stream_name}'...")
            self.timing_warning_var.set("")
            return
        if phase == "error":
            self.stream_status_var.set(f"Connection error: {state['error']}")
            self.data_status_var.set("Use Reconnect after the stream is available.")
            self.timing_warning_var.set("")
            return
        if phase != "connected":
            self.stream_status_var.set("Portiloop stream stopped.")
            self.timing_warning_var.set("")
            return

        fs = state["fs"]
        n_channels = state["n_channels"]
        channel_text = f"{n_channels} channels"
        if n_channels != len(self.channel_names):
            channel_text += f" (expected {len(self.channel_names)})"
        self.stream_status_var.set(
            f"Connected: {state['stream_name']}  |  {fs:.2f} Hz  |  {channel_text}"
        )

        if len(self.timestamps) >= 2:
            duration = self.timestamps[-1] - self.timestamps[0]
            effective_fs = (len(self.timestamps) - 1) / duration if duration > 0 else np.nan
            gaps = np.diff(self.timestamps)
            largest_gap_ms = float(np.max(gaps) * 1000.0) if len(gaps) else 0.0
            age = pylsl.local_clock() - self.timestamps[-1]
            self.data_status_var.set(
                f"Effective {effective_fs:.2f} Hz  |  largest gap {largest_gap_ms:.1f} ms"
                f"  |  sample age {age:.2f} s"
            )
            if (
                duration >= 3.0
                and fs > 0
                and abs(effective_fs - fs) / fs > 0.01
            ):
                self.timing_warning_var.set(
                    f"SAMPLING-RATE MISMATCH: LSL declares {fs:.2f} Hz but "
                    f"{effective_fs:.2f} samples/s are arriving. ERP time and frequency "
                    "axes will be wrong unless timestamp timing is used. Check the "
                    "Portiloop LSL stream configuration before recording."
                )
            else:
                self.timing_warning_var.set("")

    def _apply_plot_result(self, result: dict):
        plot_data = result["plot_data"]
        plot_timestamps = result["plot_timestamps"]
        if plot_data.ndim != 2 or plot_data.shape[1] != len(self.lines):
            return
        for index, (axis, line) in enumerate(zip(self.axes, self.lines)):
            values = plot_data[:, index]
            line.set_data(plot_timestamps, values)
            limits = adaptive_axis_limits(
                values,
                self.axis_limits[index],
                shrink_fraction=AXIS_SHRINK_FRACTION,
                center_fraction=AXIS_CENTER_FRACTION,
            )
            if limits is not None:
                smooth_center, smooth_half_range = limits
                self.axis_limits[index] = limits
                axis.set_ylim(
                    smooth_center - smooth_half_range,
                    smooth_center + smooth_half_range,
                )
        self.canvas.draw_idle()

    def _apply_psd_result(self, result: dict):
        psd = result["psd"]
        frequencies = psd["frequencies"]
        spectra = psd["spectra"]
        display_names = result["display_names"]
        display_types = result["display_types"]
        state = self.receiver.snapshot()
        fs = float(state.get("fs", 0.0))
        if fs <= 0 or spectra.shape[1] != len(display_names):
            return
        max_frequency = min(100.0, fs * 0.49)
        frequency_mask = (frequencies >= 0.5) & (frequencies <= max_frequency)

        groups = [
            ("EEG channels", [i for i, kind in enumerate(display_types) if kind == "eeg"]),
            (
                "Other channels",
                [i for i, kind in enumerate(display_types) if kind != "eeg"],
            ),
        ]
        if "background" in psd:
            eeg = groups[0][1]
            for axis, key, title in zip(self.psd_axes, ("excess", "background"), ("Periodic excess", "Aperiodic 1/f")):
                axis.clear()
                for index in eeg:
                    mask = frequency_mask & np.isfinite(psd[key][:, index])
                    values = psd[key][mask, index]
                    axis.plot(frequencies[mask], values, lw=1.1, label=display_names[index])
                axis.set(xlim=(1., min(55., max_frequency)), ylabel="Raw units²/Hz",
                         title=f"{title} | {psd['basis']} {psd['duration']:.0f} s")
                if key == "background" and any(np.any(line.get_ydata() > 0) for line in axis.lines):
                    axis.set_yscale("log")
                if not any(len(line.get_ydata()) for line in axis.lines):
                    axis.text(.5, .5, "No available EEG fit", transform=axis.transAxes, ha="center")
                else:
                    axis.legend(fontsize=8, ncol=min(4, len(eeg)))
                axis.grid(alpha=.25)
            self.psd_axes[-1].set_xlabel("Frequency (Hz)")
            self._style_figures(theme_colors())
            return
        for axis, (title, indices) in zip(self.psd_axes, groups):
            axis.clear()
            for index in indices:
                axis.semilogy(
                    frequencies[frequency_mask],
                    np.maximum(spectra[frequency_mask, index], np.finfo(float).tiny),
                    linewidth=1.1,
                    label=display_names[index],
                )
            axis.axvline(60.0, color="#b42318", linestyle="--", linewidth=0.9)
            axis.set_xlim(0.5, max_frequency)
            axis.set_ylabel("Raw units²/Hz")
            axis.set_title(
                f"{title} - {psd['basis']} {psd['duration']:.0f} s"
            )
            axis.grid(True, which="both", alpha=0.25)
            if indices:
                axis.legend(fontsize=8, ncol=min(4, len(indices)))
        self.psd_axes[-1].set_xlabel("Frequency (Hz)")
        self._style_figures(theme_colors())
        self.psd_canvas.draw_idle()

    def _update_recording_status(self):
        if not self.recording_active or not self.recording_timestamp_chunks:
            return
        first = self.recording_timestamp_chunks[0][0]
        last = self.recording_timestamp_chunks[-1][-1]
        self.recording_status_var.set(f"Recording raw LSL samples: {last - first:.1f} s")

    @staticmethod
    def _format_ratio(value) -> str:
        return "-" if value is None or not np.isfinite(value) else f"{value:.2f}"

    @staticmethod
    def _format_range(value) -> str:
        return "-" if value is None or not np.isfinite(value) else f"{value:.3g}"

    def _render_metrics_table(self):
        self.metrics_table.setRowCount(len(self.current_metrics))
        colors = theme_colors()
        status_colors = {
            "OK": colors["success"],
            "CHECK": colors["warning"],
            "BAD": colors["danger"],
            "WAIT": colors["muted"],
        }
        global_flags = 0
        for row_index, metric in enumerate(self.current_metrics):
            status = metric.get("status", "WAIT")
            reason = metric.get("reason", status)
            if status in {"CHECK", "BAD"}:
                global_flags += 1
            values = (
                metric["channel"],
                metric.get("type", ""),
                reason,
                self._format_range(metric.get("peak_to_peak_uV")),
                self._format_ratio(metric.get("drift_ratio")),
                self._format_ratio(metric.get("line_60hz_ratio")),
                self._format_ratio(metric.get("high_frequency_ratio")),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(QColor(status_colors.get(status, colors["muted"])))
                self.metrics_table.setItem(row_index, column, item)

        self._resize_metrics_table()

        if global_flags >= 4:
            self.global_warning_var.set(
                "Several channels are affected. Check REF, BIAS OUT, the common cable, "
                "and nearby electrical noise before adjusting individual electrodes."
            )
        else:
            self.global_warning_var.set("")

    def _resize_metrics_table(self):
        """Show every channel row and leave scrolling to the diagnostics panel."""
        height = self.metrics_table.horizontalHeader().height()
        height += sum(
            self.metrics_table.rowHeight(row)
            for row in range(self.metrics_table.rowCount())
        )
        height += 2 * self.metrics_table.frameWidth() + 2
        self.metrics_table.setFixedHeight(max(56, height))

    def _start_check(self, mode: str):
        if self.active_check is not None:
            return
        state = self.receiver.snapshot()
        if state.get("phase") != "connected" or not len(self.timestamps):
            QMessageBox.critical(
                self,
                "No signal",
                "Connect to the Portiloop stream before starting a check.",
            )
            return
        if state.get("n_channels") != len(self.channel_names):
            QMessageBox.critical(
                self,
                "Channel mismatch",
                f"The stream has {state.get('n_channels')} channels; "
                f"this montage requires {len(self.channel_names)}.",
            )
            return

        definition = CHECK_DEFINITIONS[mode]
        self.active_check = {
            "mode": mode,
            "label": definition["label"],
            "duration": definition["duration"],
            "instruction": definition["instruction"],
            "start_timestamp": float(self.timestamps[-1]),
        }
        self.check_chunks = []
        self.check_timestamp_chunks = []
        for button in self.check_buttons.values():
            button.setEnabled(False)
        self._update_active_check()

    def _update_active_check(self):
        if self.active_check is None:
            return
        if not len(self.timestamps):
            return
        elapsed = max(0.0, float(self.timestamps[-1] - self.active_check["start_timestamp"]))
        remaining = max(0.0, self.active_check["duration"] - elapsed)
        self.check_status_var.set(
            f"{self.active_check['label']}: {remaining:.0f} s remaining\n"
            f"{self.active_check['instruction']}"
        )
        if elapsed >= self.active_check["duration"]:
            self._finish_check()

    def _finish_check(self):
        if self.active_check is None:
            return
        state = self.receiver.snapshot()
        mode = self.active_check["mode"]
        data = (
            np.concatenate(self.check_chunks, axis=0)
            if self.check_chunks
            else np.empty((0, len(self.channel_names)))
        )
        timestamps = (
            np.concatenate(self.check_timestamp_chunks)
            if self.check_timestamp_chunks
            else np.empty(0)
        )
        display_data = append_calculated_signals(
            data,
            self.channel_names,
            self.derived_channels,
        )
        all_names = self.channel_names + [
            definition["name"] for definition in self.derived_channels
        ]
        hidden = {name.casefold() for name in self.hidden_channels}
        display_indices = [
            index for index, name in enumerate(all_names)
            if name.casefold() not in hidden
        ]
        display_data = display_data[:, display_indices]
        display_names = self._display_channel_names()
        display_types = self._display_channel_types()
        if self.filtered_var.get() and len(display_data):
            display_data = display_filter(
                display_data,
                state["fs"],
                self.filter_settings,
            )
        analysis_end = (
            timestamps[-1] - FILTER_EDGE_GUARD_SECONDS
            if self.filtered_var.get() and len(timestamps)
            else timestamps[-1] if len(timestamps) else 0.0
        )
        metric_mask = (
            (timestamps >= analysis_end - METRIC_SECONDS)
            & (timestamps <= analysis_end)
        )
        drift_mask = (
            (timestamps >= analysis_end - DRIFT_METRIC_SECONDS)
            & (timestamps <= analysis_end)
        )
        metrics = (
            compute_channel_metrics(
                display_data[metric_mask],
                state["fs"],
                display_names,
                display_types,
                drift_data=display_data[drift_mask],
                filter_applied=bool(self.filtered_var.get()),
                filter_settings=self.filter_settings,
            )
            if len(data)
            else []
        )

        result = {
            "check": mode,
            "label": self.active_check["label"],
            "duration_sec": (
                float(timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
            ),
            "sample_count": int(len(data)),
            "channel_metrics": serialize_metrics(metrics),
            "derived": self._derived_check_metrics(data, state["fs"]),
        }
        self.check_results.append(result)
        self.report_dirty = True

        summary = self._check_summary(result)
        self.check_status_var.set(
            f"{self.active_check['label']} complete. {summary}"
        )
        self.active_check = None
        self.check_chunks = []
        self.check_timestamp_chunks = []
        for button in self.check_buttons.values():
            button.setEnabled(True)

    def _derived_check_metrics(self, data: np.ndarray, fs: float) -> dict:
        if len(data) < 4:
            return {}
        result = {}
        eog_indices = [
            index
            for index, channel_type in enumerate(self.channel_types)
            if channel_type == "eog"
        ]
        if len(eog_indices) >= 2:
            eog_difference = data[:, eog_indices[0]] - data[:, eog_indices[1]]
            eog_low, eog_high = np.percentile(eog_difference, [1.0, 99.0])
            result["eog_difference_p1_p99"] = float(eog_high - eog_low)
            result["eog_channels"] = [
                self.channel_names[eog_indices[0]],
                self.channel_names[eog_indices[1]],
            ]

        pz_index = next(
            (
                index
                for index, name in enumerate(self.channel_names)
                if name.casefold() == "pz"
            ),
            None,
        )
        if pz_index is not None:
            pz = data[:, pz_index]
            pz_alpha = band_power(pz, fs, 8.0, min(13.0, fs * 0.45))
            pz_broadband = band_power(pz, fs, 4.0, min(30.0, fs * 0.45))
            alpha_fraction = safe_ratio(pz_alpha, pz_broadband)
            result["pz_alpha_fraction"] = (
                alpha_fraction if np.isfinite(alpha_fraction) else None
            )
        return result

    def _latest_check(self, mode: str):
        for result in reversed(self.check_results):
            if result["check"] == mode:
                return result
        return None

    def _check_summary(self, result: dict) -> str:
        derived = result.get("derived", {})
        if result["check"] == "quiet":
            flagged = sum(
                row.get("status") in {"CHECK", "BAD"}
                for row in result["channel_metrics"]
            )
            return f"{flagged} channel(s) flagged for review."
        if result["check"] == "blink":
            value = derived.get("eog_difference_p1_p99")
            if value is None:
                return "Assign at least two channels the EOG type to evaluate blink response."
            quiet = self._latest_check("quiet")
            quiet_value = quiet.get("derived", {}).get("eog_difference_p1_p99") if quiet else None
            if value is not None and quiet_value and quiet_value > 0:
                return f"EOG difference response was {value / quiet_value:.1f}x the quiet range."
            return "EOG difference response recorded."
        if result["check"] == "eyes_closed":
            value = derived.get("pz_alpha_fraction")
            if value is None:
                return "A channel named Pz is required for the posterior alpha comparison."
            quiet = self._latest_check("quiet")
            quiet_value = quiet.get("derived", {}).get("pz_alpha_fraction") if quiet else None
            if value is not None and quiet_value and quiet_value > 0:
                return f"Pz alpha fraction was {value / quiet_value:.1f}x the quiet check."
            return "Pz alpha fraction recorded; this is supportive, not pass/fail."
        return "Check recorded."

    def _stream_report(self) -> dict:
        state = self.receiver.snapshot()
        report = {
            "requested_name": self.stream_name,
            "connected_name": state.get("stream_name"),
            "source_id": state.get("source_id"),
            "nominal_sample_rate_hz": state.get("fs"),
            "channel_count": state.get("n_channels"),
            "stream_labels": state.get("stream_labels"),
        }
        if len(self.timestamps) >= 2:
            duration = float(self.timestamps[-1] - self.timestamps[0])
            report["recent_effective_sample_rate_hz"] = (
                float((len(self.timestamps) - 1) / duration) if duration > 0 else None
            )
            gaps = np.diff(self.timestamps)
            report["recent_largest_gap_ms"] = (
                float(np.max(gaps) * 1000.0) if len(gaps) else None
            )
        return report

    def _save_report(self):
        state = self.receiver.snapshot()
        if state.get("phase") != "connected":
            QMessageBox.critical(self, "No signal", "A connected Portiloop stream is required.")
            return
        if not self.current_metrics:
            QMessageBox.critical(
                self,
                "Not enough data",
                "Wait for at least two seconds of signal.",
            )
            return

        os.makedirs(self.session_dir, exist_ok=True)
        created = datetime.now(timezone.utc)
        stamp = created.strftime("%Y%m%d_%H%M%S_%f")
        base = os.path.join(self.session_dir, f"setup_quality_{stamp}")
        json_path = f"{base}.json"
        csv_path = f"{base}_channels.csv"
        png_path = f"{base}_traces.png"
        psd_png_path = f"{base}_psd.png"

        report = {
            "environment_id": self.environment_id,
            "subject_id": self.subject_id,
            "session_id": self.session_id,
            "laptop_id": self.laptop_id,
            "created_at_utc": created.isoformat(),
            "montage": {
                "channel_names": self.channel_names,
                "channel_types": self.channel_types,
                "derived_channels": self.derived_channels,
                "hidden_channels": self.hidden_channels,
                "hardware_reference": self.hardware_reference,
                "bias_location": BIAS_LOCATION,
            },
            "display_filter": {
                "enabled": bool(self.filtered_var.get()),
                **self.filter_settings,
                "metric_window_sec": METRIC_SECONDS,
                "drift_window_sec": DRIFT_METRIC_SECONDS,
            },
            "interpretation": (
                "Waveform-based signal plausibility only; no electrode impedance "
                "or contact resistance was measured."
            ),
            "stream": self._stream_report(),
            "current_channel_metrics": serialize_metrics(self.current_metrics),
            "guided_checks": self.check_results,
            "artifacts": {
                "channel_csv": os.path.basename(csv_path),
                "trace_image": os.path.basename(png_path),
                "psd_image": os.path.basename(psd_png_path),
            },
        }

        with open(json_path, "w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2)

        metric_rows = serialize_metrics(self.current_metrics)
        fieldnames = sorted({key for row in metric_rows for key in row})
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metric_rows)

        self.figure.savefig(png_path, dpi=160, bbox_inches="tight")
        self.psd_figure.savefig(psd_png_path, dpi=160, bbox_inches="tight")
        self.report_dirty = False
        self.check_status_var.set(
            f"QC report saved: {os.path.basename(json_path)}"
        )
        QMessageBox.information(
            self,
            "QC report saved",
            f"Saved waveform metrics, guided checks, trace image, and PSD to:\n"
            f"{self.session_dir}",
        )

    def _prepare_close(self) -> bool:
        if self.recording_active:
            self._stop_recording()
        if self.recording_chunks and self.recording_saved_path is None:
            save_recording = QMessageBox.question(
                self,
                "Unsaved recording",
                "The setup recording has not been saved. Save it before closing?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            ) == QMessageBox.StandardButton.Yes
            if save_recording and not self._save_recording():
                return False
        if self.report_dirty:
            save_first = QMessageBox.question(
                self,
                "Unsaved checks",
                "Guided checks have not been saved. Save a QC report before closing?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            ) == QMessageBox.StandardButton.Yes
            if save_first:
                self._save_report()
                if self.report_dirty:
                    return False
        self.refresh_timer.stop()
        self.receiver.stop()
        self.processing_executor.shutdown(wait=False)
        return True

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._prepare_close():
            event.accept()
        else:
            event.ignore()


def show_dependency_error(error_text: str):
    message = (
        "The Portiloop setup monitor cannot start because a dependency is missing:\n\n"
        f"{error_text}\n\n"
        "Install the project environment, then launch the console from that environment."
    )
    print(message)
    QMessageBox.critical(None, "Missing dependency", message)


def prompt_session_ids(environment_id: str = "", subject_id: str = "", session_id: str = "01"):
    """Collect session identifiers when the setup monitor is launched directly."""
    dialog = QDialog()
    dialog.setWindowTitle("Portiloop Setup - Session")
    dialog.resize(440, 285)
    dialog.setModal(True)
    layout = QVBoxLayout(dialog)

    title = QLabel("Portiloop Signal Check")
    title.setObjectName("pageTitle")
    layout.addWidget(title)

    form = QGridLayout()
    environment_field = QLineEdit(environment_id)
    subject_field = QLineEdit(subject_id)
    session_field = QLineEdit(session_id or "01")
    for row, (label, field) in enumerate((
        ("Environment ID", environment_field),
        ("Subject ID", subject_field),
        ("Session ID", session_field),
    )):
        form.addWidget(QLabel(label), row, 0)
        form.addWidget(field, row, 1)
    form.setColumnStretch(1, 1)
    layout.addLayout(form)
    layout.addStretch(1)

    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Open
        | QDialogButtonBox.StandardButton.Cancel
    )
    open_button = buttons.button(QDialogButtonBox.StandardButton.Open)
    open_button.setText("Open Signal Check")
    layout.addWidget(buttons)
    result = None

    def launch():
        nonlocal result
        try:
            result = (
                clean_identifier(environment_field.text()),
                clean_identifier(subject_field.text()),
                clean_identifier(session_field.text()),
            )
        except ValueError as exc:
            QMessageBox.critical(dialog, "Invalid IDs", str(exc))
            return
        dialog.accept()

    buttons.accepted.connect(launch)
    buttons.rejected.connect(dialog.reject)
    colors = theme_colors()
    dialog.setStyleSheet(stylesheet(colors) + portiloop_stylesheet(colors))
    environment_field.setFocus()
    dialog.exec()
    return result


def main():
    parser = argparse.ArgumentParser(description="FatigueMMN Portiloop signal setup monitor.")
    parser.add_argument("--database-dir", default=requested_database_dir(script_dir=SCRIPT_DIR))
    parser.add_argument("--environment-id", default="")
    parser.add_argument("--subject-id", default="")
    parser.add_argument("--session-id", default="")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--laptop-id", default=platform.node() or "Computer")
    parser.add_argument("--stream-name", default=TARGET_LSL_STREAM)
    parser.add_argument("--quick", action="store_true", help="Live EEG monitor without recording IDs or saving.")
    parser.add_argument("--console-settings", default=DEFAULT_CONSOLE_SETTINGS, help=argparse.SUPPRESS)
    parser.add_argument("--fallback-montage", type=json.loads, help=argparse.SUPPRESS)
    args = parser.parse_args()

    qt_app = QApplication.instance() or QApplication(sys.argv)
    qt_app.setApplicationName("FatigueMMN Portiloop Setup")
    if DEPENDENCY_ERROR is not None:
        show_dependency_error(DEPENDENCY_ERROR)
        raise SystemExit(1)

    environment_id = args.environment_id
    subject_id = args.subject_id
    session_id = args.session_id
    if not args.quick and (not environment_id or not subject_id or not session_id):
        identifiers = prompt_session_ids(environment_id, subject_id, session_id or "01")
        if identifiers is None:
            return
        environment_id, subject_id, session_id = identifiers

    window = PortiloopSetupWindow(
        args.database_dir,
        environment_id,
        subject_id,
        session_id,
        args.stream_name,
        args.laptop_id,
        quick=args.quick,
        console_settings=args.console_settings,
        fallback_montage=args.fallback_montage,
    )
    window.show()
    raise SystemExit(qt_app.exec())


if __name__ == "__main__":
    main()
