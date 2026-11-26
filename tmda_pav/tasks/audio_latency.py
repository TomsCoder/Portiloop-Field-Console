# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Measure software-trigger to Portiloop electrical-loopback latency."""

from __future__ import annotations

from tmda_pav.experiment.parameters import add_parameter_argument, parse_task_arguments, preserve_task_parameters

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pylsl
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QCloseEvent, QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from tmda_pav.analysis.audio_latency import (
    compute_latency_spectrogram,
    detect_filtered_transient,
    detect_sustained_broadband_signal,
    extract_aligned_erp,
    filter_latency_signal,
    save_latency_summary_figure,
    summarize_latency,
)
from tmda_pav.audio.output import (
    audio_volume_factor,
    configure_psychopy_audio,
    requested_audio_device,
    requested_audio_library,
    requested_audio_volume_pct,
)
from tmda_pav.audio.stimuli import make_noise_burst
from tmda_pav.config.database import requested_database_dir, session_directory
from tmda_pav.config.laptop import (
    laptop_latency_file,
    laptop_latency_runs_directory,
)
from tmda_pav.config.montage import (
    TARGET_LSL_STREAM,
    load_recording_montage,
)
from tmda_pav.recording.montage import preserve_run_montage
from tmda_pav.experiment.session import clean_identifier
from tmda_pav.experiment.progress import (
    configure_task_plan,
    initialize_task_state,
    load_task_state,
    mark_task_abandoned,
    mark_task_completed,
    mark_task_interrupted,
    update_task_progress,
)
from tmda_pav.experiment.task_session import (
    atomic_write_csv,
    atomic_write_json,
    build_task_run_name,
    clean_optional_suffix,
    find_resumable_task_run,
    next_task_iteration,
    read_csv_rows,
)
from tmda_pav.recording.continuous import ContinuousLSLRecorder


REQUESTED_AUDIO_DEVICE = requested_audio_device()
REQUESTED_AUDIO_LIBRARY = requested_audio_library()
REQUESTED_AUDIO_VOLUME_PCT = requested_audio_volume_pct()
sound = None


DEFAULT_TRIAL_COUNT = 100
DEFAULT_TRIALS_PER_BLOCK = 10
DEFAULT_TIMEOUT_SEC = 10.0
DEFAULT_PULSE_LEVEL_PCT = 0.1
DEFAULT_MINIMUM_THRESHOLD = 1.0
FS_AUDIO = 44100.0
DEFAULT_PULSE_DURATION_SEC = 1.000
ERP_PRE_SEC = 0.20
ERP_POST_SEC = 1.25
TRANSIENT_SEARCH_SEC = 0.080
BASELINE_GUARD_SEC = 0.02
THRESHOLD_SIGMA = 8.0
LATENCY_FILTER_LOW_HZ = 1.0
LATENCY_FILTER_HIGH_HZ = 40.0
INTER_TRIAL_SEC = 0.40
STARTUP_BASELINE_SEC = 1.0
TIMER_INTERVAL_MS = 25
EVENT_CODES = {
    "CALIBRATION_START": 1,
    "AUDIO_TRIGGER": 2,
    "ELECTRICAL_ONSET": 4,
    "AUDIO_TIMEOUT": 8,
    "CALIBRATION_END": 16,
    "CALIBRATION_ABORTED": 32,
    "ELECTRICAL_OFFSET": 64,
    "ELECTRICAL_PEAK": 128,
}
TRIAL_FIELDS = [
    "trial_index",
    "attempt_index",
    "outcome",
    "detection_mode",
    "detection_method",
    "audio_trigger_lsl",
    "transient_start_lsl",
    "electrical_onset_lsl",
    "electrical_offset_lsl",
    "transient_peak_lsl",
    "delay_ms",
    "transient_peak_delay_ms",
    "transient_polarity",
    "signal_duration_ms",
    "pulse_level_pct",
    "stimulus_duration_sec",
    "filter_low_hz",
    "filter_high_hz",
    "channel",
    "selected_channel",
    "source_channel_index",
    "contributing_channels",
    "baseline_median",
    "baseline_robust_sd",
    "detection_threshold",
    "slope_threshold",
    "peak_deviation",
]


def _filter_label(low_hz: float, high_hz: float) -> str:
    low = float(low_hz)
    high = float(high_hz)
    if low <= 0.0 and high <= 0.0:
        return "Unfiltered"
    if low <= 0.0:
        return f"Low-pass {high:g} Hz"
    if high <= 0.0:
        return f"High-pass {low:g} Hz"
    return f"{low:g}-{high:g} Hz"


def build_parser(script_dir: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure laptop audio-output latency with Portiloop loopback."
    )
    parser.add_argument("--database-dir", default=requested_database_dir(script_dir=script_dir))
    parser.add_argument("--environment-id", default="")
    parser.add_argument("--subject-id", default="")
    parser.add_argument("--session-id", default="")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--laptop-id", required=True)
    parser.add_argument("--audio-device", default=REQUESTED_AUDIO_DEVICE)
    parser.add_argument("--audio-library", default=REQUESTED_AUDIO_LIBRARY)
    parser.add_argument("--audio-volume-pct", type=float, default=REQUESTED_AUDIO_VOLUME_PCT)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIAL_COUNT)
    parser.add_argument("--trials-per-block", type=int, default=DEFAULT_TRIALS_PER_BLOCK)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--stimulus-duration-sec",
        type=float,
        default=DEFAULT_PULSE_DURATION_SEC,
    )
    parser.add_argument(
        "--detection-mode",
        choices=("automatic", "transient", "broadband"),
        default="automatic",
    )
    parser.add_argument("--filter-low-hz", type=float, default=LATENCY_FILTER_LOW_HZ)
    parser.add_argument("--filter-high-hz", type=float, default=LATENCY_FILTER_HIGH_HZ)
    parser.add_argument("--channel", default="")
    parser.add_argument("--pulse-level-pct", type=float, default=DEFAULT_PULSE_LEVEL_PCT)
    parser.add_argument("--minimum-threshold", type=float, default=DEFAULT_MINIMUM_THRESHOLD)
    parser.add_argument("--stream-name", default=TARGET_LSL_STREAM)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume the newest unfinished calibration for this laptop.",
    )
    add_parameter_argument(parser)
    return parser


def _atomic_save_npz(path: str, **arrays) -> None:
    temporary_path = f"{path}.tmp.npz"
    np.savez_compressed(temporary_path, **arrays)
    os.replace(temporary_path, path)


class GainRetryDialog(QDialog):
    """Show the missed response and let the operator retry at a new burst level."""

    def __init__(
        self,
        times_sec,
        raw_values,
        filtered_values,
        current_level_pct: float,
        filter_low_hz: float,
        filter_high_hz: float,
        parent=None,
    ):
        super().__init__(parent)
        self.action = "abort"
        self.setWindowTitle("Electrical onset not detected")
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        warning = QLabel(
            "Neither the requested transient nor sustained-signal detector found a valid "
            "response in the fixed trial window. Inspect the connection and traces before "
            "increasing the pink-noise level."
        )
        warning.setWordWrap(True)
        layout.addWidget(warning)

        figure = Figure(figsize=(7, 3.5), dpi=100, constrained_layout=True)
        canvas = FigureCanvasQTAgg(figure)
        axis, spectrum_axis = figure.subplots(1, 2)
        times_ms = np.asarray(times_sec) * 1000.0
        axis.plot(
            times_ms,
            raw_values,
            color="#8A9199",
            linewidth=0.7,
            alpha=0.55,
            label="Raw",
        )
        axis.plot(
            times_ms,
            filtered_values,
            color="#245C83",
            linewidth=1.2,
            label=_filter_label(filter_low_hz, filter_high_hz),
        )
        axis.axvline(0.0, color="#B42318", linestyle="--", linewidth=1.0)
        axis.set_xlim(float(times_ms[0]), float(times_ms[-1]))
        axis.set_xlabel("Time from sound trigger (ms)")
        axis.set_ylabel("Amplitude (uV)")
        axis.set_title("Recorded single-trial response", loc="left")
        axis.grid(alpha=0.2)
        axis.legend(loc="upper right", fontsize=8)
        time_frequency = compute_latency_spectrogram(raw_values, times_sec)
        frequencies = time_frequency["frequencies_hz"]
        spectrogram_times = time_frequency["times_sec"]
        if len(frequencies) and len(spectrogram_times):
            image = spectrum_axis.pcolormesh(
                spectrogram_times * 1000.0,
                frequencies,
                time_frequency["power_db"],
                shading="auto",
                cmap="magma",
            )
            figure.colorbar(image, ax=spectrum_axis, label="Power (dB uV^2/Hz)")
        spectrum_axis.axvline(0.0, color="#B42318", linestyle="--", linewidth=1.0)
        if filter_low_hz > 0.0:
            spectrum_axis.axhline(
                filter_low_hz,
                color="#3977A8",
                linestyle="--",
                linewidth=0.9,
            )
        if filter_high_hz > 0.0:
            spectrum_axis.axhline(
                filter_high_hz,
                color="#5B9A6F",
                linestyle="--",
                linewidth=0.9,
            )
        spectrum_axis.set_title("Raw signal spectrogram", loc="left")
        spectrum_axis.set_xlabel("Time from sound trigger (ms)")
        spectrum_axis.set_ylabel("Frequency (Hz)")
        spectrum_axis.grid(alpha=0.2)
        layout.addWidget(canvas, 1)

        level_row = QHBoxLayout()
        level_row.addWidget(QLabel("Retry pink-noise amplitude"))
        self.level_spin = QDoubleSpinBox()
        self.level_spin.setRange(0.01, 100.0)
        self.level_spin.setDecimals(2)
        self.level_spin.setSingleStep(0.5)
        self.level_spin.setValue(min(100.0, max(0.01, current_level_pct * 2.0)))
        self.level_spin.setSuffix("% digital full scale")
        level_row.addWidget(self.level_spin)
        level_row.addStretch(1)
        layout.addLayout(level_row)

        safety = QLabel(
            "Do not increase the level while a participant is connected. Large audio "
            "voltages can saturate or damage an EEG input without suitable attenuation."
        )
        safety.setWordWrap(True)
        safety.setStyleSheet("color: #B42318; font-weight: 600;")
        layout.addWidget(safety)

        buttons = QHBoxLayout()
        retry_button = QPushButton("Retry trial")
        skip_button = QPushButton("Skip trial")
        abort_button = QPushButton("Abort calibration")
        buttons.addWidget(retry_button)
        buttons.addWidget(skip_button)
        buttons.addStretch(1)
        buttons.addWidget(abort_button)
        layout.addLayout(buttons)
        retry_button.clicked.connect(lambda: self._finish("retry"))
        skip_button.clicked.connect(lambda: self._finish("skip"))
        abort_button.clicked.connect(lambda: self._finish("abort"))

    def _finish(self, action: str) -> None:
        self.action = action
        self.accept()


class AudioLatencyWindow(QMainWindow):
    """Qt controller for repeated playback and real-time onset detection."""

    def __init__(
        self,
        *,
        recorder: ContinuousLSLRecorder,
        output_dir: str,
        current_calibration_path: str,
        laptop_id: str,
        audio_device: str,
        audio_library: str,
        audio_volume_pct: float,
        channel_names: list[str],
        trial_count: int,
        timeout_sec: float,
        trials_per_block: int = DEFAULT_TRIALS_PER_BLOCK,
        resumed: bool = False,
        initial_channel: str = "",
        initial_filter_low_hz: float = LATENCY_FILTER_LOW_HZ,
        initial_filter_high_hz: float = LATENCY_FILTER_HIGH_HZ,
        initial_stimulus_duration_sec: float = DEFAULT_PULSE_DURATION_SEC,
        initial_detection_mode: str = "automatic",
        initial_pulse_level_pct: float = DEFAULT_PULSE_LEVEL_PCT,
        initial_minimum_threshold: float = DEFAULT_MINIMUM_THRESHOLD,
    ):
        super().__init__()
        self.recorder = recorder
        self.output_dir = output_dir
        self.current_calibration_path = current_calibration_path
        self.laptop_id = laptop_id
        self.audio_device = audio_device
        self.audio_library = audio_library
        self.audio_volume_pct = float(audio_volume_pct)
        self.channel_names = list(channel_names)
        self.requested_trials = int(trial_count)
        self.timeout_sec = float(timeout_sec)
        self.trials_per_block = int(trials_per_block)
        self.resumed = bool(resumed)
        self.trials_path = os.path.join(output_dir, "audio_latency_trials.csv")
        self.erps_path = os.path.join(output_dir, "audio_latency_erps.npz")
        self.summary_path = os.path.join(output_dir, "audio_latency_summary.json")
        self.figure_path = os.path.join(output_dir, "audio_latency_summary.png")
        self.raw_stem = "audio_latency"
        self.stimulus_duration_sec = float(initial_stimulus_duration_sec)
        self.response_post_sec = max(
            ERP_POST_SEC,
            self.stimulus_duration_sec + 0.25,
        )
        self.initial_detection_mode = str(initial_detection_mode)
        self.initial_pulse_level_pct = float(initial_pulse_level_pct)
        self.initial_minimum_threshold = float(initial_minimum_threshold)
        self.erp_times_sec = np.linspace(
            -ERP_PRE_SEC,
            self.response_post_sec,
            int(round((ERP_PRE_SEC + self.response_post_sec) * recorder.nominal_rate)) + 1,
        )
        self.rows: list[dict] = []
        self.erps: list[np.ndarray] = []
        self.raw_erps: list[np.ndarray] = []
        if self.resumed:
            self.rows = read_csv_rows(self.trials_path)
            for row in self.rows:
                row["trial_index"] = int(row["trial_index"])
                row["attempt_index"] = int(row["attempt_index"])
                for field in (
                    "audio_trigger_lsl",
                    "transient_start_lsl",
                    "electrical_onset_lsl",
                    "electrical_offset_lsl",
                    "transient_peak_lsl",
                    "delay_ms",
                    "transient_peak_delay_ms",
                    "signal_duration_ms",
                    "pulse_level_pct",
                    "stimulus_duration_sec",
                    "filter_low_hz",
                    "filter_high_hz",
                    "baseline_median",
                    "baseline_robust_sd",
                    "detection_threshold",
                    "slope_threshold",
                    "peak_deviation",
                    "source_channel_index",
                ):
                    value = row.get(field)
                    row[field] = None if value in (None, "") else float(value)
            try:
                with np.load(self.erps_path, allow_pickle=False) as saved_erps:
                    self.erp_times_sec = saved_erps["erp_times_sec"].copy()
                    self.response_post_sec = float(self.erp_times_sec[-1])
                    self.erps = [row.copy() for row in saved_erps["erps"]]
                    raw_erps = saved_erps.get("raw_erps", saved_erps["erps"])
                    self.raw_erps = [row.copy() for row in raw_erps]
            except (FileNotFoundError, KeyError, OSError, ValueError):
                self.rows = []
                self.erps = []
                self.raw_erps = []
        state = load_task_state(self.output_dir) or {}
        completed_trials = min(
            int(state.get("completed_units", 0)),
            self.requested_trials,
        )
        if self.resumed and completed_trials and (
            not self.rows or len(self.rows) != len(self.erps)
        ):
            raise RuntimeError(
                "The interrupted latency run has incomplete trial checkpoint files. "
                "Its raw SQLite recording is preserved; start a new calibration for collection."
            )
        self.trial_number = completed_trials + 1
        self.attempt_number = 0
        self.phase = "idle"
        self.next_action_lsl = 0.0
        self.trigger_lsl: float | None = None
        self.detection: dict | None = None
        self.recording_started = False
        self.saved_raw = False
        self.completed = False

        self.setWindowTitle("FatigueMMN Audio Latency Calibration")
        self.resize(1050, 760)
        self.setMinimumSize(860, 640)
        self._build_ui(
            initial_channel,
            initial_filter_low_hz,
            initial_filter_high_hz,
        )
        self.progress.setValue(completed_trials)
        if self.resumed:
            self.status_label.setText(
                f"Ready to resume at trial {self.trial_number}/{self.requested_trials}."
            )
        self._update_sound()
        style_hints = QApplication.styleHints()
        if hasattr(style_hints, "colorSchemeChanged"):
            style_hints.colorSchemeChanged.connect(self._style_plot)
        self.timer = QTimer(self)
        self.timer.setInterval(TIMER_INTERVAL_MS)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    def _build_ui(
        self,
        initial_channel: str,
        initial_filter_low_hz: float,
        initial_filter_high_hz: float,
    ) -> None:
        content = QWidget()
        self.setCentralWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(18, 16, 18, 16)
        title = QLabel("Computer Audio Latency Calibration")
        title.setStyleSheet("font-size: 20px; font-weight: 700;")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            f"Laptop: {self.laptop_id}  |  Output: {self.audio_device or 'system default'}  |  "
            f"Stream gain: {self.audio_volume_pct:g}%"
        ))

        safety_group = QGroupBox("Hardware safety")
        safety_layout = QVBoxLayout(safety_group)
        warning = QLabel(
            "This task is for an electrical test fixture only. Disconnect every participant. "
            "Use suitable isolation or attenuation between the headphone output and Portiloop; "
            "a direct audio voltage can saturate or damage an EEG input."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet("color: #B42318; font-weight: 600;")
        safety_layout.addWidget(warning)
        self.safety_check = QCheckBox(
            "I confirm that no participant is connected and the test connection is safe."
        )
        safety_layout.addWidget(self.safety_check)
        layout.addWidget(safety_group)

        settings_group = QGroupBox("Calibration settings")
        form = QFormLayout(settings_group)
        self.channel_combo = QComboBox()
        self.channel_combo.addItems(self.channel_names)
        if initial_channel in self.channel_names:
            self.channel_combo.setCurrentText(initial_channel)
        form.addRow("Portiloop input", self.channel_combo)
        self.detection_combo = QComboBox()
        self.detection_combo.addItem(
            "Automatic: cable transient, then other channels",
            "automatic",
        )
        self.detection_combo.addItem("Selected-input transient only", "transient")
        self.detection_combo.addItem(
            "Sustained broadband signal on other channels",
            "broadband",
        )
        selected_detection = self.detection_combo.findData(self.initial_detection_mode)
        if selected_detection >= 0:
            self.detection_combo.setCurrentIndex(selected_detection)
        form.addRow("Detection method", self.detection_combo)
        self.trial_spin = QSpinBox()
        self.trial_spin.setRange(1, 1000)
        self.trial_spin.setValue(self.requested_trials)
        if self.resumed:
            self.trial_spin.setEnabled(False)
        form.addRow("Trials", self.trial_spin)
        self.pulse_spin = QDoubleSpinBox()
        self.pulse_spin.setRange(0.01, 100.0)
        self.pulse_spin.setDecimals(2)
        self.pulse_spin.setSingleStep(0.5)
        self.pulse_spin.setValue(self.initial_pulse_level_pct)
        self.pulse_spin.setSuffix("% digital full scale")
        self.pulse_spin.valueChanged.connect(self._update_sound)
        form.addRow("Pink-noise amplitude", self.pulse_spin)
        self.duration_spin = QDoubleSpinBox()
        self.duration_spin.setRange(0.02, 5.0)
        self.duration_spin.setDecimals(3)
        self.duration_spin.setSingleStep(0.05)
        self.duration_spin.setValue(self.stimulus_duration_sec)
        self.duration_spin.setSuffix(" s")
        self.duration_spin.valueChanged.connect(self._duration_changed)
        if self.resumed and self.rows:
            self.duration_spin.setEnabled(False)
        form.addRow("Pink-noise duration", self.duration_spin)
        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(0.2, 30.0)
        self.timeout_spin.setValue(self.timeout_sec)
        self.timeout_spin.setSuffix(" s")
        form.addRow("LSL window wait limit", self.timeout_spin)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1000000.0)
        self.threshold_spin.setValue(self.initial_minimum_threshold)
        self.threshold_spin.setSuffix(" uV")
        form.addRow("Minimum signal excursion", self.threshold_spin)
        self.filter_low_spin = QDoubleSpinBox()
        self.filter_low_spin.setRange(0.0, 500.0)
        self.filter_low_spin.setDecimals(1)
        self.filter_low_spin.setSingleStep(0.5)
        self.filter_low_spin.setSpecialValueText("Off")
        self.filter_low_spin.setValue(float(initial_filter_low_hz))
        self.filter_low_spin.setSuffix(" Hz")
        form.addRow("High-pass (0 = off)", self.filter_low_spin)
        self.filter_high_spin = QDoubleSpinBox()
        self.filter_high_spin.setRange(0.0, 500.0)
        self.filter_high_spin.setDecimals(1)
        self.filter_high_spin.setSingleStep(1.0)
        self.filter_high_spin.setSpecialValueText("Off")
        self.filter_high_spin.setValue(float(initial_filter_high_hz))
        self.filter_high_spin.setSuffix(" Hz")
        form.addRow("Low-pass (0 = off)", self.filter_high_spin)
        layout.addWidget(settings_group)

        action_row = QHBoxLayout()
        self.start_button = QPushButton("Start calibration")
        self.start_button.clicked.connect(self._start)
        action_row.addWidget(self.start_button)
        self.abort_button = QPushButton("Abort and save partial data")
        self.abort_button.setEnabled(False)
        self.abort_button.clicked.connect(self._abort)
        action_row.addWidget(self.abort_button)
        action_row.addStretch(1)
        layout.addLayout(action_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, self.requested_trials)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status_label = QLabel("Ready. Check the test fixture, then start calibration.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.figure = Figure(figsize=(9, 3.2), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axis, self.spectrum_axis = self.figure.subplots(1, 2)
        self.axis.set_title("Latest trigger-aligned response", loc="left")
        self.axis.set_xlabel("Time from sound trigger (ms)")
        self.axis.set_ylabel("Amplitude (uV)")
        self.axis.set_xlim(-ERP_PRE_SEC * 1000.0, self.response_post_sec * 1000.0)
        self.axis.grid(alpha=0.2)
        self.spectrum_axis.set_title("Raw signal spectrogram", loc="left")
        self.spectrum_axis.set_xlabel("Time from sound trigger (ms)")
        self.spectrum_axis.set_ylabel("Frequency (Hz)")
        self.spectrum_axis.grid(alpha=0.2)
        self.spectrogram_colorbar = None
        layout.addWidget(self.canvas, 1)
        self._style_plot()

    def _style_plot(self, *_args) -> None:
        palette = QApplication.palette()
        dark = palette.window().color().lightness() < 128
        surface = "#202328" if dark else "#ffffff"
        text = "#f3f4f6" if dark else "#20252B"
        border = "#565D68" if dark else "#CDD3DA"
        self.figure.set_facecolor(surface)
        for axis in self.figure.axes:
            axis.set_facecolor(surface)
            axis.tick_params(colors=text)
            axis.xaxis.label.set_color(text)
            axis.yaxis.label.set_color(text)
            axis.title.set_color(text)
            for spine in axis.spines.values():
                spine.set_color(border)
        self.canvas.draw_idle()

    def _update_sound(self, *_args) -> None:
        amplitude = float(self.pulse_spin.value()) / 100.0
        waveform = make_noise_burst(
            noise_type="pink",
            duration_sec=float(self.duration_spin.value()),
            sample_rate=FS_AUDIO,
            rng=np.random.default_rng(104729),
            normalization="peak",
            target_peak=1.0,
            amplitude=amplitude,
            outer_ramp_ms=0.25,
        )
        if hasattr(self, "pulse_sound"):
            self.pulse_sound.setSound(value=waveform, hamming=False)
        else:
            self.pulse_sound = sound.Sound(
                value=waveform,
                sampleRate=FS_AUDIO,
                stereo=False,
                hamming=False,
                volume=audio_volume_factor(self.audio_volume_pct),
            )

    def _duration_changed(self, value: float) -> None:
        self.stimulus_duration_sec = float(value)
        self.response_post_sec = max(
            ERP_POST_SEC,
            self.stimulus_duration_sec + 0.25,
        )
        if not self.rows:
            self.erp_times_sec = np.linspace(
                -ERP_PRE_SEC,
                self.response_post_sec,
                int(
                    round(
                        (ERP_PRE_SEC + self.response_post_sec)
                        * self.recorder.nominal_rate
                    )
                ) + 1,
            )
        self.axis.set_xlim(-ERP_PRE_SEC * 1000.0, self.response_post_sec * 1000.0)
        self.spectrum_axis.set_xlim(
            -ERP_PRE_SEC * 1000.0,
            self.response_post_sec * 1000.0,
        )
        self._update_sound()
        self.canvas.draw_idle()

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.channel_combo,
            self.detection_combo,
            self.pulse_spin,
            self.timeout_spin,
            self.threshold_spin,
            self.filter_low_spin,
            self.filter_high_spin,
        ):
            widget.setEnabled(enabled)
        self.trial_spin.setEnabled(enabled and not self.resumed and not self.rows)
        self.duration_spin.setEnabled(enabled and not self.resumed and not self.rows)

    def _reopen_recorder_after_abort(self) -> bool:
        previous = self.recorder
        try:
            reopened = ContinuousLSLRecorder(
                self.output_dir,
                task_name=previous.task_name,
                target_stream=previous.target_stream,
                channel_names=list(previous.channel_names),
                channel_types=list(previous.channel_types),
                metadata=dict(previous.metadata),
                correction_factor=previous.correction_factor,
                commit_interval_sec=previous.commit_interval_sec,
                resume=True,
            )
            initialize_task_state(self.output_dir, task_key="audio_latency")
            self.recorder = reopened
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Could not restart calibration",
                f"The saved partial run is intact, but LSL could not be reopened:\n\n{exc}",
            )
            return False
        self.resumed = True
        state = load_task_state(self.output_dir) or {}
        completed_trials = min(
            int(state.get("completed_units", 0)),
            self.requested_trials,
        )
        self.trial_number = max(self.trial_number, completed_trials + 1)
        self.saved_raw = False
        self.completed = False
        self.phase = "idle"
        self.timer.start()
        return True

    def _start(self) -> None:
        if not self.safety_check.isChecked():
            QMessageBox.critical(
                self,
                "Safety confirmation required",
                "Confirm that no participant is connected and the fixture is safely attenuated.",
            )
            return
        self.requested_trials = int(self.trial_spin.value())
        self.timeout_sec = float(self.timeout_spin.value())
        self.stimulus_duration_sec = float(self.duration_spin.value())
        self.response_post_sec = max(
            ERP_POST_SEC,
            self.stimulus_duration_sec + 0.25,
        )
        filter_low_hz = float(self.filter_low_spin.value())
        filter_high_hz = float(self.filter_high_spin.value())
        if filter_low_hz > 0.0 and filter_high_hz > 0.0 and filter_low_hz >= filter_high_hz:
            QMessageBox.critical(
                self,
                "Invalid analysis filter",
                "High-pass frequency must be lower than low-pass frequency. Set either "
                "value to 0 to disable that side of the filter.",
            )
            return
        if self.timeout_sec < self.response_post_sec:
            QMessageBox.critical(
                self,
                "LSL wait is too short",
                "The LSL window wait must be at least as long as the stimulus plus "
                "the 250 ms post-stimulus margin.",
            )
            return
        if self.phase == "aborted" and not self._reopen_recorder_after_abort():
            return
        self.progress.setRange(0, self.requested_trials)
        self.start_button.setEnabled(False)
        self.abort_button.setEnabled(True)
        self._set_controls_enabled(False)
        self.recorder.start()
        self.recording_started = True
        self.recorder.mark(
            "CALIBRATION_RESUMED" if self.resumed else "CALIBRATION_START",
            laptop_id=self.laptop_id,
            audio_device=self.audio_device,
            channel=self.channel_combo.currentText(),
            stimulus="pink_noise",
            stimulus_duration_sec=self.stimulus_duration_sec,
            detection_mode=self.detection_combo.currentData(),
            filter_low_hz=filter_low_hz,
            filter_high_hz=filter_high_hz,
        )
        update_task_progress(
            self.output_dir,
            extra={
                "channel": self.channel_combo.currentText(),
                "pulse_level_pct": float(self.pulse_spin.value()),
                "filter_low_hz": filter_low_hz,
                "filter_high_hz": filter_high_hz,
                "stimulus_duration_sec": self.stimulus_duration_sec,
                "detection_mode": self.detection_combo.currentData(),
            },
        )
        metadata_path = os.path.join(self.output_dir, "audio_latency_metadata.json")
        try:
            with open(metadata_path, encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            metadata = {}
        metadata.update({
            "requested_trials": self.requested_trials,
            "timeout_sec": self.timeout_sec,
            "stimulus_duration_sec": self.stimulus_duration_sec,
            "detection_mode": self.detection_combo.currentData(),
            "filter_low_hz": filter_low_hz,
            "filter_high_hz": filter_high_hz,
        })
        atomic_write_json(metadata_path, metadata)
        if self.trial_number > self.requested_trials:
            self.recorder.mark("CALIBRATION_END")
            self.phase = "finish_wait"
            self.next_action_lsl = pylsl.local_clock() + self.response_post_sec
            return
        self.phase = "scheduled"
        self.next_action_lsl = pylsl.local_clock() + STARTUP_BASELINE_SEC
        self.status_label.setText("Collecting a short baseline before trial 1...")

    def _tick(self) -> None:
        if self.phase in {"idle", "complete", "aborted"}:
            return
        now = pylsl.local_clock()
        if self.phase == "scheduled" and now >= self.next_action_lsl:
            self._play_trial()
        elif self.phase in {"detecting", "finish_wait"}:
            data, timestamps = self.recorder.snapshot()
            if not len(timestamps):
                return
            if self.phase == "detecting":
                self._check_detection(data, timestamps, now)
            elif self.phase == "finish_wait" and timestamps[-1] >= self.next_action_lsl:
                self._complete_save()

    def _play_trial(self) -> None:
        self.attempt_number += 1
        self._update_sound()
        self.pulse_sound.play()
        self.trigger_lsl = float(pylsl.local_clock())
        self.detection = None
        self.recorder.mark(
            "AUDIO_TRIGGER",
            timestamp=self.trigger_lsl,
            trial_index=self.trial_number,
            attempt_index=self.attempt_number,
            pulse_level_pct=float(self.pulse_spin.value()),
        )
        self.phase = "detecting"
        self.status_label.setText(
            f"Trial {self.trial_number}/{self.requested_trials}, attempt "
            f"{self.attempt_number}: collecting the fixed response window..."
        )

    def _check_detection(self, data, timestamps, now: float) -> None:
        window_end_lsl = float(self.trigger_lsl) + self.response_post_sec
        window_ready = bool(len(timestamps) and timestamps[-1] >= window_end_lsl)
        wait_expired = now >= float(self.trigger_lsl) + self.timeout_sec
        if not window_ready and not wait_expired:
            return
        channel_index = self.channel_combo.currentIndex()
        filter_low_hz = float(self.filter_low_spin.value())
        filter_high_hz = float(self.filter_high_spin.value())
        detection_mode = str(self.detection_combo.currentData())
        result = None
        if detection_mode in {"automatic", "transient"}:
            result = detect_filtered_transient(
                data,
                timestamps,
                trigger_lsl=float(self.trigger_lsl),
                channel_index=channel_index,
                search_end_lsl=window_end_lsl,
                onset_search_end_lsl=float(self.trigger_lsl) + TRANSIENT_SEARCH_SEC,
                baseline_sec=ERP_PRE_SEC,
                baseline_guard_sec=BASELINE_GUARD_SEC,
                threshold_sigma=THRESHOLD_SIGMA,
                minimum_threshold=float(self.threshold_spin.value()),
                filter_low_hz=filter_low_hz,
                filter_high_hz=filter_high_hz,
            )
            result["source_channel_index"] = channel_index
            result["source_channel_name"] = self.channel_names[channel_index]
            result["contributing_channels"] = [self.channel_names[channel_index]]
        if detection_mode == "broadband" or (
            detection_mode == "automatic" and result["onset_lsl"] is None
        ):
            result = detect_sustained_broadband_signal(
                data,
                timestamps,
                trigger_lsl=float(self.trigger_lsl),
                excluded_channel_index=channel_index,
                search_end_lsl=window_end_lsl,
                expected_duration_sec=self.stimulus_duration_sec,
                channel_names=self.channel_names,
                baseline_sec=ERP_PRE_SEC,
                baseline_guard_sec=BASELINE_GUARD_SEC,
                threshold_sigma=THRESHOLD_SIGMA,
                minimum_threshold=float(self.threshold_spin.value()),
                filter_low_hz=filter_low_hz,
                filter_high_hz=filter_high_hz,
            )
        if result["onset_lsl"] is not None:
            self.detection = result
            delay_ms = (float(result["onset_lsl"]) - float(self.trigger_lsl)) * 1000.0
            offset_lsl = result.get("offset_lsl")
            peak_lsl = result.get("transient_peak_lsl")
            self.recorder.mark(
                "ELECTRICAL_ONSET",
                timestamp=float(result["onset_lsl"]),
                trial_index=self.trial_number,
                attempt_index=self.attempt_number,
                delay_ms=delay_ms,
                detection_method=result.get("detection_method"),
                source_channel=result.get("source_channel_name"),
            )
            if peak_lsl is not None:
                self.recorder.mark(
                    "ELECTRICAL_PEAK",
                    timestamp=float(peak_lsl),
                    trial_index=self.trial_number,
                    attempt_index=self.attempt_number,
                    peak_delay_ms=result.get("transient_peak_delay_ms"),
                    polarity=result.get("transient_polarity"),
                )
            if offset_lsl is not None:
                self.recorder.mark(
                    "ELECTRICAL_OFFSET",
                    timestamp=float(offset_lsl),
                    trial_index=self.trial_number,
                    attempt_index=self.attempt_number,
                    signal_duration_ms=result.get("signal_duration_ms"),
                )
            self.status_label.setText(
                f"Trial {self.trial_number}/{self.requested_trials}: signal detected "
                f"at {delay_ms:.2f} ms on "
                f"{result.get('source_channel_name', self.channel_combo.currentText())}."
            )
            self._record_attempt(data, timestamps, "detected", result)
            self._advance_trial()
            return
        self.recorder.mark(
            "AUDIO_TIMEOUT",
            trial_index=self.trial_number,
            attempt_index=self.attempt_number,
            reason=result.get("reason"),
        )
        raw_erp, filtered_erp = self._record_attempt(data, timestamps, "timeout", result)
        self._handle_timeout(raw_erp, filtered_erp)

    def _erp_for_trigger(self, data, timestamps, detection: dict) -> np.ndarray:
        channel_index = int(
            detection.get("source_channel_index", self.channel_combo.currentIndex())
        )
        return extract_aligned_erp(
            data[:, channel_index],
            timestamps,
            trigger_lsl=float(self.trigger_lsl),
            relative_times_sec=self.erp_times_sec,
        )

    def _filtered_erp_for_trigger(self, data, timestamps, detection: dict) -> np.ndarray:
        channel_index = int(
            detection.get("source_channel_index", self.channel_combo.currentIndex())
        )
        filtered_signal = detection.get("filtered_signal")
        if filtered_signal is None or len(filtered_signal) != len(timestamps):
            filtered_signal = filter_latency_signal(
                data[:, channel_index],
                timestamps,
                low_hz=float(self.filter_low_spin.value()),
                high_hz=float(self.filter_high_spin.value()),
            )
        return extract_aligned_erp(
            filtered_signal,
            timestamps,
            trigger_lsl=float(self.trigger_lsl),
            relative_times_sec=self.erp_times_sec,
        )

    def _record_attempt(
        self,
        data,
        timestamps,
        outcome: str,
        detection: dict | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        detection = detection or {}
        onset_lsl = detection.get("onset_lsl")
        offset_lsl = detection.get("offset_lsl")
        transient_start_lsl = detection.get("transient_start_lsl")
        peak_lsl = detection.get("transient_peak_lsl")
        delay_ms = (
            (float(onset_lsl) - float(self.trigger_lsl)) * 1000.0
            if onset_lsl is not None
            else None
        )
        raw_erp = self._erp_for_trigger(data, timestamps, detection)
        filtered_erp = self._filtered_erp_for_trigger(data, timestamps, detection)
        self.rows.append({
            "trial_index": self.trial_number,
            "attempt_index": self.attempt_number,
            "outcome": outcome,
            "detection_mode": self.detection_combo.currentData(),
            "detection_method": detection.get("detection_method"),
            "audio_trigger_lsl": self.trigger_lsl,
            "transient_start_lsl": transient_start_lsl,
            "electrical_onset_lsl": onset_lsl,
            "electrical_offset_lsl": offset_lsl,
            "transient_peak_lsl": peak_lsl,
            "delay_ms": delay_ms,
            "transient_peak_delay_ms": detection.get("transient_peak_delay_ms"),
            "transient_polarity": detection.get("transient_polarity"),
            "signal_duration_ms": detection.get("signal_duration_ms"),
            "pulse_level_pct": float(self.pulse_spin.value()),
            "stimulus_duration_sec": self.stimulus_duration_sec,
            "filter_low_hz": float(self.filter_low_spin.value()),
            "filter_high_hz": float(self.filter_high_spin.value()),
            "channel": detection.get("source_channel_name", self.channel_combo.currentText()),
            "selected_channel": self.channel_combo.currentText(),
            "source_channel_index": detection.get("source_channel_index"),
            "contributing_channels": ", ".join(detection.get("contributing_channels", [])),
            "baseline_median": detection.get("baseline_median"),
            "baseline_robust_sd": detection.get("baseline_robust_sd"),
            "detection_threshold": detection.get("threshold"),
            "slope_threshold": detection.get("slope_threshold"),
            "peak_deviation": detection.get("peak_deviation"),
        })
        self.erps.append(filtered_erp)
        self.raw_erps.append(raw_erp)
        self._save_progress()
        self._plot_latest(
            raw_erp,
            filtered_erp,
            transient_start_lsl,
            onset_lsl,
            peak_lsl,
            offset_lsl,
        )
        return raw_erp, filtered_erp

    def _plot_latest(
        self,
        raw_erp: np.ndarray,
        filtered_erp: np.ndarray,
        transient_start_lsl,
        onset_lsl,
        peak_lsl,
        offset_lsl,
    ) -> None:
        if self.spectrogram_colorbar is not None:
            self.spectrogram_colorbar.remove()
            self.spectrogram_colorbar = None
        self.axis.clear()
        self.spectrum_axis.clear()
        times_ms = self.erp_times_sec * 1000.0
        filter_low_hz = float(self.filter_low_spin.value())
        filter_high_hz = float(self.filter_high_spin.value())
        self.axis.plot(
            times_ms,
            raw_erp,
            color="#8A9199",
            linewidth=0.7,
            alpha=0.55,
            label="Raw",
        )
        self.axis.plot(
            times_ms,
            filtered_erp,
            color="#245C83",
            linewidth=1.2,
            label=_filter_label(filter_low_hz, filter_high_hz),
        )
        self.axis.axvline(0.0, color="#20252B", linestyle="--", linewidth=1.0)
        if onset_lsl is not None:
            delay_ms = (float(onset_lsl) - float(self.trigger_lsl)) * 1000.0
            self.axis.axvline(
                delay_ms,
                color="#B42318",
                linewidth=1.2,
                label="Detected onset",
            )
            if peak_lsl is not None:
                peak_ms = (float(peak_lsl) - float(self.trigger_lsl)) * 1000.0
                self.axis.axvline(
                    peak_ms,
                    color="#C56A18",
                    linewidth=1.0,
                    linestyle=":",
                    label="Transient peak",
                )
            if offset_lsl is not None:
                offset_ms = (float(offset_lsl) - float(self.trigger_lsl)) * 1000.0
                span_start_ms = (
                    (float(transient_start_lsl) - float(self.trigger_lsl)) * 1000.0
                    if transient_start_lsl is not None
                    else delay_ms
                )
                self.axis.axvspan(
                    span_start_ms,
                    offset_ms,
                    color="#E8A23A",
                    alpha=0.22,
                    label="Detected signal window",
                )
        self.axis.set_xlim(-ERP_PRE_SEC * 1000.0, self.response_post_sec * 1000.0)
        self.axis.set_title("Latest trigger-aligned response", loc="left")
        self.axis.set_xlabel("Time from sound trigger (ms)")
        self.axis.set_ylabel("Amplitude (uV)")
        self.axis.grid(alpha=0.2)
        self.axis.legend(loc="upper right", fontsize=8)
        time_frequency = compute_latency_spectrogram(raw_erp, self.erp_times_sec)
        frequencies = time_frequency["frequencies_hz"]
        spectrogram_times = time_frequency["times_sec"]
        if len(frequencies) and len(spectrogram_times):
            power_db = time_frequency["power_db"]
            finite_power = power_db[np.isfinite(power_db)]
            color_limits = None
            if len(finite_power):
                color_limits = (
                    float(np.percentile(finite_power, 5.0)),
                    float(np.percentile(finite_power, 99.0)),
                )
            image = self.spectrum_axis.pcolormesh(
                spectrogram_times * 1000.0,
                frequencies,
                power_db,
                shading="auto",
                cmap="magma",
                vmin=color_limits[0] if color_limits else None,
                vmax=color_limits[1] if color_limits else None,
            )
            self.spectrogram_colorbar = self.figure.colorbar(
                image,
                ax=self.spectrum_axis,
                label="Power (dB uV^2/Hz)",
            )
        self.spectrum_axis.axvline(0.0, color="#B42318", linestyle="--", linewidth=1.0)
        if onset_lsl is not None:
            self.spectrum_axis.axvline(delay_ms, color="#F6C85F", linewidth=1.1)
        if peak_lsl is not None:
            self.spectrum_axis.axvline(
                peak_ms,
                color="#C56A18",
                linewidth=1.0,
                linestyle=":",
            )
        if offset_lsl is not None:
            self.spectrum_axis.axvline(offset_ms, color="#F6C85F", linewidth=1.1)
        if filter_low_hz > 0.0:
            self.spectrum_axis.axhline(
                filter_low_hz,
                color="#3977A8",
                linestyle="--",
                linewidth=0.9,
            )
        if filter_high_hz > 0.0:
            self.spectrum_axis.axhline(
                filter_high_hz,
                color="#5B9A6F",
                linestyle="--",
                linewidth=0.9,
            )
        self.spectrum_axis.set_xlim(
            -ERP_PRE_SEC * 1000.0,
            self.response_post_sec * 1000.0,
        )
        self.spectrum_axis.set_title("Raw signal spectrogram", loc="left")
        self.spectrum_axis.set_xlabel("Time from sound trigger (ms)")
        self.spectrum_axis.set_ylabel("Frequency (Hz)")
        self._style_plot()
        self.canvas.draw_idle()

    def _save_progress(self) -> None:
        atomic_write_csv(self.trials_path, self.rows, TRIAL_FIELDS)
        erps = np.vstack(self.erps) if self.erps else np.empty((0, len(self.erp_times_sec)))
        _atomic_save_npz(
            self.erps_path,
            erp_times_sec=self.erp_times_sec,
            erps=erps,
            raw_erps=(
                np.vstack(self.raw_erps)
                if self.raw_erps
                else np.empty((0, len(self.erp_times_sec)))
            ),
            trial_indices=np.asarray([row["trial_index"] for row in self.rows], dtype=int),
            attempt_indices=np.asarray([row["attempt_index"] for row in self.rows], dtype=int),
            outcomes=np.asarray([row["outcome"] for row in self.rows]),
            audio_trigger_lsl=np.asarray([row["audio_trigger_lsl"] for row in self.rows]),
            transient_start_lsl=np.asarray([
                np.nan if row["transient_start_lsl"] is None else row["transient_start_lsl"]
                for row in self.rows
            ]),
            electrical_onset_lsl=np.asarray([
                np.nan if row["electrical_onset_lsl"] is None else row["electrical_onset_lsl"]
                for row in self.rows
            ]),
            electrical_offset_lsl=np.asarray([
                np.nan if row["electrical_offset_lsl"] is None else row["electrical_offset_lsl"]
                for row in self.rows
            ]),
            transient_peak_lsl=np.asarray([
                np.nan if row["transient_peak_lsl"] is None else row["transient_peak_lsl"]
                for row in self.rows
            ]),
            delays_ms=np.asarray([
                np.nan if row["delay_ms"] is None else row["delay_ms"]
                for row in self.rows
            ]),
        )

    def _handle_timeout(self, raw_erp: np.ndarray, filtered_erp: np.ndarray) -> None:
        dialog = GainRetryDialog(
            self.erp_times_sec,
            raw_erp,
            filtered_erp,
            float(self.pulse_spin.value()),
            float(self.filter_low_spin.value()),
            float(self.filter_high_spin.value()),
            self,
        )
        dialog.exec()
        if dialog.action == "retry":
            self.pulse_spin.setValue(dialog.level_spin.value())
            self.phase = "scheduled"
            self.next_action_lsl = pylsl.local_clock() + INTER_TRIAL_SEC
            self.status_label.setText(
                f"Retrying trial {self.trial_number} at "
                f"{self.pulse_spin.value():g}% pink-noise amplitude."
            )
        elif dialog.action == "skip":
            self._advance_trial()
        else:
            self._abort()

    def _advance_trial(self) -> None:
        self.progress.setValue(self.trial_number)
        update_task_progress(
            self.output_dir,
            completed_units=self.trial_number,
            extra={
                "pulse_level_pct": float(self.pulse_spin.value()),
                "filter_low_hz": float(self.filter_low_spin.value()),
                "filter_high_hz": float(self.filter_high_spin.value()),
                "stimulus_duration_sec": self.stimulus_duration_sec,
                "detection_mode": self.detection_combo.currentData(),
            },
        )
        block_complete = (
            self.trial_number % self.trials_per_block == 0
            or self.trial_number >= self.requested_trials
        )
        if block_complete:
            self._save_block_checkpoint(
                int(np.ceil(self.trial_number / self.trials_per_block))
            )
        if self.trial_number >= self.requested_trials:
            self.recorder.mark("CALIBRATION_END")
            self.phase = "finish_wait"
            self.next_action_lsl = pylsl.local_clock() + self.response_post_sec
            self.status_label.setText("Calibration complete. Saving raw EEG and summary...")
            return
        self.trial_number += 1
        self.attempt_number = 0
        self.phase = "scheduled"
        self.next_action_lsl = pylsl.local_clock() + INTER_TRIAL_SEC

    def _save_block_checkpoint(self, block_index: int) -> None:
        relative_stem = os.path.join(
            "checkpoints",
            f"block_{block_index:03d}",
            f"audio_latency_block{block_index:03d}",
        )
        paths = self.recorder.save(
            relative_stem,
            event_codes=EVENT_CODES,
            description=(
                f"Audio-latency cumulative checkpoint through trial {self.trial_number}."
            ),
        )
        update_task_progress(
            self.output_dir,
            completed_units=self.trial_number,
            completed_blocks=block_index,
            checkpoint={
                "block_index": block_index,
                "completed_units": self.trial_number,
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                "files": paths,
            },
        )

    def _complete_save(self) -> None:
        if self.completed:
            return
        self.completed = True
        self.timer.stop()
        self.pulse_sound.stop()
        self.recorder.stop()
        self.recording_started = False
        QApplication.processEvents()
        raw_paths = self.recorder.save(
            self.raw_stem,
            event_codes=EVENT_CODES,
            description=(
                f"Electrical audio loopback latency calibration for laptop {self.laptop_id}; "
                f"output {self.audio_device}; stream gain {self.audio_volume_pct:g}%."
            ),
        )
        self.saved_raw = True
        summary = self._write_summary(raw_paths, store_current=True)
        mark_task_completed(self.output_dir)
        self.phase = "complete"
        self.abort_button.setEnabled(False)
        self.progress.setValue(self.requested_trials)
        if summary["successful_trials"] == 0:
            QMessageBox.critical(
                self,
                "No latency calibration stored",
                "The run finished without a detected electrical onset. Raw data and "
                "attempts were saved, but the laptop correction was not replaced.",
            )
            self.status_label.setStyleSheet("color: #B42318; font-weight: 600;")
            self.status_label.setText("No electrical onsets were detected; no correction was stored.")
            return
        message = (
            f"Mean delay: {summary['mean_delay_ms']:.2f} ms\n"
            f"SD: {summary['standard_deviation_ms']:.2f} ms\n"
            f"Range: {summary['range_ms']:.2f} ms\n"
            f"Successful trials: {summary['successful_trials']}"
        )
        minimum_successes = min(10, self.requested_trials)
        insufficient_trials = summary["successful_trials"] < minimum_successes
        if summary["variability_warning"] or insufficient_trials:
            reasons = []
            if summary["variability_warning"]:
                reasons.append("the most distant delays differ by more than 10 ms")
            if insufficient_trials:
                reasons.append(
                    f"fewer than {minimum_successes} electrical onsets were detected"
                )
            QMessageBox.warning(
                self,
                "Latency variability warning",
                message + "\n\nWarning: " + "; ".join(reasons) + ".",
            )
            self.status_label.setStyleSheet("color: #B42318; font-weight: 600;")
        else:
            QMessageBox.information(self, "Latency calibration saved", message)
        if summary["stored_as_current"]:
            status = f"Saved laptop correction: {summary['mean_delay_ms']:.2f} ms."
        else:
            status = "Run saved for review; the current laptop correction was not replaced."
        self.status_label.setText(
            f"{status} Summary image: {os.path.basename(self.figure_path)}"
        )

    def _write_summary(self, raw_paths: dict, *, store_current: bool) -> dict:
        successful_rows = [row for row in self.rows if row["delay_ms"] is not None]
        delays = np.asarray([row["delay_ms"] for row in successful_rows], dtype=float)
        summary = summarize_latency(delays)
        summary.update({
            "laptop_id": self.laptop_id,
            "audio_device": self.audio_device,
            "audio_library": self.audio_library,
            "audio_volume_pct": self.audio_volume_pct,
            "channel": self.channel_combo.currentText(),
            "requested_trials": self.requested_trials,
            "completed_trials": int(self.progress.value()),
            "attempt_count": len(self.rows),
            "stimulus_type": "pink_noise",
            "stimulus_normalization": "peak",
            "stimulus_duration_sec": self.stimulus_duration_sec,
            "signal_unit": "uV",
            "detection_threshold_sigma": THRESHOLD_SIGMA,
            "minimum_detection_threshold": float(self.threshold_spin.value()),
            "detection_filter_hz": [
                float(self.filter_low_spin.value()),
                float(self.filter_high_spin.value()),
            ],
            "detection_mode": self.detection_combo.currentData(),
            "detection_method": (
                "Selected-input filtered transient with optional sustained broadband "
                "fallback on all other channels"
            ),
            "display_window_sec": [-ERP_PRE_SEC, self.response_post_sec],
            "transient_search_window_sec": [0.0, TRANSIENT_SEARCH_SEC],
            "trigger_definition": "pylsl.local_clock immediately after PsychoPy Sound.play",
            "correction_application": (
                "Add mean_delay_ms to software sound-trigger timestamps before ERP epoching."
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_run_directory": self.output_dir,
            "trials_csv": self.trials_path,
            "erps_npz": self.erps_path,
            "summary_figure": self.figure_path,
            "raw_recording": raw_paths,
        })
        all_delays = np.asarray([
            np.nan if row["delay_ms"] is None else row["delay_ms"]
            for row in self.rows
        ])
        erps = np.vstack(self.erps) if self.erps else np.empty((0, len(self.erp_times_sec)))
        save_latency_summary_figure(
            self.figure_path,
            delays_ms=all_delays,
            trial_numbers=np.asarray([row["trial_index"] for row in self.rows], dtype=int),
            erps=erps,
            erp_times_sec=self.erp_times_sec,
            channel_name=self.channel_combo.currentText(),
            laptop_id=self.laptop_id,
            offsets_ms=np.asarray([
                np.nan
                if row.get("electrical_offset_lsl") is None
                else (
                    float(row["electrical_offset_lsl"])
                    - float(row["audio_trigger_lsl"])
                ) * 1000.0
                for row in self.rows
            ]),
        )
        minimum_successes = min(10, self.requested_trials)
        summary["stored_as_current"] = bool(
            store_current and summary["successful_trials"] >= minimum_successes
        )
        atomic_write_json(self.summary_path, summary)
        if summary["stored_as_current"]:
            os.makedirs(os.path.dirname(self.current_calibration_path), exist_ok=True)
            atomic_write_json(self.current_calibration_path, summary)
        return summary

    def _abort(self) -> None:
        if self.phase in {"complete", "aborted"}:
            return
        self.phase = "aborted"
        self.timer.stop()
        self.pulse_sound.stop()
        if self.recording_started:
            self.recorder.mark("CALIBRATION_ABORTED")
            time.sleep(0.1)
            self.recorder.stop()
            self.recording_started = False
            try:
                raw_paths = self.recorder.save(
                    self.raw_stem,
                    event_codes=EVENT_CODES,
                    description="Aborted electrical audio-loopback latency calibration.",
                )
                self.saved_raw = True
                self._write_summary(raw_paths, store_current=False)
            except RuntimeError as exc:
                QMessageBox.warning(self, "Partial recording not exported", str(exc))
            finally:
                mark_task_interrupted(self.output_dir, reason="operator_abort")
        self.status_label.setText("Calibration aborted. Partial trial and raw data were saved.")
        self.abort_button.setEnabled(False)
        self.start_button.setText("Resume calibration")
        self.start_button.setEnabled(True)
        self._set_controls_enabled(True)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.phase not in {"idle", "complete", "aborted"}:
            answer = QMessageBox.question(
                self,
                "Abort calibration?",
                "Abort now and save the partial recording?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._abort()
        elif self.recording_started:
            self._abort()
        self.timer.stop()
        self.pulse_sound.stop()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)


def run(argv=None, *, script_dir: str | None = None) -> None:
    script_dir = script_dir or os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    args = parse_task_arguments(build_parser(script_dir), "audio_latency", argv)
    if (
        args.trials <= 0
        or args.timeout_sec <= 0
        or args.trials_per_block <= 0
        or args.stimulus_duration_sec <= 0
    ):
        raise ValueError("Trial count, block size, and onset timeout must be positive.")
    if args.filter_low_hz < 0.0 or args.filter_high_hz < 0.0:
        raise ValueError("Latency filter frequencies cannot be negative.")
    database_dir = os.path.abspath(os.path.expanduser(args.database_dir))
    laptop_id = clean_identifier(args.laptop_id)
    suffix = clean_optional_suffix(args.suffix)
    from psychopy import prefs as psychopy_prefs

    configure_psychopy_audio(
        psychopy_prefs,
        args.audio_device,
        args.audio_library,
    )
    global sound
    from psychopy import sound as psychopy_sound

    sound = psychopy_sound

    session_dir = None
    if args.environment_id and args.subject_id and args.session_id:
        session_dir = session_directory(
            database_dir,
            clean_identifier(args.environment_id),
            clean_identifier(args.subject_id),
            clean_identifier(args.session_id),
        )
    montage = load_recording_montage(session_dir)

    created = datetime.now(timezone.utc)
    runs_dir = laptop_latency_runs_directory(database_dir, laptop_id)
    output_dir = None
    resumed = False
    if bool(args.resume):
        output_dir = find_resumable_task_run(
            runs_dir,
            task_key="audio_latency",
            suffix=suffix,
            legacy_patterns=("????????_??????_??????",),
        )
        resumed = output_dir is not None
        if resumed:
            saved_state = load_task_state(output_dir) or {}
            saved_settings = dict(saved_state.get("settings", {}))
            if (
                str(saved_settings.get("audio_device", "")) != str(args.audio_device)
                or str(saved_settings.get("audio_library", "")) != str(args.audio_library)
                or abs(float(saved_settings.get("audio_volume_pct", -1.0)) - float(args.audio_volume_pct)) > 0.5
            ):
                mark_task_abandoned(output_dir)
                output_dir = None
                resumed = False
    if output_dir is None:
        iteration = next_task_iteration(
            runs_dir,
            task_key="audio_latency",
            suffix=suffix,
        )
        output_dir = os.path.join(
            runs_dir,
            build_task_run_name(
                "audio_latency",
                suffix=suffix,
                iteration=iteration,
            ),
        )
        os.makedirs(output_dir, exist_ok=False)
    preserve_run_montage(output_dir, montage, resumed=resumed)
    args.task_protocol = preserve_task_parameters(output_dir, "audio_latency", args.task_protocol, resumed=resumed)
    if resumed and args.task_protocol:
        for key, value in args.task_protocol["parameters"].items():
            setattr(args, key, value)
    state = initialize_task_state(output_dir, task_key="audio_latency")
    if resumed and state.get("settings"):
        args.trials = int(state["settings"]["trial_count"])
        args.timeout_sec = float(state["settings"]["timeout_sec"])
        args.trials_per_block = int(
            state["settings"].get("trials_per_block", DEFAULT_TRIALS_PER_BLOCK)
        )
        args.channel = str(state.get("extra", {}).get("channel", args.channel))
        args.filter_low_hz = float(
            state.get("extra", {}).get("filter_low_hz", args.filter_low_hz)
        )
        args.filter_high_hz = float(
            state.get("extra", {}).get("filter_high_hz", args.filter_high_hz)
        )
        args.stimulus_duration_sec = float(
            state["settings"].get(
                "stimulus_duration_sec",
                state.get("extra", {}).get(
                    "stimulus_duration_sec",
                    args.stimulus_duration_sec,
                ),
            )
        )
        args.detection_mode = str(
            state.get("extra", {}).get("detection_mode", args.detection_mode)
        )
    else:
        configure_task_plan(
            output_dir,
            total_units=int(args.trials),
            units_per_block=int(args.trials_per_block),
            settings={
                "trial_count": int(args.trials),
                "trials_per_block": int(args.trials_per_block),
                "timeout_sec": float(args.timeout_sec),
                "audio_device": str(args.audio_device),
                "audio_library": str(args.audio_library),
                "audio_volume_pct": float(args.audio_volume_pct),
                "filter_low_hz": float(args.filter_low_hz),
                "filter_high_hz": float(args.filter_high_hz),
                "stimulus_duration_sec": float(args.stimulus_duration_sec),
                "detection_mode": str(args.detection_mode),
            },
        )
    metadata = {
        "task": "audio_latency_calibration",
        "laptop_id": laptop_id,
        "suffix": suffix,
        "audio_device": args.audio_device,
        "audio_library": args.audio_library,
        "audio_volume_pct": float(args.audio_volume_pct),
        "requested_trials": int(args.trials),
        "timeout_sec": float(args.timeout_sec),
        "stimulus_type": "pink_noise",
        "stimulus_duration_sec": float(args.stimulus_duration_sec),
        "detection_mode": str(args.detection_mode),
        "signal_unit": "uV",
        "filter_low_hz": float(args.filter_low_hz),
        "filter_high_hz": float(args.filter_high_hz),
        "trigger_definition": "pylsl.local_clock immediately after PsychoPy Sound.play",
        "created_at_utc": created.isoformat(),
        "safety": "Electrical test fixture only; no participant connected.",
    }
    metadata_path = os.path.join(output_dir, "audio_latency_metadata.json")
    if not resumed or not os.path.isfile(metadata_path):
        atomic_write_json(metadata_path, metadata)
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("FatigueMMN Audio Latency Calibration")
    try:
        recorder = ContinuousLSLRecorder(
            output_dir,
            task_name="audio_latency",
            target_stream=args.stream_name,
            channel_names=list(montage["channel_names"]),
            channel_types=list(montage["channel_types"]),
            metadata=metadata,
            resume=resumed,
        )
        window = AudioLatencyWindow(
            recorder=recorder,
            output_dir=output_dir,
            current_calibration_path=laptop_latency_file(database_dir, laptop_id),
            laptop_id=laptop_id,
            audio_device=args.audio_device,
            audio_library=args.audio_library,
            audio_volume_pct=float(args.audio_volume_pct),
            channel_names=list(montage["channel_names"]),
            trial_count=int(args.trials),
            timeout_sec=float(args.timeout_sec),
            trials_per_block=int(args.trials_per_block),
            resumed=resumed,
            initial_channel=args.channel,
            initial_filter_low_hz=float(args.filter_low_hz),
            initial_filter_high_hz=float(args.filter_high_hz),
            initial_stimulus_duration_sec=float(args.stimulus_duration_sec),
            initial_detection_mode=str(args.detection_mode),
            initial_pulse_level_pct=float(args.pulse_level_pct),
            initial_minimum_threshold=float(args.minimum_threshold),
        )
    except Exception as exc:
        QMessageBox.critical(
            None,
            "Could not start audio latency calibration",
            str(exc),
        )
        raise SystemExit(1) from exc
    window.showFullScreen()
    raise SystemExit(app.exec())
