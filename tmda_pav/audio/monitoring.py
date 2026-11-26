# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Time-aligned environmental audio recording and relative-level annotation."""

from __future__ import annotations

import glob
import json
import math
import os
import threading
from datetime import datetime, timezone

import numpy as np
import pylsl
from scipy.io import wavfile


DEFAULT_LEVEL_WINDOW_SEC = 1.0
DEFAULT_LEVEL_STACK_DB = 10.0
DEFAULT_WAVEFORM_BINS = 3000


def _sound_level_band(label: str) -> tuple[float, str, str]:
    """Return the sort order, display name, and color for a sound-level label."""
    if label == "SOUND_AT_OR_BELOW_BASELINE":
        return -1.0, "At or below baseline", "#D5D9E0"
    prefix = "SOUND_ABOVE_BASELINE_"
    suffix = "_DB"
    try:
        lower_text, upper_text = label[len(prefix):-len(suffix)].split("_")
        lower = float(lower_text)
        upper = float(upper_text)
    except (TypeError, ValueError):
        return math.inf, label, "#C8CCD2"

    colors = (
        "#A8DADC",
        "#B8DE9A",
        "#F4D06F",
        "#F2A65A",
        "#E76F51",
        "#B56576",
    )
    color_index = min(max(0, int(lower // DEFAULT_LEVEL_STACK_DB)), len(colors) - 1)
    return lower, f"{lower:g}-{upper:g} dB above baseline", colors[color_index]


def _waveform_envelope(
    samples: np.ndarray,
    *,
    sample_rate: float,
    max_bins: int = DEFAULT_WAVEFORM_BINS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compress a long waveform into time-aligned minimum and maximum values."""
    samples = np.asarray(samples, dtype=float).reshape(-1)
    if not len(samples):
        return np.array([]), np.array([]), np.array([])
    bin_count = min(len(samples), max(1, int(max_bins)))
    edges = np.linspace(0, len(samples), bin_count + 1, dtype=int)
    minimum = np.empty(bin_count, dtype=float)
    maximum = np.empty(bin_count, dtype=float)
    for index, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        chunk = samples[start:end]
        minimum[index] = float(np.min(chunk))
        maximum[index] = float(np.max(chunk))
    centers_sec = ((edges[:-1] + edges[1:] - 1) / 2.0) / float(sample_rate)
    return centers_sec, minimum, maximum


def save_sound_level_figure(
    path: str,
    samples: np.ndarray,
    *,
    sample_rate: float,
    start_lsl: float,
    baseline_dbfs: float,
    microphone_name: str,
    windows: list[dict],
    spans: list[dict],
) -> str:
    """Save a waveform and baseline-relative sound-level overview as a PNG."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    samples = np.asarray(samples, dtype=float).reshape(-1)
    duration_sec = len(samples) / float(sample_rate)
    time_divisor = 60.0 if duration_sec >= 300.0 else 1.0
    time_unit = "min" if time_divisor == 60.0 else "s"

    figure = Figure(figsize=(13, 7), dpi=150, constrained_layout=True)
    FigureCanvasAgg(figure)
    waveform_axis, level_axis = figure.subplots(2, 1, sharex=True)

    for axis in (waveform_axis, level_axis):
        for span in spans:
            span_start = max(0.0, float(span["start_lsl"]) - float(start_lsl))
            span_end = min(duration_sec, float(span["end_lsl"]) - float(start_lsl))
            if span_end <= span_start:
                continue
            _order, _display, color = _sound_level_band(str(span["label"]))
            axis.axvspan(
                span_start / time_divisor,
                span_end / time_divisor,
                color=color,
                alpha=0.48,
                linewidth=0,
                zorder=0,
            )
        axis.grid(axis="y", color="#C9CDD2", linewidth=0.6, alpha=0.65)
        axis.set_axisbelow(True)

    envelope_time, envelope_minimum, envelope_maximum = _waveform_envelope(
        samples,
        sample_rate=sample_rate,
    )
    waveform_axis.fill_between(
        envelope_time / time_divisor,
        envelope_minimum,
        envelope_maximum,
        color="#20252B",
        linewidth=0,
        alpha=0.9,
        zorder=2,
    )
    waveform_axis.axhline(0.0, color="#6F7780", linewidth=0.6, zorder=1)
    waveform_axis.set_ylabel("Amplitude (FS)")
    waveform_axis.set_title("Recorded microphone waveform", loc="left", fontsize=11)

    level_times = np.asarray([
        (
            (float(window["start_lsl"]) + float(window["end_lsl"])) / 2.0
            - float(start_lsl)
        ) / time_divisor
        for window in windows
    ])
    level_values = np.asarray([
        float(window["increase_over_baseline_db"])
        for window in windows
    ])
    if len(level_times) == 1:
        level_axis.scatter(level_times, level_values, color="#20252B", s=16, zorder=3)
    elif len(level_times):
        level_axis.plot(
            level_times,
            level_values,
            color="#20252B",
            linewidth=1.1,
            drawstyle="steps-mid",
            zorder=3,
        )
    level_axis.axhline(0.0, color="#2E6F40", linewidth=1.0, zorder=2)
    level_axis.set_ylabel("Increase over baseline (dB)")
    level_axis.set_xlabel(f"Time from EEG recording start ({time_unit})")
    level_axis.set_title("One-second sound levels", loc="left", fontsize=11)
    level_axis.set_xlim(0.0, max(duration_sec / time_divisor, 1e-9))

    present_labels = sorted(
        {str(span["label"]) for span in spans},
        key=lambda label: _sound_level_band(label)[0],
    )
    if present_labels:
        legend_handles = []
        for label in present_labels:
            _order, display, color = _sound_level_band(label)
            legend_handles.append(Patch(facecolor=color, edgecolor="none", label=display))
        level_axis.legend(
            handles=legend_handles,
            title="Background sound band",
            loc="upper left",
            ncols=min(3, len(legend_handles)),
            fontsize=8,
            title_fontsize=8,
            framealpha=0.92,
        )

    figure.suptitle(
        f"Environmental sound during EEG | {microphone_name} | "
        f"baseline {baseline_dbfs:.1f} dBFS",
        fontsize=13,
    )
    figure.savefig(path, format="png", dpi=150)
    return path


def find_environment_baseline(
    environment_dir: str,
    microphone_name: str = "",
) -> dict:
    """Load the newest usable environment baseline for the selected microphone."""
    candidates = []
    for path in glob.glob(os.path.join(environment_dir, "environment_baseline_*.json")):
        try:
            with open(path, encoding="utf-8") as baseline_file:
                payload = json.load(baseline_file)
            rms_dbfs = float(payload["rms_dbfs"])
            microphone = str(payload.get("microphone", "")).strip()
            if not math.isfinite(rms_dbfs) or not microphone:
                continue
            if microphone_name and microphone != microphone_name:
                continue
            candidates.append((os.path.getmtime(path), path, payload))
        except (KeyError, OSError, TypeError, ValueError):
            continue
    if not candidates:
        requested = f" for microphone '{microphone_name}'" if microphone_name else ""
        raise FileNotFoundError(
            f"No usable environment sound baseline was found{requested} in "
            f"'{environment_dir}'. Record a quiet baseline from the experiment console first."
        )
    _mtime, path, payload = max(candidates, key=lambda candidate: candidate[0])
    result = dict(payload)
    result["json_path"] = path
    return result


def sound_level_label(increase_db: float, stack_db: float = DEFAULT_LEVEL_STACK_DB) -> str:
    """Convert a baseline-relative level into an annotation-safe stack label."""
    if increase_db <= 0:
        return "SOUND_AT_OR_BELOW_BASELINE"
    lower = int(math.floor(increase_db / stack_db) * stack_db)
    upper = int(lower + stack_db)
    return f"SOUND_ABOVE_BASELINE_{lower:02d}_{upper:02d}_DB"


def analyze_relative_sound_levels(
    samples: np.ndarray,
    *,
    sample_rate: float,
    start_lsl: float,
    baseline_dbfs: float,
    window_sec: float = DEFAULT_LEVEL_WINDOW_SEC,
    stack_db: float = DEFAULT_LEVEL_STACK_DB,
) -> tuple[list[dict], list[dict]]:
    """Measure one-second RMS windows and merge equal 10 dB stacks into spans."""
    samples = np.asarray(samples, dtype=float).reshape(-1)
    sample_rate = float(sample_rate)
    window_sec = float(window_sec)
    stack_db = float(stack_db)
    if sample_rate <= 0 or window_sec <= 0 or stack_db <= 0:
        raise ValueError("Sound sample rate, level window, and stack width must be positive.")
    samples_per_window = max(1, int(round(sample_rate * window_sec)))
    floor = np.finfo(float).tiny
    windows = []
    for start_index in range(0, len(samples), samples_per_window):
        end_index = min(len(samples), start_index + samples_per_window)
        chunk = samples[start_index:end_index]
        if not len(chunk):
            continue
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        rms_dbfs = float(20.0 * np.log10(max(rms, floor)))
        increase_db = rms_dbfs - float(baseline_dbfs)
        window_start = float(start_lsl + start_index / sample_rate)
        window_end = float(start_lsl + end_index / sample_rate)
        windows.append({
            "start_lsl": window_start,
            "end_lsl": window_end,
            "duration_sec": window_end - window_start,
            "rms_dbfs": rms_dbfs,
            "increase_over_baseline_db": increase_db,
            "label": sound_level_label(increase_db, stack_db),
        })

    spans = []
    for window in windows:
        if spans and spans[-1]["label"] == window["label"]:
            span = spans[-1]
            span["end_lsl"] = window["end_lsl"]
            span["duration_sec"] = span["end_lsl"] - span["start_lsl"]
            span["window_count"] += 1
            span["maximum_increase_db"] = max(
                span["maximum_increase_db"],
                window["increase_over_baseline_db"],
            )
            span["mean_increase_db"] = (
                span["mean_increase_db"] * (span["window_count"] - 1)
                + window["increase_over_baseline_db"]
            ) / span["window_count"]
        else:
            spans.append({
                "label": window["label"],
                "start_lsl": window["start_lsl"],
                "end_lsl": window["end_lsl"],
                "duration_sec": window["duration_sec"],
                "window_count": 1,
                "mean_increase_db": window["increase_over_baseline_db"],
                "maximum_increase_db": window["increase_over_baseline_db"],
            })
    return windows, spans


class SynchronizedSoundRecorder:
    """Capture mono microphone audio and map PortAudio timestamps into LSL time."""

    def __init__(
        self,
        *,
        microphone_name: str,
        baseline: dict,
        level_window_sec: float = DEFAULT_LEVEL_WINDOW_SEC,
        level_stack_db: float = DEFAULT_LEVEL_STACK_DB,
    ):
        if not microphone_name:
            raise ValueError("A microphone is required for synchronized sound recording.")
        baseline_microphone = str(baseline.get("microphone", "")).strip()
        if baseline_microphone != microphone_name:
            raise ValueError(
                "The selected microphone does not match the environment baseline: "
                f"selected='{microphone_name}', baseline='{baseline_microphone}'."
            )
        self.microphone_name = microphone_name
        self.baseline = dict(baseline)
        self.baseline_dbfs = float(baseline["rms_dbfs"])
        self.level_window_sec = float(level_window_sec)
        self.level_stack_db = float(level_stack_db)
        self.sample_rate = 0.0
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._chunk_start_times: list[float] = []
        self._status_messages: list[str] = []
        self._lock = threading.Lock()
        self.started_lsl: float | None = None
        self.stopped_lsl: float | None = None

    def start(self) -> None:
        import sounddevice

        device_info = sounddevice.query_devices(self.microphone_name, "input")
        self.sample_rate = float(device_info["default_samplerate"])
        if self.sample_rate <= 0:
            raise RuntimeError("The selected microphone has no usable sample rate.")

        def callback(indata, frames, time_info, status) -> None:
            callback_lsl = pylsl.local_clock()
            try:
                portaudio_now = float(time_info.currentTime)
                adc_start = float(time_info.inputBufferAdcTime)
                first_sample_lsl = adc_start + (callback_lsl - portaudio_now)
            except (AttributeError, TypeError, ValueError):
                first_sample_lsl = callback_lsl - float(frames) / self.sample_rate
            with self._lock:
                self._chunks.append(np.asarray(indata[:, 0], dtype=np.float32).copy())
                self._chunk_start_times.append(first_sample_lsl)
                if status:
                    self._status_messages.append(str(status))

        self._stream = sounddevice.InputStream(
            device=self.microphone_name,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=callback,
        )
        try:
            self._stream.start()
        except Exception:
            self._stream.close()
            self._stream = None
            raise
        self.started_lsl = float(pylsl.local_clock())

    def stop(self) -> None:
        if self._stream is None:
            return
        self.stopped_lsl = float(pylsl.local_clock())
        stream = self._stream
        self._stream = None
        try:
            if stream.active:
                stream.stop()
        finally:
            stream.close()

    def _snapshot(self) -> tuple[np.ndarray, float]:
        with self._lock:
            chunks = list(self._chunks)
            starts = list(self._chunk_start_times)
        if not chunks or not starts:
            raise RuntimeError("The microphone did not return any sound samples.")
        return np.concatenate(chunks), float(starts[0])

    def save_for_eeg(
        self,
        output_dir: str,
        stem: str,
        *,
        eeg_start_lsl: float,
        eeg_end_lsl: float,
    ) -> dict:
        """Trim to the EEG interval, save WAV/JSON, and return spanned events."""
        samples, raw_start_lsl = self._snapshot()
        raw_end_lsl = raw_start_lsl + len(samples) / self.sample_rate
        overlap_start = max(float(eeg_start_lsl), raw_start_lsl)
        overlap_end = min(float(eeg_end_lsl), raw_end_lsl)
        if overlap_end <= overlap_start:
            raise RuntimeError("The sound recording does not overlap the EEG recording.")
        start_index = max(0, int(math.ceil((overlap_start - raw_start_lsl) * self.sample_rate)))
        end_index = min(
            len(samples),
            int(math.floor((overlap_end - raw_start_lsl) * self.sample_rate)),
        )
        aligned_samples = samples[start_index:end_index]
        if not len(aligned_samples):
            raise RuntimeError("No complete microphone samples fall inside the EEG interval.")
        aligned_start_lsl = raw_start_lsl + start_index / self.sample_rate
        aligned_end_lsl = aligned_start_lsl + len(aligned_samples) / self.sample_rate
        windows, spans = analyze_relative_sound_levels(
            aligned_samples,
            sample_rate=self.sample_rate,
            start_lsl=aligned_start_lsl,
            baseline_dbfs=self.baseline_dbfs,
            window_sec=self.level_window_sec,
            stack_db=self.level_stack_db,
        )
        events = [
            {
                "label": span["label"],
                "timestamp_lsl": span["start_lsl"],
                "duration_sec": span["duration_sec"],
                "details": {
                    "mean_increase_db": span["mean_increase_db"],
                    "maximum_increase_db": span["maximum_increase_db"],
                    "window_count": span["window_count"],
                },
            }
            for span in spans
        ]

        wav_path = os.path.join(output_dir, f"{stem}_environment_audio.wav")
        json_path = os.path.join(output_dir, f"{stem}_environment_audio.json")
        figure_path = os.path.join(
            output_dir,
            f"{stem}_environment_audio_levels.png",
        )
        temporary_wav_path = f"{wav_path}.tmp.wav"
        wavfile.write(
            temporary_wav_path,
            int(round(self.sample_rate)),
            aligned_samples.astype(np.float32),
        )
        os.replace(temporary_wav_path, wav_path)
        figure_error = None
        try:
            temporary_figure_path = f"{figure_path}.tmp.png"
            save_sound_level_figure(
                temporary_figure_path,
                aligned_samples,
                sample_rate=self.sample_rate,
                start_lsl=aligned_start_lsl,
                baseline_dbfs=self.baseline_dbfs,
                microphone_name=self.microphone_name,
                windows=windows,
                spans=spans,
            )
            os.replace(temporary_figure_path, figure_path)
        except Exception as exc:
            figure_error = str(exc)
            figure_path = None
            print(f"[audio] Could not create sound overview image: {exc}")
        result = {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "wav_path": wav_path,
            "json_path": json_path,
            "figure_path": figure_path,
            "figure_error": figure_error,
            "microphone": self.microphone_name,
            "sample_rate_hz": self.sample_rate,
            "sample_count": len(aligned_samples),
            "eeg_start_lsl": float(eeg_start_lsl),
            "eeg_end_lsl": float(eeg_end_lsl),
            "audio_start_lsl": aligned_start_lsl,
            "audio_end_lsl": aligned_end_lsl,
            "start_offset_from_eeg_sec": aligned_start_lsl - float(eeg_start_lsl),
            "end_offset_from_eeg_sec": aligned_end_lsl - float(eeg_end_lsl),
            "baseline_rms_dbfs": self.baseline_dbfs,
            "baseline_file": self.baseline.get("json_path"),
            "level_window_sec": self.level_window_sec,
            "level_stack_db": self.level_stack_db,
            "windows": windows,
            "spans": spans,
            "events": events,
            "stream_status_messages": list(self._status_messages),
        }
        temporary_path = f"{json_path}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as output_file:
            json.dump(result, output_file, indent=2)
        os.replace(temporary_path, json_path)
        return result
