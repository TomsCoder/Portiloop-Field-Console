# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Reusable continuous Portiloop recorder with LSL markers and FIF export."""

from __future__ import annotations

import json
import os
import queue
import sqlite3
import threading
import time
from datetime import datetime, timezone

import mne
import numpy as np
import pylsl
from pylsl import StreamInfo, StreamOutlet

from tmda_pav.config.montage import BIAS_LOCATION, HARDWARE_REFERENCE
from tmda_pav.experiment.task_session import atomic_write_csv
from tmda_pav.recording.audio_latency_metadata import (
    audit_from_task_metadata,
    embed_audio_latency_audit,
)
from tmda_pav.recording.lsl import connect_lsl, timestamp_derived_sample_rate
from tmda_pav.recording.montage import recording_hardware_reference
from tmda_pav.recording.reference_metadata import acquisition_reference_audit, embed_reference_audit


class ContinuousLSLRecorder:
    """Receive EEG continuously while writing recoverable chunks on another thread."""

    def __init__(
        self,
        output_dir: str,
        *,
        task_name: str,
        target_stream: str,
        channel_names: list[str],
        channel_types: list[str],
        metadata: dict | None = None,
        sound_recorder=None,
        correction_factor: float = 1.0,
        commit_interval_sec: float = 2.0,
        resume: bool = False,
    ):
        self.output_dir = output_dir
        self.task_name = task_name
        self.target_stream = target_stream
        self.channel_types = list(channel_types)
        self.correction_factor = float(correction_factor)
        self.sound_recorder = sound_recorder
        self.commit_interval_sec = float(commit_interval_sec)
        self.resume = bool(resume)
        self.inlet, self.nominal_rate, self.channel_count, stream_labels = connect_lsl(
            target_stream,
            buffer_seconds=360.0,
        )
        if len(channel_names) != self.channel_count:
            raise ValueError(
                f"The montage defines {len(channel_names)} channels but the LSL stream "
                f"contains {self.channel_count}."
            )
        if len(self.channel_types) != self.channel_count:
            raise ValueError(
                f"The montage defines {len(self.channel_types)} channel types but the LSL "
                f"stream contains {self.channel_count} channels."
            )
        self.channel_names = list(channel_names or stream_labels)
        self.metadata = dict(metadata or {})
        self.hardware_reference = recording_hardware_reference(output_dir, self.metadata)
        self.metadata.update({
            "task_name": task_name,
            "nominal_sample_rate_hz": self.nominal_rate,
            "channel_count": self.channel_count,
            "channel_names": self.channel_names,
            "channel_types": self.channel_types,
            "hardware_reference": self.hardware_reference,
            "bias_location": BIAS_LOCATION,
            "correction_factor": self.correction_factor,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        })

        os.makedirs(output_dir, exist_ok=True)
        self.live_path = os.path.join(output_dir, f"{task_name}_eeg_live.sqlite3")
        self._initialize_database()
        marker_info = StreamInfo(
            f"{task_name.upper()}Markers",
            "Markers",
            1,
            0,
            "string",
            f"fatiguemmn_{task_name}_{os.getpid()}",
        )
        self.marker_outlet = StreamOutlet(marker_info)

        self._stop_event = threading.Event()
        self._disk_commands: queue.Queue = queue.Queue()
        self._disk_stopped = threading.Event()
        self._data_lock = threading.Lock()
        self._events_lock = threading.Lock()
        self._data_chunks: list[np.ndarray] = []
        self._timestamp_chunks: list[np.ndarray] = []
        self._events: list[dict] = []
        if self.resume:
            self._load_existing_recording()
        self.acquisition_error: str | None = None
        self.writer_error: str | None = None
        self._acquisition_thread = threading.Thread(
            target=self._acquisition_loop,
            name=f"{task_name}-LSL-receiver",
            daemon=True,
        )
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name=f"{task_name}-disk-writer",
            daemon=True,
        )
        self._started = False

    def _initialize_database(self) -> None:
        with sqlite3.connect(self.live_path) as connection:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS metadata "
                "(key TEXT PRIMARY KEY, value_json TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS eeg_chunks ("
                "chunk_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "n_samples INTEGER NOT NULL, n_channels INTEGER NOT NULL, "
                "first_timestamp REAL NOT NULL, last_timestamp REAL NOT NULL, "
                "data_float64 BLOB NOT NULL, timestamps_float64 BLOB NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "event_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "label TEXT NOT NULL, timestamp_lsl REAL NOT NULL, "
                "details_json TEXT NOT NULL)"
            )
            for key, value in self.metadata.items():
                connection.execute(
                    "INSERT OR REPLACE INTO metadata(key, value_json) VALUES (?, ?)",
                    (str(key), json.dumps(value)),
                )
            connection.commit()

    def _load_existing_recording(self) -> None:
        """Restore committed chunks/events so a resumed export contains prior blocks."""
        with sqlite3.connect(self.live_path) as connection:
            for n_samples, n_channels, data_blob, timestamp_blob in connection.execute(
                "SELECT n_samples, n_channels, data_float64, timestamps_float64 "
                "FROM eeg_chunks ORDER BY chunk_id"
            ):
                if int(n_channels) != self.channel_count:
                    raise ValueError(
                        "The interrupted recording channel count does not match the current stream."
                    )
                self._data_chunks.append(
                    np.frombuffer(data_blob, dtype=np.float64)
                    .reshape(int(n_samples), int(n_channels))
                    .copy()
                )
                self._timestamp_chunks.append(
                    np.frombuffer(timestamp_blob, dtype=np.float64).copy()
                )
            for label, timestamp_lsl, details_json in connection.execute(
                "SELECT label, timestamp_lsl, details_json FROM events ORDER BY event_id"
            ):
                try:
                    details = json.loads(details_json)
                except (TypeError, json.JSONDecodeError):
                    details = {}
                self._events.append({
                    "label": str(label),
                    "timestamp_lsl": float(timestamp_lsl),
                    "duration_sec": 0.0,
                    "details": details,
                })

    def start(self) -> None:
        if self._started:
            return
        if self.sound_recorder is not None:
            self.sound_recorder.start()
        self._started = True
        self._writer_thread.start()
        self._acquisition_thread.start()

    def mark(self, label: str, *, timestamp: float | None = None, **details) -> float:
        """Store an event locally, in the recovery database, and on an LSL outlet."""
        event_time = float(pylsl.local_clock() if timestamp is None else timestamp)
        event_row = {
            "label": str(label),
            "timestamp_lsl": event_time,
            "duration_sec": 0.0,
            "details": dict(details),
        }
        with self._events_lock:
            self._events.append(event_row)
        self._disk_commands.put(("event", event_row))
        try:
            self.marker_outlet.push_sample([str(label)], timestamp=event_time)
        except Exception as exc:
            print(f"[WARNING] Could not publish LSL marker '{label}': {exc}")
        return event_time

    def _acquisition_loop(self) -> None:
        max_samples = max(32, int(round(self.nominal_rate * 0.25)))
        try:
            while not self._stop_event.is_set():
                chunk, timestamps = self.inlet.pull_chunk(
                    timeout=0.2,
                    max_samples=max_samples,
                )
                if not chunk:
                    continue
                data_chunk = np.ascontiguousarray(chunk, dtype=np.float64)
                timestamp_chunk = np.ascontiguousarray(timestamps, dtype=np.float64)
                with self._data_lock:
                    self._data_chunks.append(data_chunk)
                    self._timestamp_chunks.append(timestamp_chunk)
                self._disk_commands.put(("chunk", data_chunk, timestamp_chunk))
        except Exception as exc:
            self.acquisition_error = str(exc)

    def _writer_loop(self) -> None:
        connection = None
        pending = 0
        last_commit = time.monotonic()
        try:
            connection = sqlite3.connect(self.live_path)
            while True:
                timeout = max(
                    0.0,
                    self.commit_interval_sec - (time.monotonic() - last_commit),
                )
                try:
                    command = self._disk_commands.get(timeout=timeout)
                except queue.Empty:
                    command = ("flush",)
                command_type = command[0]
                if command_type == "chunk":
                    _, data, timestamps = command
                    connection.execute(
                        "INSERT INTO eeg_chunks("
                        "n_samples, n_channels, first_timestamp, last_timestamp, "
                        "data_float64, timestamps_float64) VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            int(data.shape[0]),
                            int(data.shape[1]),
                            float(timestamps[0]),
                            float(timestamps[-1]),
                            sqlite3.Binary(data.tobytes(order="C")),
                            sqlite3.Binary(timestamps.tobytes(order="C")),
                        ),
                    )
                    pending += 1
                elif command_type == "event":
                    event_row = command[1]
                    connection.execute(
                        "INSERT INTO events(label, timestamp_lsl, details_json) "
                        "VALUES (?, ?, ?)",
                        (
                            event_row["label"],
                            event_row["timestamp_lsl"],
                            json.dumps(event_row["details"]),
                        ),
                    )
                    pending += 1
                elif command_type == "stop":
                    connection.commit()
                    break
                elif command_type == "flush_sync":
                    completed = command[1]
                    connection.commit()
                    pending = 0
                    last_commit = time.monotonic()
                    completed.set()
                if command_type == "flush" or (
                    pending
                    and time.monotonic() - last_commit >= self.commit_interval_sec
                ):
                    connection.commit()
                    pending = 0
                    last_commit = time.monotonic()
        except Exception as exc:
            self.writer_error = str(exc)
        finally:
            if connection is not None:
                connection.close()
            self._disk_stopped.set()

    def stop(self) -> None:
        if not getattr(self, "_started", False):
            return
        self._stop_event.set()
        self._acquisition_thread.join(timeout=3.0)
        try:
            if self.sound_recorder is not None:
                self.sound_recorder.stop()
        finally:
            self._disk_commands.put(("stop",))
            self._disk_stopped.wait(timeout=30.0)
            self._writer_thread.join(timeout=2.0)
        self._started = False
        if self.acquisition_error:
            print(f"[WARNING] LSL acquisition ended with an error: {self.acquisition_error}")
        if self.writer_error:
            print(f"[WARNING] Live EEG writer ended with an error: {self.writer_error}")

    def flush(self, timeout: float = 30.0) -> None:
        """Synchronously commit every queued EEG chunk and marker to SQLite."""
        if not getattr(self, "_started", False):
            return
        completed = threading.Event()
        self._disk_commands.put(("flush_sync", completed))
        if not completed.wait(timeout=timeout):
            raise TimeoutError("Timed out while committing the live EEG checkpoint.")
        if self.writer_error:
            raise RuntimeError(self.writer_error)

    @property
    def chunk_count(self) -> int:
        """Return the current chunk position for isolating a resumed segment."""
        with self._data_lock:
            return len(self._data_chunks)

    @property
    def latest_timestamp(self) -> float | None:
        with self._data_lock:
            return float(self._timestamp_chunks[-1][-1]) if self._timestamp_chunks else None

    def snapshot_interval(
        self, start_lsl: float, end_lsl: float, *, first_chunk: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Copy only a short interval, without copying the full recording.

        ``first_chunk`` excludes earlier acquisition segments when local-clock
        timestamps overlap after a computer restart.
        """
        selected = []
        with self._data_lock:
            for index in range(len(self._timestamp_chunks) - 1, first_chunk - 1, -1):
                times = self._timestamp_chunks[index]
                if times[-1] < start_lsl:
                    break
                mask = (times >= start_lsl) & (times <= end_lsl)
                if np.any(mask):
                    selected.append((self._data_chunks[index][mask], times[mask]))
        if not selected:
            return np.empty((0, self.channel_count)), np.empty(0)
        selected.reverse()
        return np.concatenate([data for data, _ in selected]), np.concatenate([times for _, times in selected])

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        with self._data_lock:
            data_chunks = list(self._data_chunks)
            timestamp_chunks = list(self._timestamp_chunks)
        if not data_chunks:
            return (
                np.empty((0, self.channel_count), dtype=float),
                np.empty(0, dtype=float),
            )
        data = np.concatenate(data_chunks, axis=0)
        timestamps = np.concatenate(timestamp_chunks)
        order = np.argsort(timestamps)
        return data[order], timestamps[order]

    def events(self) -> list[dict]:
        with self._events_lock:
            return [dict(event) for event in self._events]

    def save(self, stem: str, *, event_codes: dict[str, int], description: str = "") -> dict:
        """Export NPZ, event CSV, and MNE FIF with annotations and STI 014."""
        self.flush()
        recorder_metadata = dict(getattr(self, "metadata", {}) or {})
        hardware_reference = recorder_metadata.get("hardware_reference") or HARDWARE_REFERENCE
        data, timestamps = self.snapshot()
        if timestamps.size < 2:
            raise RuntimeError("Not enough EEG samples were received to save the recording.")
        export_parent = os.path.dirname(os.path.join(self.output_dir, stem))
        os.makedirs(export_parent, exist_ok=True)
        events = self.events()
        sound_result = None
        if self.sound_recorder is not None:
            sound_result = self.sound_recorder.save_for_eeg(
                self.output_dir,
                stem,
                eeg_start_lsl=float(timestamps[0]),
                eeg_end_lsl=float(timestamps[-1]),
            )
            events.extend(sound_result["events"])
            events.sort(key=lambda event: float(event["timestamp_lsl"]))
        data_uv = data * self.correction_factor
        effective_rate = timestamp_derived_sample_rate(timestamps, self.nominal_rate)
        npz_path = os.path.join(self.output_dir, f"{stem}_eeg_raw.npz")
        fif_path = os.path.join(self.output_dir, f"{stem}_raw.fif")
        event_path = os.path.join(self.output_dir, f"{stem}_events.csv")
        temporary_npz_path = f"{npz_path}.tmp.npz"
        np.savez_compressed(
            temporary_npz_path,
            data=data_uv,
            timestamps=timestamps,
            channel_labels=np.asarray(self.channel_names),
            channel_types=np.asarray(self.channel_types),
            fs_nominal=self.nominal_rate,
            fs_effective=effective_rate,
            events_json=json.dumps(events),
            sound_recording_json=json.dumps(sound_result or {}),
            metadata_json=json.dumps(recorder_metadata, sort_keys=True),
        )
        os.replace(temporary_npz_path, npz_path)
        event_rows = [
            {
                "event_index": index + 1,
                "label": event["label"],
                "timestamp_lsl": event["timestamp_lsl"],
                "duration_sec": float(event.get("duration_sec", 0.0)),
                "details_json": json.dumps(event["details"], sort_keys=True),
            }
            for index, event in enumerate(events)
        ]
        atomic_write_csv(
            event_path,
            event_rows,
            ["event_index", "label", "timestamp_lsl", "duration_sec", "details_json"],
        )

        info = mne.create_info(
            ch_names=self.channel_names,
            sfreq=effective_rate,
            ch_types=self.channel_types,
        )
        raw = mne.io.RawArray(data_uv.T * 1e-6, info, verbose=False)
        raw.set_montage(
            mne.channels.make_standard_montage("standard_1020"),
            match_case=False,
            on_missing="ignore",
            verbose=False,
        )
        fif_description = (
            f"Task: {self.task_name}; hardware reference: {hardware_reference}; "
            f"BIAS OUT: {BIAS_LOCATION}; LSL nominal rate: {self.nominal_rate:.6g} Hz; "
            f"timestamp-derived rate: {effective_rate:.6g} Hz. {description}"
        )
        latency_audit = audit_from_task_metadata(recorder_metadata)
        if latency_audit is not None:
            fif_description = embed_audio_latency_audit(fif_description, latency_audit)
        raw.info["description"] = embed_reference_audit(fif_description, acquisition_reference_audit(hardware_reference))
        raw.set_meas_date(datetime.now(timezone.utc).replace(microsecond=0))

        annotation_onsets = []
        annotation_durations = []
        annotation_descriptions = []
        sti = np.zeros((1, len(timestamps)), dtype=np.float64)

        def nearest_sample_index(timestamp_lsl: float) -> int:
            index = int(np.searchsorted(timestamps, timestamp_lsl))
            index = int(np.clip(index, 0, len(timestamps) - 1))
            if index > 0 and abs(timestamps[index - 1] - timestamp_lsl) < abs(
                timestamps[index] - timestamp_lsl
            ):
                index -= 1
            return index

        for event in events:
            index = nearest_sample_index(float(event["timestamp_lsl"]))
            requested_duration = max(0.0, float(event.get("duration_sec", 0.0)))
            if requested_duration:
                end_index = nearest_sample_index(
                    float(event["timestamp_lsl"]) + requested_duration
                )
                duration = max(0.0, (end_index - index) / effective_rate)
            else:
                duration = 0.0
            label = str(event["label"])
            annotation_onsets.append(index / effective_rate)
            annotation_durations.append(duration)
            annotation_descriptions.append(label)
            code = event_codes.get(label)
            if code is not None:
                sti[0, index] += float(code)
        raw.set_annotations(
            mne.Annotations(
                onset=annotation_onsets,
                duration=annotation_durations,
                description=annotation_descriptions,
            )
        )
        raw.add_channels(
            [
                mne.io.RawArray(
                    sti,
                    mne.create_info(["STI 014"], effective_rate, ["stim"]),
                    verbose=False,
                )
            ],
            force_update_info=True,
        )
        if fif_path.endswith("_raw.fif"):
            temporary_fif_path = f"{fif_path[:-8]}_tmp_raw.fif"
        else:
            temporary_fif_path = f"{fif_path}.tmp_raw.fif"
        raw.save(temporary_fif_path, overwrite=True)
        os.replace(temporary_fif_path, fif_path)
        return {
            "fif_path": fif_path,
            "npz_path": npz_path,
            "event_path": event_path,
            "live_path": self.live_path,
            "sample_count": len(timestamps),
            "effective_rate_hz": effective_rate,
            "sound_recording": sound_result,
        }
