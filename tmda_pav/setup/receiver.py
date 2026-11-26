# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Responsive background LSL receiver for the setup console."""

from __future__ import annotations

import queue
import threading

import numpy as np
import pylsl
from pylsl import StreamInlet, resolve_streams

from tmda_pav.recording.lsl import extract_stream_labels


class LSLReceiver:
    """Pull short LSL chunks without blocking Tk's user-interface thread."""

    def __init__(self, stream_name: str):
        self.stream_name = stream_name
        self.chunks = queue.Queue(maxsize=500)
        self.stop_event = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        self.state = {
            "phase": "idle",
            "error": "",
            "fs": 0.0,
            "n_channels": 0,
            "stream_labels": [],
            "stream_name": "",
            "source_id": "",
            "last_timestamp": None,
            "queue_overflows": 0,
        }

    def start(self) -> None:
        """Start receiving unless the worker is already active."""
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(
            target=self._run,
            name="PortiloopLSL",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        """Request shutdown and briefly wait for the worker to finish."""
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.5)

    def snapshot(self) -> dict:
        """Return a thread-safe copy of connection state for the UI."""
        with self.lock:
            return dict(self.state)

    def _set_state(self, **updates) -> None:
        with self.lock:
            self.state.update(updates)

    def _run(self) -> None:
        inlet = None
        try:
            self._set_state(phase="searching", error="")
            streams = resolve_streams(wait_time=5.0)
            matches = [
                stream for stream in streams
                if stream.name().strip().lower() == self.stream_name.strip().lower()
            ]
            if not matches:
                available = ", ".join(sorted({stream.name() for stream in streams}))
                suffix = f" Available: {available}" if available else ""
                raise RuntimeError(f"LSL stream '{self.stream_name}' was not found.{suffix}")

            flags = pylsl.proc_clocksync | pylsl.proc_dejitter | pylsl.proc_monotonize
            inlet = StreamInlet(matches[0], max_buflen=30, processing_flags=flags)
            info = inlet.info()
            sample_rate = float(info.nominal_srate())
            channel_count = int(info.channel_count())
            self._set_state(
                phase="connected",
                fs=sample_rate,
                n_channels=channel_count,
                stream_labels=extract_stream_labels(
                    info,
                    channel_count,
                    first_channel_number=1,
                ),
                stream_name=info.name(),
                source_id=info.source_id(),
            )

            max_samples = max(1, int(sample_rate * 0.25)) if sample_rate > 0 else 64
            while not self.stop_event.is_set():
                chunk, timestamps = inlet.pull_chunk(timeout=0.2, max_samples=max_samples)
                if not chunk:
                    continue
                payload = (
                    np.asarray(chunk, dtype=float),
                    np.asarray(timestamps, dtype=float),
                )
                try:
                    self.chunks.put_nowait(payload)
                except queue.Full:
                    try:
                        self.chunks.get_nowait()
                    except queue.Empty:
                        pass
                    self.chunks.put_nowait(payload)
                    state = self.snapshot()
                    self._set_state(queue_overflows=state["queue_overflows"] + 1)
                self._set_state(last_timestamp=float(timestamps[-1]))
        except Exception as exc:
            self._set_state(phase="error", error=str(exc))
        finally:
            if inlet is not None:
                try:
                    inlet.close_stream()
                except Exception:
                    pass
            if self.stop_event.is_set():
                self._set_state(phase="stopped")

