# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Connect to an LSL stream with clock-corrected timestamps."""

from __future__ import annotations

import math

import numpy as np
import pylsl
from pylsl import StreamInlet, resolve_streams


def timestamp_derived_sample_rate(timestamps, nominal_rate: float) -> float:
    """Estimate acquisition rate without counting pauses between resumed segments."""
    times = np.asarray(timestamps, dtype=float).reshape(-1)
    if len(times) < 2:
        return float(nominal_rate)
    intervals = np.diff(np.sort(times))
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    if not len(intervals):
        return float(nominal_rate)
    typical_interval = float(np.median(intervals))
    if not math.isfinite(typical_interval) or typical_interval <= 0:
        return float(nominal_rate)
    # Process restarts and temporary disconnects create large timestamp gaps but
    # no missing samples in the concatenated FIF data matrix.
    in_segment = intervals <= typical_interval * 5.0
    if np.any(in_segment):
        typical_interval = float(np.median(intervals[in_segment]))
    return 1.0 / typical_interval


def extract_stream_labels(
    info,
    channel_count: int,
    *,
    first_channel_number: int = 0,
) -> list[str]:
    """Read labels from LSL XML, falling back to numbered channel names."""
    labels = [
        f"ch{index + first_channel_number}"
        for index in range(channel_count)
    ]
    try:
        channel = info.desc().child("channels").child("channel")
        for index in range(channel_count):
            label = channel.child_value("label")
            if label:
                labels[index] = label
            channel = channel.next_sibling()
    except Exception:
        pass
    return labels


def connect_lsl(target_name: str, *, buffer_seconds: float = 360.0):
    """Resolve a named stream and return its inlet, rate, count, and labels.

    Clock synchronization, dejittering, and monotonic timestamps are enabled so
    EEG samples share the local-clock domain used for stimuli and responses.
    """
    try:
        requested_buffer = float(buffer_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("LSL buffer duration must be a positive number of seconds.") from exc
    if not math.isfinite(requested_buffer) or requested_buffer <= 0:
        raise ValueError("LSL buffer duration must be a positive number of seconds.")
    # pylsl 1.18 passes this argument directly to a ctypes C-int parameter.
    # Explicit conversion avoids ctypes.ArgumentError when callers use 360.0.
    max_buffer_seconds = int(math.ceil(requested_buffer))

    print("\nResolving LSL streams...")
    streams = resolve_streams(wait_time=5.0)
    if not streams:
        raise RuntimeError("No LSL streams found.")
    matches = [
        stream for stream in streams
        if stream.name().strip().lower() == target_name.strip().lower()
    ]
    if not matches:
        available = ", ".join(sorted({stream.name() for stream in streams}))
        raise RuntimeError(f"Stream '{target_name}' not found. Available: {available}")
    flags = pylsl.proc_clocksync | pylsl.proc_dejitter | pylsl.proc_monotonize
    inlet = StreamInlet(
        matches[0],
        max_buflen=max_buffer_seconds,
        processing_flags=flags,
    )
    info = inlet.info()
    sample_rate = float(info.nominal_srate())
    channel_count = int(info.channel_count())
    print(f"Connected: {info.name()} | fs={sample_rate:.2f} Hz | n_ch={channel_count}")
    print("  LSL clock sync ENABLED (timestamps mapped into local_clock domain)")
    return inlet, sample_rate, channel_count, extract_stream_labels(info, channel_count)
