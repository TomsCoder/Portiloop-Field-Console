# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# pip install numpy pandas scipy psychopy pylsl mne
#
# Requires PsychoPy (millisecond-precision audio timing + keyboard timestamps)
# and pylsl (to talk to the Portiloop LSL stream).
#
# This file is the shared persistent recording engine. The smaller root scripts
# resting_state.py, oddball_active_training.py, oddball_active.py, and
# oddball_passive.py select one phase without duplicating acquisition logic.
#
# Conditions (labels only):
#   Multi-feature auditory oddball paradigm (see Protocol.docx):
#     - Standards: 200 ms noise bursts (white or pink)
#     - Deviants:  same noise burst with a silent gap inserted at a fixed
#                  latency inside the burst:
#                    - 'dev5' = 5 ms gap  (near/below detection threshold)
#                    - 'dev10' = 10 ms gap
#                    - 'dev15' = 15 ms gap
#
# Objective:
#   1) Present the oddball stream with fixed SOA = 600 ms (200 ms stim +
#      400 ms ISI), using pseudo-random standard run-lengths of 1/2/3
#      (probabilities .50/.35/.15) before each deviant, and pseudo-random,
#      block-balanced deviant types (no two deviants ever adjacent, since
#      every run length is >= 1).
#   2) Collect continuous go/no-go button-press responses (any key press =
#      "I perceived a deviant"), classify each press as a HIT (falls in
#      200-1000 ms after a deviant onset, first press per deviant only) or
#      a FALSE ALARM (any other press).
#   3) Simultaneously record the raw Portiloop EEG (all channels) from the
#      LSL stream "Portiloop Raw Data" in a background thread, and push an
#      LSL marker at every stimulus onset. Markers + raw EEG + keypress
#      timestamps are ALL stamped using pylsl.local_clock(), i.e. the very
#      same time domain the Portiloop stream itself uses, so everything can
#      be aligned / epoched offline (e.g. in MNE) without any manual
#      re-synchronization step.
#
# IMPORTANT NOTES / THINGS TO ADAPT:
#   - GAP_ONSET_SEC (fixed latency of the gap inside the 200 ms burst) and
#     NOISE_TYPE ("white" or "pink") are placeholders; set them to match
#     your finalized protocol / pilot data.
#   - The Protocol recommends an individual psychophysical pre-test to set
#     gap durations per participant. That pre-test is NOT implemented here;
#     this script assumes fixed group-level gap durations (GAP_DURATIONS).
#   - Electrode montage: TP10, Fz, Cz, FC1, FC2, Pz, EOG1, EOG2.
#     Hardware REF is TP9 (left mastoid) and BIAS OUT is on the left earlobe.
#     The channel order is defined in tmda_pav/config/montage.py and overrides
#     generic labels from the LSL stream.
#   - Audio timing accuracy depends on your PsychoPy audio backend. PTB
#     (Psychtoolbox) generally gives the best onset precision; install
#     'psychtoolbox' for best results (pip install psychtoolbox).
#
# Pipeline:
#   1) Connect to the LSL stream "Portiloop Raw Data" (fs, n_ch, labels).
#   2) Start a background thread that continuously pulls raw EEG chunks and
#      buffers them (timestamps in the pylsl local_clock domain).
#   3) Open a small PsychoPy window: an instructions screen (wait for SPACE
#      to start), then a static "recording" indicator that stays on screen
#      for the whole session. This window is also what gives the keyboard
#      focus it needs to reliably capture key presses -- without an open
#      PsychoPy window, key events are not reliably captured system-wide.
#   4) Build the full trial sequence (stim type per trial), then PRE-GENERATE
#      every trial's audio buffer and psychopy Sound object before starting.
#      This -- plus disabling the garbage collector for the duration of the
#      loop -- moves all the expensive work (noise synthesis, Sound-object
#      creation) OFF the timing-critical path so the SOA doesn't jitter.
#   5) Run the trial loop: at each scheduled SOA boundary, play the
#      pre-built stimulus and push a marker stamped with the actual
#      playback-trigger time.
#   6) After 15 minutes, compute a rapid cluster MMN while EEG recording
#      continues. The experimenter can stop and save or append repeated
#      3-minute oddball extensions, each followed by another rapid QC.
#   7) After the final decision, classify responses into hits/misses/false alarms, compute overall +
#      per-sub-block (attentional fatigue) summary metrics, save everything
#      to disk, and make a quick summary PDF plot.
#
# Input:
#   - LSL stream: "Portiloop Raw Data" (raw EEG, all channels)
#   - Keyboard: RESPONSE_KEY presses via PsychoPy
#
# Output (in ../oddball_data, auto-incremented like the other scripts):
#   - oddball_behavior_XX.csv   : one row per trial (stim type, onset times,
#                                  response/RT/outcome) + a SUMMARY row
#   - oddball_keypresses_XX.csv : every recorded key press, raw (no classification)
#   - oddball_false_alarms_XX.csv : timestamp of every unmatched key press
#   - oddball_eeg_raw_XX.npz    : raw EEG samples + LSL timestamps + labels (numpy backup)
#   - oddball_eeg_XX_raw.fif    : same raw EEG as an MNE/Brainstorm-readable FIF file,
#                                  with stimulus (STD/DEV5/DEV10/DEV15) and response (HIT/FA)
#                                  events embedded as annotations -> import this one into
#                                  Brainstorm (File > Import > MEG/EEG: FIF) for analysis.
#   - oddball_summary_XX.pdf    : hit rate / FA count / mean RT per sub-block
#   - rapid_mmn_qc_XX.png       : rapid cluster ERP/difference-wave checkpoint
#   - rapid_mmn_qc.json         : QC measures, decisions, and extension metadata
#   - oddball_eeg_live.sqlite3  : append-only continuous EEG recovery recording,
#                                  committed at least once per second while LSL runs
#   - checkpoints/              : atomically updated trial/key logs and checkpoint state
#
# TIMING NOTE: for best precision, run this from a plain terminal (or
# PyCharm's "Run", never "Debug") with other heavy applications closed.
# Running under a debugger adds per-line overhead that can reintroduce
# jitter no amount of pre-generation can fully absorb.


import os
import platform
import json
import time
import threading
import queue
import sqlite3
import gc
import argparse
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

from psychopy import prefs
from tmda_pav.audio.output import (
    audio_volume_factor,
    configure_psychopy_audio,
    requested_audio_device,
    requested_audio_library,
    requested_audio_volume_pct,
)

REQUESTED_AUDIO_DEVICE = requested_audio_device()
REQUESTED_AUDIO_LIBRARY = requested_audio_library()
REQUESTED_AUDIO_VOLUME_PCT = requested_audio_volume_pct()
AUDIO_VOLUME_FACTOR = audio_volume_factor(REQUESTED_AUDIO_VOLUME_PCT)
configure_psychopy_audio(prefs, REQUESTED_AUDIO_DEVICE, REQUESTED_AUDIO_LIBRARY)
from psychopy import sound, visual, event, gui
from psychopy.hardware import keyboard
from psychopy.clock import Clock

import pylsl
from pylsl import StreamInfo, StreamOutlet
from tmda_pav.audio.stimuli import load_normalized_wav, make_noise_burst
from tmda_pav.audio.monitoring import (
    SynchronizedSoundRecorder,
    find_environment_baseline,
)
from tmda_pav.config.montage import (
    CHANNEL_NAMES,
    CHANNEL_TYPES,
    HARDWARE_REFERENCE,
    BIAS_LOCATION,
    TARGET_LSL_STREAM,
    load_recording_montage,
)
from tmda_pav.recording.montage import preserve_run_montage
from tmda_pav.config.database import (
    calibration_file,
    environment_directory,
    requested_database_dir,
    session_directory,
)
from tmda_pav.config.laptop import load_laptop_audio_latency
from tmda_pav.recording.audio_latency_metadata import (
    build_audio_latency_audit,
    embed_audio_latency_audit,
)
from tmda_pav.recording.reference_metadata import acquisition_reference_audit, embed_reference_audit
from tmda_pav.analysis.rapid_mmn import (
    compute_rapid_mmn_qc as compute_deviant_specific_rapid_mmn_qc,
    save_rapid_mmn_qc_plot as save_deviant_specific_rapid_mmn_qc_plot,
    serialize_rapid_mmn_qc as serialize_deviant_specific_rapid_mmn_qc,
)
from tmda_pav.experiment.behavior import classify_responses, summarize_blocks
from tmda_pav.experiment.modes import resolve_oddball_mode
from tmda_pav.experiment.progress import (
    configure_task_plan,
    initialize_task_state,
    load_task_state,
    mark_task_completed,
    mark_task_interrupted,
    update_task_progress,
)
from tmda_pav.experiment.session import clean_identifier
from tmda_pav.experiment.task_session import (
    build_task_run_name,
    clean_optional_suffix,
    find_resumable_task_run,
    next_task_iteration,
    task_run_iteration,
)
from tmda_pav.experiment.trials import (
    build_blocked_trial_sequence,
    build_trial_sequence,
)
from tmda_pav.recording.lsl import connect_lsl, timestamp_derived_sample_rate


# =========================
# Settings
# =========================
TARGET_NAME = TARGET_LSL_STREAM
CORRECTION_FACTOR = 1.0     # Portiloop hardware calibration factor (same one used in the
                             # baseline scripts) applied uniformly to all raw channels before
                             # saving, so the FIF/npz amplitudes are in the same units (uV)
                             # as your other recordings.

# Channel labels/types for the 8-channel Portiloop stream, in physical input order.
CH_TYPES = list(CHANNEL_TYPES)
CH_NAMES_OVERRIDE = list(CHANNEL_NAMES)
# NOTE (to revisit): CORRECTION_FACTOR is currently applied uniformly to all 8 channels,
# including the 2 EOG channels. This has NOT been verified per-channel -- confirm the
# Portiloop calibration before treating the saved amplitudes as absolute uV.

AMPLITUDE = 0.5             # peak amplitude of the noise bursts, 0-1 (full scale = 1.0).
                             # Calibrate the actual presentation level (dB SPL) at the
                             # headphones with a sound level meter before data collection.
AUDIO_LATENCY_SEC = 0.0     # fallback; replaced after argument parsing by the selected
                             # laptop/output electrical-loopback calibration when available.

FS_AUDIO = 44100.0          # audio sample rate used to synthesize stimuli
STIM_DUR_SEC = 0.200        # duration of each noise burst (200 ms)
ISI_SEC = 0.400             # silent gap between bursts (400 ms)
SOA_SEC = STIM_DUR_SEC + ISI_SEC  # stimulus onset asynchrony = 600 ms

DURATION_SEC = 900.0        # total active oddball duration (15 minutes -> ~1500 trials)

NOISE_TYPE = "pink"        # "white" or "pink"
NOISE_RMS_TARGET = 0.20     # RMS of every ramped noise token before gap insertion and level scaling
GAP_DURATIONS = {           # deviant gap durations in seconds
    "dev5":  0.005,         # near/below perceptual threshold for most listeners
    "dev10": 0.010,         # clearer deviant for stronger MMN / latency comparisons
    "dev15": 0.015,         # clearly audible deviant
}

DEVIANT_TYPES = list(GAP_DURATIONS.keys())   # ["dev5", "dev10", "dev15"]
GAP_ONSET_SEC = 0.100       # fixed latency of the gap inside the 200 ms burst
RAMP_MS_STIM = 1.0          # onset/offset cosine ramp of the whole burst (ms).
                             # 2 ms is enough to prevent clicks while keeping the
                             # effective gap duration unaffected. Increase for softer onsets.
RAMP_MS_GAP = 1.0           # ramp applied at the edges of the inserted gap

RUN_LENGTH_PROBS = {1: 0.35, 2: 0.4, 3: 0.25}  # standard run-length distribution

# Deviants are drawn from repeating balance blocks of this size so every deviant type
# appears equally often within each block. MUST be divisible by len(DEVIANT_TYPES) = 3.
# 6 keeps the type totals within 1-2 trials of each other for a 600 s session.
DEVIANT_BLOCK_SIZE = 6      # divisible by len(DEVIANT_TYPES)

# --- Sensation-level (SL) calibration ---
SL_DB = 50.0                # expected presentation level above threshold (dB SL).
                             # The SL task is run as a SEPARATE script (sl_task.py) before
                             # this session; the result is loaded from sl_calibration.json.
                             # IMPORTANT: do NOT change system volume between the SL task
                             # and the recording -- the calibration is in digital units.

# --- Resting state settings ---
REST_DURATION_SEC = 180.0       # duration of the eyes-closed pre-task rest (3 min)
GONG_SL_DB = 40.0               # gong peak level above the participant's SL threshold

# --- Oddball block/break settings ---
BREAK_INTERVAL_SEC = 180.0  # active task time between breaks (3 min)
BREAK_DURATION_SEC = None   # None = self-paced; otherwise countdown seconds before SPACE can continue
STATUS_UPDATE_SEC = 1.0     # live timer refresh; set None to avoid flips during oddball playback
HABITUATION_STANDARDS = 10  # standards at the start of every timed block

RESPONSE_KEY = "space"      # go/no-go button
RESPONSE_WINDOW = (0.100, 1.000)  # seconds post-deviant-onset counted as a HIT
POST_BLOCK_RECORDING_SEC = 1.20   # retain ERP and response data after each block's last onset
POST_TASK_RECORDING_SEC = 1.50    # retain ERP and response data after the final onset
LIVE_SAVE_COMMIT_SEC = 1.0        # maximum normal interval between durable SQLite commits

# --- Rapid post-task MMN quality control ---
RAPID_MMN_QC_ENABLED = True
QC_EXTENSION_SEC = 180.0
QC_CLUSTER = ("Fz", "Cz", "FC1", "FC2")
QC_L_FREQ = 1.0
QC_H_FREQ = 25.0
QC_EPOCH_WINDOW = (-0.200, 0.500)
QC_BASELINE_WINDOW = (-0.200, 0.0)
QC_MMN_WINDOW = (0.100, 0.250)
QC_EPOCH_PTP_UV = 200.0
QC_MIN_ACCEPTED_PAIRS_PER_DEVIANT = 10
QC_SME_CRITERION_UV = 0.5

SUBBLOCK_SEC = 180.0        # 3 min sub-blocks for the attentional-fatigue summary

WINDOW_SIZE = (1400, 800)    # PsychoPy instructions/status window (windowed, not fullscreen)
INSTRUCTIONS_TEXT = (
    "AUDITORY GAP-DETECTION TASK\n\n"
    "You will hear a continuous stream of short noise bursts.\n"
    "Most are 'standards'. Occasionally one contains a brief silent gap.\n\n"
    "Your job: press SPACE as soon as you notice ANY change in the sound,\n"
    "even if you are not certain. Use the same finger for every response.\n\n"
    "Some gaps are near the limit of what\n"
    "can be heard -- do not worry if you miss some.\n\n"
    "We'll first record a short eyes-closed rest, then hear examples\n"
    "and complete a short practice.\n\n"
    "Press SPACE to continue."
)

EEG_PREPARATION_SCREENS = (
    (
        "ELECTRONIC DEVICES",
        "Please give phones, smart watches, wireless earbuds, and other "
        "electronic devices to the experimenter.\n\n"
        "Nearby devices should be silenced and moved away from the recording equipment.",
    ),
    (
        "POSTURE",
        "Sit upright with your back supported and your head centered.\n\n"
        "Keep both feet resting on the floor and place your hands comfortably "
        "on your thighs or the armrests.",
    ),
    (
        "RELAX",
        "Unclench your jaw and let your tongue rest.\n\n"
        "Relax your forehead, shoulders, hands, and neck while keeping the same posture.",
    ),
    (
        "MOVEMENT AND BLINKING",
        "During recordings, remain quiet and keep your head, face, and body as still "
        "as comfortably possible.\n\n"
        "Blink only when needed and avoid repeated or forceful blinks. "
        "Use the breaks for larger movements and extra blinking.",
    ),
)

FINAL_RECORDING_REMINDER = (
    "MMN TASK REMINDER\n\n"
    "Keep your EYES OPEN throughout the sound task.\n\n"
    "Use the SAME FINGER for every SPACE response.\n\n"
    "Sit upright and still. Relax your jaw, forehead, and shoulders, and blink only when needed.\n\n"
    "Press SPACE whenever you notice a change in the sound, even if you are uncertain.\n\n"
    "Press SPACE to begin."
)

# --- Portiloop input order ---
# ch1 TP10 | ch2 Fz | ch3 Cz | ch4 FC1 | ch5 FC2 | ch6 Pz
# ch7 EOG1 | ch8 EOG2
# Hardware REF: TP9 (left mastoid) | BIAS OUT: left earlobe

USE_IOHUB_KEYBOARD = False  # iohub is focus-independent but needs its own setup (often macOS
                             # Accessibility permission, separate from Input Monitoring) --
                             # leave False unless you've confirmed it starts cleanly on your
                             # machine, since a failed attempt costs several seconds every run.

DEMO_ENABLED = True         # token demo + timed practice block with feedback, before the real task
DEMO_ONLY = False           # may also be enabled with --demo-only; skips LSL, rest, and saving
TOKEN_DEMO_REPEATS = 2      # how many times each of STANDARD + each deviant is played in the demo
PRACTICE_SEC = 25.0         # duration of the practice block (with hit/miss feedback)
FEEDBACK_SEC = 0.35         # how long each feedback message stays on screen (practice only)

RNG_SEED = None             # set an int here for reproducible sequences

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
REST_END_GONG_PATH = os.path.join(SCRIPT_DIR, "assets", "rest_end_gong.wav")
# OUT_DIR is set after the subject/session prompt (see section 1 below)


# =========================
# Functions
# =========================

def make_burst(stim_type: str, fs: float, rng: np.random.Generator, amplitude: float = None):
    """Apply this task's settings to the shared noise-stimulus builder."""
    if amplitude is None:
        amplitude = AMPLITUDE
    if globals().get("MMN_PROTOCOL") is not None:
        from tmda_pav.audio.multifeature import build_multifeature_waveform
        return build_multifeature_waveform(MMN_PROTOCOL, stim_type, sample_rate=fs,
                                          rng=rng, calibrated_amplitude=amplitude)
    gap_duration = GAP_DURATIONS.get(stim_type, 0.0)
    return make_noise_burst(
        noise_type=NOISE_TYPE,
        duration_sec=STIM_DUR_SEC,
        sample_rate=fs,
        rng=rng,
        target_rms=NOISE_RMS_TARGET,
        amplitude=amplitude,
        outer_ramp_ms=RAMP_MS_STIM,
        gap_onset_sec=GAP_ONSET_SEC if gap_duration else None,
        gap_duration_sec=gap_duration,
        gap_ramp_ms=RAMP_MS_GAP,
    )


def load_normalized_gong(path: str, target_peak: float, target_fs: float = None, target_mono: bool = True):
    """Load the rest gong through the shared WAV normalization function."""
    return load_normalized_wav(
        path,
        target_peak,
        target_sample_rate=target_fs,
        mono=target_mono,
    )


def format_mmss(seconds: float) -> str:
    seconds = max(0, int(math.ceil(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def wait_sec(dur: float):
    """Idle for dur seconds while keeping the PsychoPy window responsive."""
    t_end = pylsl.local_clock() + dur
    while pylsl.local_clock() < t_end:
        try:
            win.winHandle.dispatch_events()
        except AttributeError:
            pass
        if "escape" in event.getKeys(["escape"]):
            abort_experiment_now()
        time.sleep(0.005)


class LiveSQLiteRecorder:
    """Append LSL chunks to one durable file without blocking acquisition."""

    def __init__(self, path: str, metadata: dict):
        self.path = path
        self.metadata = metadata
        self.commands = queue.Queue()
        self.thread = threading.Thread(
            target=self._run,
            name="MMNLiveDiskWriter",
            daemon=True,
        )
        self.error = None
        self._sample_count = 0
        if os.path.isfile(path):
            try:
                with sqlite3.connect(path) as connection:
                    row = connection.execute(
                        "SELECT COALESCE(SUM(n_samples), 0) FROM eeg_chunks"
                    ).fetchone()
                self._sample_count = int(row[0] or 0)
            except (sqlite3.Error, TypeError, ValueError):
                self._sample_count = 0
        self._count_lock = threading.Lock()

    def start(self):
        self.thread.start()

    def append(self, data: np.ndarray, timestamps: np.ndarray):
        data = np.ascontiguousarray(data, dtype=np.float64)
        timestamps = np.ascontiguousarray(timestamps, dtype=np.float64)
        with self._count_lock:
            self._sample_count += len(timestamps)
        self.commands.put(("chunk", data, timestamps))

    def sample_count(self) -> int:
        with self._count_lock:
            return self._sample_count

    def checkpoint(self, label: str, trials, presses, extra=None) -> bool:
        if self.error is not None or not self.thread.is_alive():
            return False
        completed = threading.Event()
        self.commands.put((
            "checkpoint",
            label,
            list(trials or []),
            list(presses or []),
            dict(extra or {}),
            completed,
        ))
        completed.wait(timeout=30.0)
        return completed.is_set() and self.error is None

    def stop(self):
        if not self.thread.is_alive():
            return
        completed = threading.Event()
        self.commands.put(("stop", completed))
        completed.wait(timeout=30.0)
        self.thread.join(timeout=2.0)

    def _run(self):
        connection = None
        pending_chunks = 0
        last_commit = time.monotonic()
        try:
            connection = sqlite3.connect(self.path)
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
                "CREATE TABLE IF NOT EXISTS checkpoints ("
                "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "label TEXT NOT NULL, saved_at_utc TEXT NOT NULL, "
                "sample_count INTEGER NOT NULL, trials_json TEXT NOT NULL, "
                "keypresses_json TEXT NOT NULL, extra_json TEXT NOT NULL)"
            )
            for key, value in self.metadata.items():
                connection.execute(
                    "INSERT OR REPLACE INTO metadata(key, value_json) VALUES (?, ?)",
                    (str(key), json.dumps(value)),
                )
            connection.commit()

            while True:
                timeout = max(0.0, LIVE_SAVE_COMMIT_SEC - (time.monotonic() - last_commit))
                try:
                    command = self.commands.get(timeout=timeout)
                except queue.Empty:
                    command = ("flush",)

                command_type = command[0]
                if command_type == "chunk":
                    _, data, timestamps = command
                    if len(timestamps):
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
                        pending_chunks += 1
                elif command_type == "checkpoint":
                    _, label, trials, presses, extra, completed = command
                    connection.execute(
                        "INSERT INTO checkpoints("
                        "label, saved_at_utc, sample_count, trials_json, "
                        "keypresses_json, extra_json) VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            label,
                            datetime.now(timezone.utc).isoformat(),
                            self.sample_count(),
                            json.dumps(trials),
                            json.dumps(presses),
                            json.dumps(extra),
                        ),
                    )
                    connection.commit()
                    pending_chunks = 0
                    last_commit = time.monotonic()
                    completed.set()
                elif command_type == "flush":
                    if pending_chunks:
                        connection.commit()
                        pending_chunks = 0
                    last_commit = time.monotonic()
                elif command_type == "stop":
                    _, completed = command
                    connection.commit()
                    completed.set()
                    break
                if (
                    pending_chunks
                    and time.monotonic() - last_commit >= LIVE_SAVE_COMMIT_SEC
                ):
                    connection.commit()
                    pending_chunks = 0
                    last_commit = time.monotonic()
        except Exception as exc:
            self.error = str(exc)
            print(f"  [WARNING] Live EEG disk writer failed: {exc}")
            while True:
                try:
                    pending = self.commands.get_nowait()
                except queue.Empty:
                    break
                if pending[0] in {"checkpoint", "stop"}:
                    pending[-1].set()
        finally:
            if connection is not None:
                connection.close()


def load_live_sqlite_recording(path: str):
    """Recover continuous EEG arrays from a live recording database."""
    data_chunks = []
    timestamp_chunks = []
    with sqlite3.connect(path) as connection:
        rows = connection.execute(
            "SELECT n_samples, n_channels, data_float64, timestamps_float64 "
            "FROM eeg_chunks ORDER BY chunk_id"
        )
        for n_samples, n_channels, data_blob, timestamp_blob in rows:
            data_chunks.append(
                np.frombuffer(data_blob, dtype=np.float64)
                .reshape(int(n_samples), int(n_channels))
                .copy()
            )
            timestamp_chunks.append(
                np.frombuffer(timestamp_blob, dtype=np.float64).copy()
            )
    if not data_chunks:
        return np.empty((0, 0), dtype=float), np.empty(0, dtype=float)
    return np.concatenate(data_chunks), np.concatenate(timestamp_chunks)



# =============================================================================
# SESSION-LEVEL FUNCTIONS  (resting state + FIF segment saver)
# These are defined here so they can be called both before and after the
# main oddball task, using objects (win, marker_outlet, etc.) that exist
# by the time the session flow reaches them.
# =============================================================================

def run_resting_state(phase_label: str) -> tuple:
    """Passive eyes-closed rest block; returns (t_start_lsl, t_end_lsl).
    The EEG background thread records throughout -- the timestamps are used
    at export time to slice out this segment from the full recording.
    """
    demo_stim.setText(
        f"RESTING STATE  ({phase_label}-task) - EYES CLOSED\n\n"
        "Close your eyes now and sit quietly.\n"
        "Try not to move or blink.\n"
        "Keep your eyes CLOSED until you hear the gong.\n\n"
        f"This will last {REST_DURATION_SEC / 60:.0f} minutes.\n\n"
        "Press SPACE when you are ready to begin.")
    demo_stim.setColor("white"); demo_stim.draw(); win.flip()
    wait_for_space_or_abort()
    kb.clearEvents()

    marker_outlet.push_sample([f"REST_{phase_label}_START"])
    t_start      = pylsl.local_clock()
    t_end_target = t_start + REST_DURATION_SEC

    while True:
        now = pylsl.local_clock()
        if now >= t_end_target:
            break
        remaining = t_end_target - now
        demo_stim.setText(
            f"\u25cf RECORDING  -  REST ({phase_label})\n\n"
            f"Eyes CLOSED\n\nRemaining: {int(remaining)//60}:{int(remaining)%60:02d}")
        demo_stim.setColor("red"); demo_stim.draw(); win.flip()
        if "escape" in event.getKeys(["escape"]):
            print(f"  [REST {phase_label}] aborted early at {now - t_start:.1f}s")
            abort_experiment_now()
        time.sleep(0.5)

    marker_outlet.push_sample([f"REST_{phase_label}_END"])
    t_end = pylsl.local_clock()
    snd.setSound(value=_gong_waveform, hamming=False)
    snd.play()
    wait_sec(rest_end_sound_duration + 0.2)
    demo_stim.setText(
        f"RESTING STATE  ({phase_label}-task)\n\n"
        "You may open your eyes now.\n\n"
        "Press SPACE to continue.")
    demo_stim.setColor("white"); demo_stim.draw(); win.flip()
    wait_for_space_or_abort()
    kb.clearEvents()
    print(f"  REST {phase_label}: {t_end - t_start:.1f}s recorded.")
    return t_start, t_end


def run_instruction_sequence(screens) -> None:
    """Present one focused EEG preparation instruction per screen."""
    total = len(screens)
    for index, (heading, body) in enumerate(screens, start=1):
        demo_stim.setText(
            f"EEG PREPARATION  {index}/{total}\n\n"
            f"{heading}\n\n"
            f"{body}\n\n"
            "Press SPACE to continue."
        )
        demo_stim.setColor("white")
        demo_stim.draw()
        win.flip()
        wait_for_space_or_abort()
        kb.clearEvents()


def save_segment_as_fif(eeg_data_all, eeg_ts_all, t_start, t_end,
                        fif_path, segment_label, sti_code=99, event_rows=None,
                        additional_annotations=None):
    """Slice the continuous EEG buffer, add STI 014, and save as FIF."""
    mask    = (eeg_ts_all >= t_start) & (eeg_ts_all <= t_end)
    seg_d   = eeg_data_all[mask]
    seg_ts  = eeg_ts_all[mask]
    if len(seg_ts) == 0:
        print(f"  [WARNING] No EEG found for {segment_label} -- skipping.")
        return False

    seg_uV = seg_d * CORRECTION_FACTOR
    seg_span = float(seg_ts[-1] - seg_ts[0]) if len(seg_ts) >= 2 else 0.0
    seg_fs = (
        float((len(seg_ts) - 1) / seg_span)
        if seg_span > 0
        else float(fs_eeg)
    )
    info   = mne.create_info(ch_names=list(ch_labels), sfreq=seg_fs, ch_types=CH_TYPES)
    raw    = mne.io.RawArray(seg_uV.T * 1e-6, info, verbose=False)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"),
                    match_case=False, on_missing="ignore", verbose=False)
    raw.info["description"] = embed_audio_latency_audit((
        f"Environment: {ENVIRONMENT_ID}; "
        f"Hardware reference: {HARDWARE_REFERENCE}; BIAS OUT: {BIAS_LOCATION}; "
        f"Audio output: {REQUESTED_AUDIO_DEVICE or 'system_default'}; "
        f"Stream gain: {REQUESTED_AUDIO_VOLUME_PCT:g}%; "
        f"Environment microphone: {RECORDING_MICROPHONE or 'none'}; "
        f"Task mode: {TASK_MODE}; "
        f"LSL nominal rate: {fs_eeg:.6g} Hz; "
        f"timestamp-derived rate: {seg_fs:.6g} Hz"
    ), _audio_latency_audit)
    raw.info["description"] = embed_reference_audit(raw.info["description"], acquisition_reference_audit(HARDWARE_REFERENCE))
    raw.set_meas_date(datetime.now(timezone.utc).replace(microsecond=0))
    annotation_onsets = [0.0]
    annotation_durations = [float(len(seg_ts) / seg_fs)]
    annotation_descriptions = [segment_label]
    sti = np.zeros((1, len(seg_ts)), dtype=np.float64)
    sti[0, 0] = float(sti_code)
    event_codes = {"STANDARD": 1, "HABITUATION_STANDARD": 128}
    event_codes.update({name.upper(): 1 << (index + 2 if index < 3 else index + 5)
                        for index, name in enumerate(DEVIANT_TYPES)})
    for event_row in event_rows or []:
        event_time = float(event_row["actual_onset_lsl"])
        sample_idx = int(np.searchsorted(seg_ts, event_time))
        sample_idx = int(np.clip(sample_idx, 0, len(seg_ts) - 1))
        if sample_idx > 0 and abs(seg_ts[sample_idx - 1] - event_time) < abs(
            seg_ts[sample_idx] - event_time
        ):
            sample_idx -= 1
        if event_row.get("is_habituation"):
            description = "HABITUATION_STANDARD"
        else:
            description = str(event_row["stim_type"]).upper()
        annotation_onsets.append(sample_idx / seg_fs)
        annotation_durations.append(0.0)
        annotation_descriptions.append(description)
        sti[0, sample_idx] += float(event_codes.get(description, 0))

    for annotation in additional_annotations or []:
        annotation_start = max(float(t_start), float(annotation["timestamp_lsl"]))
        annotation_end = min(
            float(t_end),
            float(annotation["timestamp_lsl"])
            + max(0.0, float(annotation.get("duration_sec", 0.0))),
        )
        if annotation_end <= annotation_start:
            continue
        start_idx = int(np.searchsorted(seg_ts, annotation_start))
        end_idx = int(np.searchsorted(seg_ts, annotation_end))
        start_idx = int(np.clip(start_idx, 0, len(seg_ts) - 1))
        end_idx = int(np.clip(end_idx, start_idx, len(seg_ts) - 1))
        annotation_onsets.append(start_idx / seg_fs)
        annotation_durations.append((end_idx - start_idx) / seg_fs)
        annotation_descriptions.append(str(annotation["label"]))

    raw.set_annotations(mne.Annotations(
        annotation_onsets,
        annotation_durations,
        annotation_descriptions,
    ))

    raw.add_channels([mne.io.RawArray(sti, mne.create_info(["STI 014"], seg_fs, ["stim"]),
                                      verbose=False)], force_update_info=True)
    if fif_path.endswith("_raw.fif"):
        temporary_fif_path = f"{fif_path[:-8]}_tmp_raw.fif"
    else:
        temporary_fif_path = f"{fif_path}.tmp_raw.fif"
    raw.save(temporary_fif_path, overwrite=True)
    os.replace(temporary_fif_path, fif_path)
    print(
        f"  {segment_label}: {len(seg_ts)} samples "
        f"({len(seg_ts) / seg_fs:.1f}s at {seg_fs:.3f} Hz) -> "
        f"{os.path.basename(fif_path)}"
    )
    return True

# =========================
# 1) Subject / session info + folder structure
# =========================
_parser = argparse.ArgumentParser(description="Run the FatigueMMN oddball task.")
_parser.add_argument("--database-dir", default=requested_database_dir(script_dir=SCRIPT_DIR))
_parser.add_argument("--environment-id", default="", help="Environment ID, passed by the launcher.")
_parser.add_argument("--subject-id", default="", help="Subject ID, passed by the launcher.")
_parser.add_argument("--session-id", default="", help="Session ID, passed by the launcher.")
_parser.add_argument(
    "--suffix",
    default="",
    help="Optional label added to task output names, for example 'post'.",
)
_parser.add_argument(
    "--laptop-id",
    default=platform.node() or "Computer",
    help="Laptop ID used to select the audio-latency correction.",
)
_parser.add_argument(
    "--microphone",
    default="",
    help="Microphone used for synchronized environment-sound recording.",
)
_parser.add_argument("--audio-device", default=REQUESTED_AUDIO_DEVICE,
                     help="PsychoPy output device name, passed by the launcher.")
_parser.add_argument("--audio-library", default=REQUESTED_AUDIO_LIBRARY,
                     help="PsychoPy audio backend selected by the launcher.")
_parser.add_argument("--audio-volume-pct", default=REQUESTED_AUDIO_VOLUME_PCT, type=float,
                     help="PsychoPy stream gain percentage, passed by the launcher.")
_parser.add_argument(
    "--component",
    choices=("full", "rest", "training", "task"),
    default="full",
    help="Run the legacy full sequence or one independently launched component.",
)
_parser.add_argument(
    "--task-mode",
    choices=("active", "passive"),
    default="active",
    help="Active gap detection or passive listening.",
)
_parser.add_argument(
    "--demo-only",
    action="store_true",
    default=DEMO_ONLY,
    help="Run examples and practice only, without LSL, resting state, or saved data.",
)
_parser.add_argument(
    "--resume",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Resume the newest unfinished run for this component and identity.",
)
_parser.add_argument(
    "--fullscreen",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Present participant screens in full screen.",
)
_parser.add_argument("--parameter-file", default="", help="Saved paradigm parameters.")
_args, _unknown = _parser.parse_known_args()
_mode = resolve_oddball_mode(
    _args.component,
    _args.task_mode,
    demo_only=bool(_args.demo_only),
    active_break_interval_sec=BREAK_INTERVAL_SEC,
)
TASK_COMPONENT = _mode.component
TASK_MODE = _mode.task_mode
RUN_REST = _mode.run_rest
RUN_TRAINING = _mode.run_training
RUN_ODDBALL = _mode.run_oddball
RESPONSE_ENABLED = _mode.response_enabled
DEMO_ONLY = TASK_COMPONENT == "training"
BREAK_INTERVAL_SEC = _mode.break_interval_sec
from tmda_pav.config.task_protocols import default_task_protocol, load_task_protocol
from tmda_pav.experiment.parameters import oddball_settings, preserve_task_parameters

PARAMETER_TASK_KEY = "rest" if TASK_COMPONENT == "rest" else ("active_training" if TASK_COMPONENT == "training" else TASK_MODE)
PARAMETER_PROTOCOL = (load_task_protocol(PARAMETER_TASK_KEY, _args.parameter_file)
                      if _args.parameter_file else default_task_protocol(PARAMETER_TASK_KEY))
MMN_PROTOCOL = None
TRIAL_COUNT = 0
DEVIANT_LABELS = {name: f"{duration * 1000:g} ms gap" for name, duration in GAP_DURATIONS.items()}
if PARAMETER_PROTOCOL is not None:
    globals().update(oddball_settings(PARAMETER_TASK_KEY, PARAMETER_PROTOCOL))


def stimulus_timing_offset(stim_type):
    if MMN_PROTOCOL is None:
        return 0.
    from tmda_pav.audio.multifeature import deviant_timing_offset_sec
    return deviant_timing_offset_sec(MMN_PROTOCOL, stim_type)


def stimulus_details(stim_type):
    if MMN_PROTOCOL is None or stim_type == "standard":
        return {"stimulus_label": DEVIANT_LABELS.get(stim_type, "Standard"), "features_json": "{}"}
    definition = next(item for item in MMN_PROTOCOL["deviants"] if item["id"] == stim_type)
    return {"stimulus_label": definition["label"], "features_json": json.dumps(definition["features"], sort_keys=True)}

_info = {
    "Environment ID": _args.environment_id,
    "Subject ID": _args.subject_id,
    "Session ID": _args.session_id or "01",
}
if not _args.environment_id or not _args.subject_id or not _args.session_id:
    # GUI dialog (uses PsychoPy's Tkinter wrapper; works without a PsychoPy window).
    _dlg = gui.DlgFromDict(dictionary=_info, title="FatigueMMN - Session Info",
                           order=["Environment ID", "Subject ID", "Session ID"], sortKeys=False)
    if not _dlg.OK:
        raise SystemExit("Session cancelled.")

DATABASE_DIR = os.path.abspath(os.path.expanduser(_args.database_dir))
ENVIRONMENT_ID = clean_identifier(_info["Environment ID"])
SUBJECT_ID = clean_identifier(_info["Subject ID"])
SESSION_ID = clean_identifier(_info["Session ID"])
LAPTOP_ID = clean_identifier(_args.laptop_id or platform.node() or "Computer")
OUTPUT_SUFFIX = clean_optional_suffix(_args.suffix)

try:
    _audio_latency_calibration = load_laptop_audio_latency(
        DATABASE_DIR,
        LAPTOP_ID,
        audio_device=REQUESTED_AUDIO_DEVICE,
        audio_library=REQUESTED_AUDIO_LIBRARY,
        audio_volume_pct=REQUESTED_AUDIO_VOLUME_PCT,
    )
except (FileNotFoundError, ValueError) as _latency_error:
    _audio_latency_calibration = None
    AUDIO_LATENCY_SEC = 0.0
    print(f"\n[WARNING] {_latency_error}")
    print("  Auditory event timestamps will use zero output-latency correction.")
else:
    AUDIO_LATENCY_SEC = float(_audio_latency_calibration["mean_delay_ms"]) / 1000.0
    print(
        f"\nAudio latency correction loaded for {LAPTOP_ID}: "
        f"{AUDIO_LATENCY_SEC * 1000.0:.2f} ms "
        f"({_audio_latency_calibration['successful_trials']} trials)"
    )

_audio_latency_audit = build_audio_latency_audit(
    AUDIO_LATENCY_SEC * 1000.0,
    laptop_id=LAPTOP_ID,
    calibration=_audio_latency_calibration,
)

# Database/<EnvironmentID>/<SubjectID>/<SessionID>/run_XX/
SESSION_DIR = session_directory(DATABASE_DIR, ENVIRONMENT_ID, SUBJECT_ID, SESSION_ID)
os.makedirs(SESSION_DIR, exist_ok=True)
_session_montage = load_recording_montage(SESSION_DIR)
HARDWARE_REFERENCE = _session_montage.get("hardware_reference", HARDWARE_REFERENCE)
CH_NAMES_OVERRIDE = list(_session_montage["channel_names"])
CH_TYPES = list(_session_montage["channel_types"])
if _session_montage.get("console_override"):
    print("Using console-wide EEG montage.")
elif _session_montage["customized"]:
    print(f"Using session montage: {_session_montage['path']}")

if DEMO_ONLY:
    OUT_DIR = None
    RUN_NUMBER = None
    print(
        f"\nEnvironment={ENVIRONMENT_ID}  Subject={SUBJECT_ID}  "
        f"Session={SESSION_ID}  |  ACTIVE TRAINING"
    )
else:
    TASK_PROGRESS_KEY = (
        "resting_state"
        if TASK_COMPONENT == "rest"
        else f"oddball_{TASK_MODE}"
    )
    _run_dir = None
    RESUMED_RUN = False
    if bool(_args.resume):
        _run_dir = find_resumable_task_run(
            SESSION_DIR,
            task_key=TASK_PROGRESS_KEY,
            suffix=OUTPUT_SUFFIX,
            legacy_patterns=("run_*",),
        )
        RESUMED_RUN = _run_dir is not None
    if _run_dir is None:
        _run = next_task_iteration(
            SESSION_DIR,
            task_key=TASK_PROGRESS_KEY,
            suffix=OUTPUT_SUFFIX,
        )
        while True:
            _run_name = build_task_run_name(
                TASK_PROGRESS_KEY,
                suffix=OUTPUT_SUFFIX,
                iteration=_run,
            )
            _run_dir = os.path.join(SESSION_DIR, _run_name)
            if not os.path.exists(_run_dir):
                os.makedirs(_run_dir)
                break
            _run += 1
    else:
        _run = task_run_iteration(
            _run_dir,
            task_key=TASK_PROGRESS_KEY,
            suffix=OUTPUT_SUFFIX,
        )

    OUT_DIR = _run_dir
    RUN_NUMBER = _run
    preserve_run_montage(OUT_DIR, _session_montage, resumed=RESUMED_RUN)
    initialize_task_state(OUT_DIR, task_key=TASK_PROGRESS_KEY)
    update_task_progress(OUT_DIR, extra={
        "suffix": OUTPUT_SUFFIX,
        "run_name": os.path.basename(OUT_DIR),
        "run_number": RUN_NUMBER,
    })
    print(
        f"\nEnvironment={ENVIRONMENT_ID}  Subject={SUBJECT_ID}  "
        f"Session={SESSION_ID}  Run={RUN_NUMBER:03d}"
        + ("  |  RESUMING" if RESUMED_RUN else "")
    )
    print(f"Output folder: {OUT_DIR}")
    _saved_parameters = preserve_task_parameters(OUT_DIR, PARAMETER_TASK_KEY, PARAMETER_PROTOCOL, resumed=RESUMED_RUN)
    if _saved_parameters is not None:
        PARAMETER_PROTOCOL = _saved_parameters
        globals().update(oddball_settings(PARAMETER_TASK_KEY, PARAMETER_PROTOCOL))
    elif RESUMED_RUN and PARAMETER_PROTOCOL is not None:
        if PARAMETER_PROTOCOL["parameters"] != default_task_protocol(PARAMETER_TASK_KEY)["parameters"]:
            raise ValueError("This older run has no parameter snapshot. Resume with original defaults or start a new run for changed parameters.")
    if RESUMED_RUN and TASK_COMPONENT == "rest":
        REST_DURATION_SEC = float((load_task_state(OUT_DIR) or {}).get("settings", {}).get("duration_sec", REST_DURATION_SEC))


# =========================
# 1b) Load SL calibration (produced by sl_task.py)
# =========================
_sl_cal_file = calibration_file(DATABASE_DIR, ENVIRONMENT_ID, SUBJECT_ID)
if os.path.isfile(_sl_cal_file):
    with open(_sl_cal_file) as _f:
        _sl_cal = json.load(_f)
    AMPLITUDE = float(_sl_cal["task_amplitude"])
    _threshold_amplitude = float(_sl_cal["threshold_amplitude"])
    print(f"\nSL calibration loaded from {_sl_cal_file}")
    print(f"  threshold={_sl_cal['threshold_amplitude']:.5f}  "
          f"task_amplitude={AMPLITUDE:.5f}  ({_sl_cal['sl_db']:.0f} dB SL)")
    _calibration_audio_device = str(_sl_cal.get("audio_device", "")).strip()
    _calibration_audio_library = str(_sl_cal.get("audio_library", "")).strip()
    if (
        REQUESTED_AUDIO_DEVICE
        and _calibration_audio_device
        and _calibration_audio_device != REQUESTED_AUDIO_DEVICE
    ):
        print(
            "  [WARNING] SL calibration output does not match the selected MMN output: "
            f"calibration='{_calibration_audio_device}', "
            f"MMN='{REQUESTED_AUDIO_DEVICE}'. Redoing calibration is recommended."
        )
    if (
        REQUESTED_AUDIO_LIBRARY
        and _calibration_audio_library
        and _calibration_audio_library != REQUESTED_AUDIO_LIBRARY
    ):
        print(
            "  [WARNING] SL calibration audio backend does not match this task: "
            f"calibration='{_calibration_audio_library}', "
            f"task='{REQUESTED_AUDIO_LIBRARY}'. Redoing calibration is recommended."
        )
    _calibration_audio_volume_pct = float(_sl_cal.get("audio_volume_pct", 100.0))
    if not np.isclose(_calibration_audio_volume_pct, REQUESTED_AUDIO_VOLUME_PCT):
        print(
            "  [WARNING] SL calibration stream gain does not match the selected MMN stream gain: "
            f"calibration={_calibration_audio_volume_pct:g}%, "
            f"MMN={REQUESTED_AUDIO_VOLUME_PCT:g}%. Redoing calibration is recommended."
        )
    if (
        _sl_cal.get("normalization") != "rms"
        or _sl_cal.get("noise_rms_target") != NOISE_RMS_TARGET
    ):
        print(
            "  [WARNING] This SL calibration predates RMS-normalized stimuli. "
            "Redo the SL calibration before collecting experimental data."
        )
else:
    print(f"\n[WARNING] No SL calibration found at {_sl_cal_file}")
    print("  Run sl_task.py before this script to set the correct amplitude.")
    print(f"  Using default AMPLITUDE = {AMPLITUDE:.3f}.")
    _threshold_amplitude = AMPLITUDE / (10.0 ** (SL_DB / 20.0))

if not DEMO_ONLY:
    _gong_target_peak = min(
        1.0,
        _threshold_amplitude * 10.0 ** (GONG_SL_DB / 20.0),
    )
    _gong_waveform, _gong_sample_rate = load_normalized_gong(
        REST_END_GONG_PATH,
        _gong_target_peak,
        target_fs=FS_AUDIO,
        target_mono=True,
    )
    print(
        f"Rest gong: {REST_END_GONG_PATH} | normalized peak={_gong_target_peak:.4f} "
        f"({GONG_SL_DB:.0f} dB SL; task={SL_DB:.0f} dB SL)"
    )
else:
    _gong_waveform = None
    _gong_sample_rate = None


# =========================
# 1c) Output filenames  (all inside OUT_DIR = run folder)
# =========================
if not DEMO_ONLY:
    behavior_csv   = os.path.join(OUT_DIR, "oddball_behavior.csv")
    keypresses_csv = os.path.join(OUT_DIR, "oddball_keypresses.csv")
    fa_csv         = os.path.join(OUT_DIR, "oddball_false_alarms.csv")
    eeg_npz        = os.path.join(OUT_DIR, "oddball_eeg_raw.npz")
    run_base       = f"{SUBJECT_ID}_{SESSION_ID}_{os.path.basename(OUT_DIR)}"
    eeg_fif        = os.path.join(OUT_DIR, f"{run_base}_raw.fif")
    rest_pre_fif   = os.path.join(OUT_DIR, f"{run_base}_rest_pre_raw.fif")
    summary_pdf    = os.path.join(OUT_DIR, "oddball_summary.pdf")
    rapid_qc_json  = os.path.join(OUT_DIR, "rapid_mmn_qc.json")
    checkpoint_dir = os.path.join(OUT_DIR, "checkpoints")
    checkpoint_trials_csv = os.path.join(checkpoint_dir, "latest_trials.csv")
    checkpoint_keypresses_csv = os.path.join(checkpoint_dir, "latest_keypresses.csv")
    checkpoint_state_json = os.path.join(checkpoint_dir, "checkpoint_state.json")
    live_eeg_sqlite = os.path.join(OUT_DIR, "oddball_eeg_live.sqlite3")
    os.makedirs(checkpoint_dir, exist_ok=True)
    if TASK_COMPONENT == "rest":
        configure_task_plan(
            OUT_DIR,
            total_units=1,
            units_per_block=1,
            settings={"component": "rest", "duration_sec": REST_DURATION_SEC},
        )
    print(f"\nOddball FIF  : {eeg_fif}")
    print(f"Rest-PRE FIF : {rest_pre_fif}")

    _environment_baseline = find_environment_baseline(
        environment_directory(DATABASE_DIR, ENVIRONMENT_ID),
        _args.microphone,
    )
    RECORDING_MICROPHONE = _args.microphone or str(
        _environment_baseline["microphone"]
    )
    sound_recorder = SynchronizedSoundRecorder(
        microphone_name=RECORDING_MICROPHONE,
        baseline=_environment_baseline,
    )
    sound_result = None
    rest_sound_result = None
    print(
        f"Environment sound: microphone='{RECORDING_MICROPHONE}' | "
        f"baseline={_environment_baseline['rms_dbfs']:.1f} dBFS"
    )
else:
    RECORDING_MICROPHONE = ""
    sound_recorder = None
    sound_result = None
    rest_sound_result = None


# =========================
# 2) Connect to Portiloop LSL stream
# =========================
if DEMO_ONLY:
    inlet = None
    fs_eeg = 0.0
    n_ch = len(CH_NAMES_OVERRIDE)
    ch_labels = list(CH_NAMES_OVERRIDE)
else:
    inlet, fs_eeg, n_ch, ch_labels = connect_lsl(TARGET_NAME)

if CH_NAMES_OVERRIDE is not None:
    if len(CH_NAMES_OVERRIDE) != n_ch:
        raise ValueError(f"CH_NAMES_OVERRIDE has {len(CH_NAMES_OVERRIDE)} names but the stream has {n_ch} channels.")
    ch_labels = list(CH_NAMES_OVERRIDE)
if len(CH_TYPES) != n_ch:
    raise ValueError(
        f"CH_TYPES has {len(CH_TYPES)} entries but the stream has {n_ch} channels. "
        f"Set CH_TYPES to match your montage (see the note in Settings)."
    )
print(f"  channels: {list(zip(ch_labels, CH_TYPES))}")

live_recorder = None
if not DEMO_ONLY:
    live_recorder = LiveSQLiteRecorder(
        live_eeg_sqlite,
        {
            "environment_id": ENVIRONMENT_ID,
            "subject_id": SUBJECT_ID,
            "session_id": SESSION_ID,
            "laptop_id": LAPTOP_ID,
            "run_number": RUN_NUMBER,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "fs_nominal": float(fs_eeg),
            "n_channels": int(n_ch),
            "channel_labels": list(ch_labels),
            "channel_types": list(CH_TYPES),
            "hardware_reference": HARDWARE_REFERENCE,
            "bias_location": BIAS_LOCATION,
            "correction_factor": float(CORRECTION_FACTOR),
            "audio_device": REQUESTED_AUDIO_DEVICE or "system_default",
            "audio_library": REQUESTED_AUDIO_LIBRARY or "automatic",
            "audio_volume_pct": REQUESTED_AUDIO_VOLUME_PCT,
            "audio_latency_correction_ms": AUDIO_LATENCY_SEC * 1000.0,
            "audio_latency_calibration_file": (
                _audio_latency_calibration["path"]
                if _audio_latency_calibration is not None
                else None
            ),
            "audio_latency_audit": _audio_latency_audit,
            "sound_recording_microphone": RECORDING_MICROPHONE,
            "environment_baseline_file": _environment_baseline["json_path"],
            "environment_baseline_rms_dbfs": _environment_baseline["rms_dbfs"],
            "task_component": TASK_COMPONENT,
            "task_mode": TASK_MODE,
            "data_units_before_correction": "Portiloop stream units",
        },
    )


# =========================
# 3) Background EEG recording thread (raw, all channels)
# =========================
stop_event = threading.Event()
eeg_data_chunks = []   # list of (n_samples, n_ch) arrays
eeg_ts_chunks = []     # list of 1D timestamp arrays (pylsl local_clock domain)
eeg_chunks_lock = threading.Lock()
if not DEMO_ONLY and RESUMED_RUN and os.path.isfile(live_eeg_sqlite):
    _previous_data, _previous_timestamps = load_live_sqlite_recording(live_eeg_sqlite)
    if _previous_timestamps.size:
        if _previous_data.shape[1] != n_ch:
            raise ValueError(
                "The interrupted MMN recording channel count does not match the current stream."
            )
        eeg_data_chunks.append(_previous_data)
        eeg_ts_chunks.append(_previous_timestamps)
        print(f"Restored {len(_previous_timestamps)} committed EEG samples.")


def eeg_recorder_loop():
    while not stop_event.is_set():
        chunk, ts = inlet.pull_chunk(timeout=0.2, max_samples=max(1, int(fs_eeg * 0.2)))
        if chunk:
            data_chunk = np.asarray(chunk, dtype=float)
            timestamp_chunk = np.asarray(ts, dtype=float)
            with eeg_chunks_lock:
                eeg_data_chunks.append(data_chunk)
                eeg_ts_chunks.append(timestamp_chunk)
            live_recorder.append(data_chunk, timestamp_chunk)


def snapshot_recorded_eeg():
    """Return a consistent copy of all samples received so far."""
    with eeg_chunks_lock:
        data_chunks = list(eeg_data_chunks)
        timestamp_chunks = list(eeg_ts_chunks)
    if not data_chunks:
        return np.empty((0, n_ch), dtype=float), np.empty(0, dtype=float)
    return (
        np.concatenate(data_chunks, axis=0),
        np.concatenate(timestamp_chunks),
    )


checkpoint_history = []
if not DEMO_ONLY and RESUMED_RUN and os.path.isfile(checkpoint_state_json):
    try:
        with open(checkpoint_state_json, encoding="utf-8") as _checkpoint_file:
            checkpoint_history = list(json.load(_checkpoint_file).get("history", []))
    except (OSError, ValueError, TypeError):
        checkpoint_history = []


def _atomic_replace_file(path: str, writer):
    """Write a checkpoint beside its destination, then replace it atomically."""
    root, extension = os.path.splitext(path)
    temporary_path = f"{root}.tmp{extension}"
    writer(temporary_path)
    os.replace(temporary_path, path)


def _write_json(path: str, payload):
    with open(path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)


def save_recording_checkpoint(
    label: str,
    trials=None,
    presses=None,
    segment_start=None,
    segment_end=None,
    segment_trials=None,
    segment_filename=None,
    segment_sti_code=99,
):
    """Flush live EEG and persist lightweight recovery data without stopping LSL."""
    if DEMO_ONLY:
        return False
    saved_at = datetime.now(timezone.utc)
    n_eeg_samples = live_recorder.sample_count()
    if not n_eeg_samples:
        print(f"  [WARNING] Checkpoint '{label}' skipped: no EEG samples received.")
        return False

    trial_snapshot = list(trials or [])
    press_snapshot = sorted(float(value) for value in (presses or []))
    trial_frame = pd.DataFrame(trial_snapshot)
    if trial_frame.empty:
        trial_frame = pd.DataFrame(columns=[
            "trial_idx",
            "stim_type",
            "is_deviant",
            "is_habituation",
            "gap_duration_sec",
            "planned_onset_lsl",
            "actual_onset_lsl",
            "block_idx",
            "segment",
            "qc_extension_idx",
            "task_mode",
        ])
    keypress_frame = pd.DataFrame({
        "press_idx": range(len(press_snapshot)),
        "press_time_lsl": press_snapshot,
    })
    try:
        _atomic_replace_file(
            checkpoint_trials_csv,
            lambda path: trial_frame.to_csv(path, index=False),
        )
        _atomic_replace_file(
            checkpoint_keypresses_csv,
            lambda path: keypress_frame.to_csv(path, index=False),
        )

        segment_path = None
        if (
            segment_filename
            and segment_start is not None
            and segment_end is not None
        ):
            data, timestamps = snapshot_recorded_eeg()
            segment_path = (
                segment_filename
                if os.path.isabs(segment_filename)
                else os.path.join(checkpoint_dir, segment_filename)
            )
            segment_sound_events = []
            try:
                segment_sound = sound_recorder.save_for_eeg(
                    checkpoint_dir,
                    os.path.splitext(os.path.basename(segment_path))[0],
                    eeg_start_lsl=float(segment_start),
                    eeg_end_lsl=float(segment_end),
                )
                segment_sound_events = segment_sound.get("events", [])
            except Exception as exc:
                print(f"  [WARNING] Could not save checkpoint sound: {exc}")
            save_segment_as_fif(
                data,
                timestamps,
                float(segment_start),
                float(segment_end),
                segment_path,
                label.upper(),
                sti_code=segment_sti_code,
                event_rows=list(segment_trials or []),
                additional_annotations=segment_sound_events,
            )

        checkpoint_extra = {
            "saved_at_utc": saved_at.isoformat(),
            "segment_file": os.path.basename(segment_path) if segment_path else None,
        }
        if not live_recorder.checkpoint(
            label,
            trial_snapshot,
            press_snapshot,
            extra=checkpoint_extra,
        ):
            raise RuntimeError(live_recorder.error or "live EEG writer did not acknowledge checkpoint")

        checkpoint_history.append({
            "label": label,
            "saved_at_utc": saved_at.isoformat(),
            "n_eeg_samples": int(n_eeg_samples),
            "n_trials": len(trial_snapshot),
            "n_keypresses": len(press_snapshot),
            "segment_file": (
                os.path.basename(segment_path) if segment_path else None
            ),
        })
        _atomic_replace_file(
            checkpoint_state_json,
            lambda path: _write_json(path, {
                "latest": checkpoint_history[-1],
                "history": checkpoint_history,
                "continuous_eeg_file": os.path.basename(live_eeg_sqlite),
                "trials_file": os.path.basename(checkpoint_trials_csv),
                "keypresses_file": os.path.basename(checkpoint_keypresses_csv),
            }),
        )
        print(
            f"  Checkpoint saved: {label} | {n_eeg_samples} EEG samples | "
            f"{len(trial_snapshot)} trials"
        )
        return True
    except Exception as exc:
        print(f"  [WARNING] Could not save checkpoint '{label}': {exc}")
        return False


eeg_thread = None
if not DEMO_ONLY:
    eeg_thread = threading.Thread(target=eeg_recorder_loop, daemon=True)
    try:
        sound_recorder.start()
        live_recorder.start()
        eeg_thread.start()
    except Exception:
        sound_recorder.stop()
        live_recorder.stop()
        raise


# =========================
# 4) PsychoPy window + instructions
# =========================
# IMPORTANT: the Keyboard device below needs a focused PsychoPy window to
# reliably capture key presses -- without one, key events can silently go
# uncaptured, which is why the window is created BEFORE the Keyboard.
win = visual.Window(
    size=WINDOW_SIZE,
    color="black",
    units="height",
    fullscr=bool(_args.fullscreen),
    allowGUI=not bool(_args.fullscreen),
)
try:
    win.winHandle.activate()  # explicitly request focus, since key capture depends on it
except AttributeError:
    pass


def abort_experiment_now():
    """Stop acquisition and close the participant window immediately on Escape."""
    if not DEMO_ONLY:
        stop_event.set()
        if eeg_thread is not None:
            eeg_thread.join(timeout=2.0)
        sound_recorder.stop()
        live_recorder.stop()
        if OUT_DIR:
            mark_task_interrupted(OUT_DIR, reason="operator_abort")
    try:
        snd.stop()
    except (AttributeError, NameError):
        pass
    win.close()
    raise SystemExit(0)


def wait_for_space_or_abort():
    keys = event.waitKeys(keyList=[RESPONSE_KEY, "escape"])
    if keys and keys[-1] == "escape":
        abort_experiment_now()
if TASK_COMPONENT == "training":
    initial_instructions = (
        "AUDITORY CHANGE-DETECTION DEMO\n\n"
        "You will hear examples of standards and changed sounds, "
        "then complete a short practice.\n\n"
        "No resting state or EEG recording will be performed.\n\n"
        "Press SPACE to continue."
    )
elif TASK_COMPONENT == "rest":
    initial_instructions = (
        "RESTING-STATE RECORDING\n\n"
        "The preparation instructions will be followed by an eyes-closed "
        "resting-state recording.\n\nPress SPACE to continue."
    )
elif TASK_MODE == "passive":
    initial_instructions = (
        "PASSIVE AUDITORY RECORDING\n\n"
        "Listen to the sounds without making a response. Keep your eyes open, "
        "remain still, and stay relaxed.\n\nPress SPACE to continue."
    )
else:
    initial_instructions = INSTRUCTIONS_TEXT
    if MMN_PROTOCOL is not None:
        initial_instructions = (
            "AUDITORY CHANGE-DETECTION TASK\n\n"
            "Listen to the repeated sounds and press SPACE as soon as you notice "
            "a change. Use the same finger for every response.\n\n"
            "Keep your eyes open, remain still, and stay relaxed.\n\n"
            "Press SPACE to continue."
        )
instructions_stim = visual.TextStim(
    win,
    text=initial_instructions,
    color="white",
    height=0.045,
    wrapWidth=1.6,
)
instructions_stim.draw()
win.flip()


# =========================
# 5) PsychoPy keyboard (mapped onto the LSL clock) + LSL marker outlet
# =========================
# WHY WE CALIBRATE INSTEAD OF ASSUMING:
# PsychoPy's KeyPress.tDown convention depends on version and backend -- it may be an
# absolute Psychtoolbox timestamp, or a value relative to the Keyboard's clock
# (PsychoPy sets `_ptbOffset = clock.getLastResetTime()` internally). Guessing wrong in
# EITHER direction puts presses tens of thousands of seconds away from the stimulus
# onsets, so every press is scored a false alarm and every deviant a miss -- while
# looking superficially fine.
# So we do not assume anything: we measure the mapping from REAL key presses at startup.
#     press_time_lsl = tDown + KB_TO_LSL_OFFSET
kb_clock = Clock()
lsl_clock = kb_clock  # kept for readability below

if USE_IOHUB_KEYBOARD:
    try:
        # iohub runs its own separate process and monitors the keyboard at the OS
        # level, independent of which window currently has focus -- this avoids
        # dropped presses if focus ever briefly shifts away from the psychopy
        # window (e.g. to the console) during the session.
        kb = keyboard.Keyboard(clock=lsl_clock, backend="iohub")
        print("Keyboard backend: iohub (focus-independent)")
    except Exception as e:
        print(f"[WARNING] iohub keyboard backend unavailable ({e}); "
              f"falling back to the default backend. Keep the psychopy window "
              f"focused/clicked throughout the session to minimize dropped presses.")
        kb = keyboard.Keyboard(clock=lsl_clock)
else:
    kb = keyboard.Keyboard(clock=lsl_clock)
    print("Keyboard backend: default -- keep the psychopy window focused/clicked "
          "throughout the session (click it once after the instructions screen).")
kb.clearEvents()

if not DEMO_ONLY:
    marker_info = StreamInfo("OddballMarkers", "Markers", 1, 0, "string", "oddball_marker_uid")
    marker_outlet = StreamOutlet(marker_info)
    rest_end_sound_duration = len(_gong_waveform) / _gong_sample_rate
else:
    marker_outlet = None
    rest_end_sound_duration = 0.0

# ONE persistent Sound object / audio stream for the ENTIRE session -- the resting-state
# gong (below, via run_resting_state) and every trial burst (section 7/8) all reuse this
# same object via .setSound(), which only swaps the buffer, not the underlying stream.
# This used to be two separate Sound() objects (this one, plus a second one created later
# for the trial bursts): each Sound() with the PTB backend opens its own real
# audio-hardware stream, and most drivers refuse a second simultaneous stream to the same
# device -- on Linux/ALSA that surfaced as a PortAudio "Failed to setup a PsychToolBox
# audio stream" ConnectionError the moment the second Sound() was created. _gong_waveform
# is already resampled to FS_AUDIO/mono (see load_normalized_gong) so it can share this
# same stream; when DEMO_ONLY skips loading the gong, a short silent buffer stands in
# until the first real trial burst is swapped in via .setSound() in section 7/8.
_snd_placeholder = (
    _gong_waveform if _gong_waveform is not None
    else np.zeros(int(round(STIM_DUR_SEC * FS_AUDIO)), dtype=float)
)
snd = sound.Sound(value=_snd_placeholder, sampleRate=FS_AUDIO, stereo=False, hamming=False,
                  volume=AUDIO_VOLUME_FACTOR)


# --- Empirical keyboard -> LSL clock calibration -----------------------------
# Ask for a few real SPACE presses. For each, we spin-poll (no sleep) so that the moment we
# detect the press is within a fraction of a millisecond of the press itself; the true press
# time in the LSL domain is then bracketed between the previous poll and the current one.
#   KB_TO_LSL_OFFSET = (LSL time of the press)  -  (tDown reported by PsychoPy)
# This is correct whether PsychoPy reports tDown as an absolute PTB timestamp or relative to
# kb_clock -- we never have to know which.
KB_TO_LSL_OFFSET = 0.0


def press_time_to_lsl(t_down: float) -> float:
    """Convert a PsychoPy KeyPress.tDown into the pylsl.local_clock domain."""
    return float(t_down) + KB_TO_LSL_OFFSET


def calibrate_keyboard_clock(n_presses: int = 3):
    global KB_TO_LSL_OFFSET
    ests = []
    kb.clearEvents()
    for i in range(n_presses):
        instructions_stim.setText(
            f"Setup: press SPACE  ({i}/{n_presses} done)\n\n"
            f"This calibrates the response timing against the EEG clock.")
        instructions_stim.draw()
        win.flip()

        t_prev = pylsl.local_clock()
        while True:
            try:
                win.winHandle.dispatch_events()
            except AttributeError:
                pass
            keys = kb.getKeys(
                keyList=[RESPONSE_KEY, "escape"],
                waitRelease=False,
                clear=True,
            )
            t_now = pylsl.local_clock()
            if keys:
                if keys[-1].name == "escape":
                    abort_experiment_now()
                # the press happened somewhere in (t_prev, t_now]; take the midpoint
                t_press_lsl = 0.5 * (t_prev + t_now)
                td = float(keys[-1].tDown)
                ests.append(t_press_lsl - td)
                print(f"  calib press {i+1}: tDown={td:.4f}  lsl={t_press_lsl:.4f}  "
                      f"offset={t_press_lsl - td:+.4f}")
                break
            t_prev = t_now
            # no sleep: tight spin keeps the bracket (t_prev, t_now] sub-millisecond

    KB_TO_LSL_OFFSET = float(np.median(ests))
    spread = (max(ests) - min(ests)) if len(ests) > 1 else 0.0
    print(f"Keyboard->LSL offset calibrated from {len(ests)} press(es): "
          f"{KB_TO_LSL_OFFSET:+.6f} s (spread {spread*1000:.2f} ms)")
    if spread > 0.020:
        print("  [WARNING] calibration spread > 20 ms -- response timing may be imprecise. "
              "Close other applications and re-run.")
    kb.clearEvents()


instructions_stim.setText(initial_instructions)
instructions_stim.draw()
win.flip()
wait_for_space_or_abort()

if TASK_MODE == "active" and (RUN_TRAINING or RUN_ODDBALL):
    calibrate_keyboard_clock(3)



# =========================
# 5c) Pre-task resting state
# =========================
# demo_stim is created permanently in section 7b; create a temporary one now
# for the resting-state display (it will be replaced without side effects).
demo_stim = visual.TextStim(win, text="", color="white", height=0.055, wrapWidth=1.6)
rest_timestamps = None
if RUN_REST:
    run_instruction_sequence(EEG_PREPARATION_SCREENS)
    rest_timestamps = run_resting_state("PRE")
    save_recording_checkpoint(
        "resting_state_pre",
        segment_start=rest_timestamps[0],
        segment_end=rest_timestamps[1],
        segment_filename=rest_pre_fif,
        segment_sti_code=90,
    )

if TASK_COMPONENT == "rest":
    stop_event.set()
    eeg_thread.join(timeout=2.0)
    sound_recorder.stop()
    save_recording_checkpoint("resting_state_complete")
    live_recorder.stop()
    _rest_eeg_data, _rest_eeg_ts = snapshot_recorded_eeg()
    rest_saved = False
    if _rest_eeg_ts.size > 1:
        sound_result = sound_recorder.save_for_eeg(
            OUT_DIR,
            f"{run_base}_rest_pre",
            eeg_start_lsl=float(rest_timestamps[0]),
            eeg_end_lsl=float(rest_timestamps[1]),
        )
        rest_saved = save_segment_as_fif(
            _rest_eeg_data,
            _rest_eeg_ts,
            rest_timestamps[0],
            rest_timestamps[1],
            rest_pre_fif,
            "REST",
            sti_code=90,
            additional_annotations=sound_result["events"],
        )
    if not rest_saved:
        mark_task_interrupted(OUT_DIR, reason="resting_state_eeg_missing")
        win.close()
        raise SystemExit("Resting-state recording did not contain EEG in the requested interval.")
    update_task_progress(
        OUT_DIR,
        completed_units=1,
        completed_blocks=1,
        checkpoint={
            "label": "resting_state_complete",
            "block_index": 1,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "segment_file": os.path.basename(rest_pre_fif),
        },
    )
    mark_task_completed(OUT_DIR)
    print(f"Resting-state recording saved to: {rest_pre_fif}")
    try:
        instructions_stim.setText("Resting-state recording complete. Thank you.")
        instructions_stim.draw()
        win.flip()
        time.sleep(2.0)
    except Exception as exc:
        print(f"  [WARNING] Could not show the completion screen: {exc}")
    finally:
        try:
            win.close()
        except Exception as exc:
            print(f"  [WARNING] Could not close the completion screen: {exc}")
    raise SystemExit(0)


# =========================
# 6) Build trial sequence
# =========================
rng = np.random.default_rng(RNG_SEED)
if DEMO_ONLY:
    n_trials_target = 1
    trials_per_block = 1
    total_blocks = 1
    stim_seq = ["standard"]
    habituation_flags = [False]
else:
    n_trials_target = int(TRIAL_COUNT) or int(round(DURATION_SEC / SOA_SEC))
    trials_per_block = max(1, int(round(BREAK_INTERVAL_SEC / SOA_SEC)))
    total_blocks = max(1, int(math.ceil(n_trials_target / trials_per_block)))
    _progress_state = load_task_state(OUT_DIR) if RESUMED_RUN else None
    _saved_plan = dict((_progress_state or {}).get("settings", {}))
    if _saved_plan.get("stimulus_sequence"):
        stim_seq = list(_saved_plan["stimulus_sequence"])
        habituation_flags = [bool(value) for value in _saved_plan["habituation_flags"]]
        n_trials_target = len(stim_seq)
        trials_per_block = int(_saved_plan["trials_per_block"])
        total_blocks = int(math.ceil(n_trials_target / trials_per_block))
    else:
        stim_seq, habituation_flags = build_blocked_trial_sequence(
            n_trials_target,
            trials_per_block,
            HABITUATION_STANDARDS,
            RUN_LENGTH_PROBS,
            DEVIANT_TYPES,
            DEVIANT_BLOCK_SIZE,
            rng,
        )
        configure_task_plan(
            OUT_DIR,
            total_units=len(stim_seq),
            units_per_block=trials_per_block,
            settings={
                "component": TASK_COMPONENT,
                "task_mode": TASK_MODE,
                "stimulus_sequence": list(stim_seq),
                "habituation_flags": [bool(value) for value in habituation_flags],
                "trials_per_block": trials_per_block,
                "soa_sec": SOA_SEC,
                "task_parameters": PARAMETER_PROTOCOL,
            },
        )
dev_counts = {dt: sum(1 for s in stim_seq if s == dt) for dt in DEVIANT_TYPES}
n_std = sum(1 for s in stim_seq if s == "standard")
n_dev_total = len(stim_seq) - n_std
dev_str = "  ".join(f"{k}={v}" for k, v in dev_counts.items())
if DEMO_ONLY:
    print("Preparing demo and practice stimuli only.")
else:
    print(f"\nBuilt {len(stim_seq)} trials ({dev_str}  standards={n_std})"
          f"  deviant%={100*n_dev_total/len(stim_seq):.1f}%"
          f"  ({DURATION_SEC/60.0:.1f} min session; "
          f"{HABITUATION_STANDARDS} habituation standards x {total_blocks} blocks)")


# =========================
# 7) Pre-generate every trial's waveform BEFORE the timing-critical loop
# =========================
# Synthesizing noise is comparatively expensive, and doing it inside the
# 600 ms trial window is a source of SOA jitter -- so build every waveform
# up front. NOTE: we only pre-generate the plain numpy arrays here, NOT
# psychopy Sound objects -- each Sound() with the PTB backend opens its own
# real audio-hardware stream, and most audio devices/drivers refuse more
# than one (or a few) simultaneously open streams, which is exactly the
# ConnectionError you get if you try to pre-build hundreds of Sound objects.
# `snd`, the ONE persistent Sound object/audio stream reused for every trial (and for
# the resting-state gong), was already created in section 5 -- see the note there --
# so that it exists before run_resting_state() needs it. Trial bursts are swapped in
# below via .setSound(), which only replaces the buffer, not the stream.
instructions_stim.setText("Preparing stimuli, please wait...")
instructions_stim.draw()
win.flip()

pregenerated_bursts = []
for stimulus_index, stim_type in enumerate(stim_seq):
    if stimulus_index % 10 == 0 and "escape" in event.getKeys(["escape"]):
        abort_experiment_now()
    pregenerated_bursts.append(make_burst(stim_type, FS_AUDIO, rng))
# hamming=False: psychopy would otherwise apply its OWN onset/offset window on top of the
# cosine ramps we already applied, changing the stimulus envelope we carefully specified.
snd.setSound(value=pregenerated_bursts[0], hamming=False)


# =========================
# 7b) Demo + practice (NOT recorded; purely for training the participant)
# =========================
demo_stim = visual.TextStim(win, text="", color="white", height=0.055, wrapWidth=1.6)
fb_stim = visual.TextStim(win, text="", color="white", height=0.075, pos=(0, -0.25))


# Show a message and block until SPACE is pressed (uses psychopy.event, not the PTB keyboard,
# so these setup presses never enter the response buffer).
def show_and_wait(text: str, color: str = "white"):
    demo_stim.setText(text)
    demo_stim.setColor(color)
    demo_stim.draw()
    win.flip()
    wait_for_space_or_abort()
    kb.clearEvents()


# Play one labelled example token, with its name on screen while it sounds.
def play_labelled_token(stim_type: str, label: str, color: str):
    demo_stim.setText(label)
    demo_stim.setColor(color)
    demo_stim.draw()
    win.flip()
    snd.setSound(value=make_burst(stim_type, FS_AUDIO, rng), hamming=False)
    snd.play()
    wait_sec(0.9)
    win.flip()   # brief blank between examples so they don't blur together
    wait_sec(0.35)


# Walk the participant through the configured stimulus types, played in isolation and named.
def run_token_demo():
    show_and_wait(
        "First, listen to the sounds you'll hear.\n\n"
        "They are played here one at a time, with their name on screen.\n\n"
        "Press SPACE to hear them.")
    for _ in range(TOKEN_DEMO_REPEATS):
        play_labelled_token("standard", "STANDARD\n\n(do NOT press)", "white")
        colors = ["yellow", "orange", "red", "magenta"]
        for dev_idx, stim_type in enumerate(DEVIANT_TYPES):
            play_labelled_token(
                stim_type,
                f"DEVIANT: {DEVIANT_LABELS[stim_type]}\n\nPress SPACE when you hear this change.",
                colors[dev_idx % len(colors)],
            )


# Run a short practice block that is identical to the real task except that it gives
# immediate visual feedback (green = hit, red = miss / false alarm) and is not recorded.
# Returns False if the participant aborted with Escape.
def run_practice(duration_sec: float) -> bool:
    n = max(1, int(round(duration_sec / SOA_SEC)))
    seq = build_trial_sequence(
        n,
        RUN_LENGTH_PROBS,
        DEVIANT_TYPES,
        DEVIANT_BLOCK_SIZE,
        rng,
    )
    bursts = [make_burst(s, FS_AUDIO, rng) for s in seq]

    show_and_wait(
        f"Now a {duration_sec:.0f}-second practice run.\n\n"
        "Press SPACE whenever you hear a change. Use the same finger for every response.\n\n"
        "You'll get feedback after each response:\n"
        "GREEN = correct, RED = missed or false alarm.\n\n"
        "Press SPACE to start practising.")

    kb.clearEvents()
    t0p = pylsl.local_clock()
    pending = []          # deviants whose response window is still open
    n_hit = n_miss = n_fa = 0
    fb_until = 0.0
    need_redraw = True

    for i, stim_type in enumerate(seq):
        planned = t0p + i * SOA_SEC + stimulus_timing_offset(stim_type)

        while True:
            now = pylsl.local_clock()

            # --- responses ---
            keys = kb.getKeys(keyList=[RESPONSE_KEY, "escape"], waitRelease=False, clear=True)
            if any(k.name == "escape" for k in keys):
                return False
            for k in keys:
                pt = press_time_to_lsl(k.tDown)
                rel = pt - t0p
                if not (-1.0 < rel < PRACTICE_SEC + 30.0):
                    print(f"\n[CRITICAL] Practice press maps to t={rel:.1f}s relative to practice "
                          f"start -- outside the plausible range, so the keyboard/LSL clock "
                          f"mapping is wrong. Aborting before the real recording.\n")
                    raise RuntimeError("Keyboard/LSL clock domain mismatch detected in practice.")
                matched = next(
                    (d for d in pending
                     if not d["resolved"]
                     and d["onset"] + RESPONSE_WINDOW[0] <= pt <= d["onset"] + RESPONSE_WINDOW[1]),
                    None)
                if matched is not None:
                    matched["resolved"] = True
                    n_hit += 1
                    fb_stim.setText("HIT")
                    fb_stim.setColor("lime")
                else:
                    n_fa += 1
                    fb_stim.setText("FALSE ALARM")
                    fb_stim.setColor("red")
                fb_until = now + FEEDBACK_SEC
                need_redraw = True

            # --- deviants whose window has now expired without a response ---
            for d in pending:
                if not d["resolved"] and now > d["onset"] + RESPONSE_WINDOW[1]:
                    d["resolved"] = True
                    n_miss += 1
                    fb_stim.setText("MISSED")
                    fb_stim.setColor("red")
                    fb_until = now + FEEDBACK_SEC
                    need_redraw = True
            pending = [d for d in pending if not d["resolved"]]

            # --- clear stale feedback ---
            if need_redraw or (fb_until and now > fb_until):
                demo_stim.setText("PRACTICE\n\nPress SPACE when you hear a change.")
                demo_stim.setColor("white")
                demo_stim.draw()
                if now <= fb_until:
                    fb_stim.draw()
                else:
                    fb_until = 0.0
                win.flip()
                need_redraw = False

            if now >= planned:
                break
            time.sleep(0.004)

        snd.setSound(value=bursts[i], hamming=False)
        snd.play()
        onset = pylsl.local_clock() + AUDIO_LATENCY_SEC
        if stim_type != "standard":
            pending.append({"onset": onset, "resolved": False})

    # Keep polling through the final response/ERP window. Previously this was a
    # blind wait, so a practice sequence ending in a deviant could not be hit.
    practice_tail_end = onset + max(POST_BLOCK_RECORDING_SEC, RESPONSE_WINDOW[1] + 0.2)
    while pylsl.local_clock() < practice_tail_end:
        now = pylsl.local_clock()
        keys = kb.getKeys(keyList=[RESPONSE_KEY, "escape"], waitRelease=False, clear=True)
        if any(k.name == "escape" for k in keys):
            return False
        for k in keys:
            pt = press_time_to_lsl(k.tDown)
            matched = next(
                (d for d in pending
                 if not d["resolved"]
                 and d["onset"] + RESPONSE_WINDOW[0] <= pt <= d["onset"] + RESPONSE_WINDOW[1]),
                None,
            )
            if matched is not None:
                matched["resolved"] = True
                n_hit += 1
                fb_stim.setText("HIT")
                fb_stim.setColor("lime")
            else:
                n_fa += 1
                fb_stim.setText("FALSE ALARM")
                fb_stim.setColor("red")
            fb_until = now + FEEDBACK_SEC
            need_redraw = True
        for d in pending:
            if not d["resolved"] and now > d["onset"] + RESPONSE_WINDOW[1]:
                d["resolved"] = True
                n_miss += 1
                fb_stim.setText("MISSED")
                fb_stim.setColor("red")
                fb_until = now + FEEDBACK_SEC
                need_redraw = True
        pending = [d for d in pending if not d["resolved"]]
        if need_redraw or (fb_until and now > fb_until):
            demo_stim.setText("PRACTICE\n\nFinal response window...")
            demo_stim.setColor("white")
            demo_stim.draw()
            if now <= fb_until:
                fb_stim.draw()
            else:
                fb_until = 0.0
            win.flip()
            need_redraw = False
        time.sleep(0.004)

    n_dev_practice = sum(1 for s in seq if s != "standard")
    show_and_wait(
        f"Practice complete.\n\n"
        f"Changed sounds presented: {n_dev_practice}\n"
        f"Detected (hits): {n_hit}\n"
        f"Missed: {n_miss}\n"
        f"False alarms: {n_fa}\n\n"
        "Remember: some changes are meant to be hard - press whenever you\n"
        "think you heard a change, even if you're not certain.\n\n"
        "Press SPACE to review the recording instructions.")
    return True


if RUN_TRAINING:
    run_token_demo()
    if not run_practice(PRACTICE_SEC):
        print("Aborted during practice.")
        stop_event.set()
        if not DEMO_ONLY:
            eeg_thread.join(timeout=2.0)
            sound_recorder.stop()
            live_recorder.stop()
        win.close()
        raise SystemExit(0)

if TASK_COMPONENT == "training":
    show_and_wait(
        "DEMO COMPLETE\n\n"
        "The examples and practice are finished. No EEG or resting-state data "
        "were recorded.\n\n"
        "Press SPACE to close."
    )
    win.close()
    print("Demo-only task complete; no output files were created.")
    raise SystemExit(0)

if TASK_MODE == "passive":
    show_and_wait(
        "PASSIVE RECORDING\n\n"
        "Keep your eyes open and look straight ahead.\n\n"
        "Remain relaxed and still. Do not respond to the sounds.\n\n"
        "Press SPACE when the experimenter is ready to begin."
    )
else:
    show_and_wait(FINAL_RECORDING_REMINDER)
kb.clearEvents()  # make sure no practice press leaks into the recorded task

# Recording indicator; the loop refreshes a quiet progress bar and block count.
recording_stim = visual.TextStim(
    win,
    text=(
        "\u25CF RECORDING\n\nPress SPACE whenever you notice a change in the sound."
        if RESPONSE_ENABLED
        else "\u25CF RECORDING\n\nListen quietly without responding."
    ),
    color="red", height=0.05, wrapWidth=1.6, pos=(0, 0),
)
PROGRESS_BAR_WIDTH = 0.48
PROGRESS_BAR_HEIGHT = 0.014
progress_bar_background = visual.Rect(
    win,
    width=PROGRESS_BAR_WIDTH,
    height=PROGRESS_BAR_HEIGHT,
    pos=(0, -0.20),
    fillColor="dimgray",
    lineColor="dimgray",
)
progress_bar_fill = visual.Rect(
    win,
    width=0.001,
    height=PROGRESS_BAR_HEIGHT,
    pos=(-PROGRESS_BAR_WIDTH / 2.0, -0.20),
    fillColor="firebrick",
    lineColor="firebrick",
)


# =========================
# 8) Run the paradigm
# =========================
t0 = pylsl.local_clock()
trial_rows = []
press_times = []  # harvested continuously below, rather than fetched once at the very end
if not DEMO_ONLY and RESUMED_RUN:
    if os.path.isfile(checkpoint_trials_csv):
        try:
            _restored_trials = pd.read_csv(checkpoint_trials_csv)
            trial_rows = _restored_trials.to_dict("records")
        except (OSError, ValueError) as exc:
            print(f"  [WARNING] Could not restore trial checkpoint: {exc}")
    if os.path.isfile(checkpoint_keypresses_csv):
        try:
            _restored_presses = pd.read_csv(checkpoint_keypresses_csv)
            press_times = [
                float(value)
                for value in _restored_presses.get("press_time_lsl", [])
                if pd.notna(value)
            ]
        except (OSError, ValueError, TypeError) as exc:
            print(f"  [WARNING] Could not restore keypress checkpoint: {exc}")
    print(
        f"Restored {len(trial_rows)} trials and {len(press_times)} keypresses "
        "from the interrupted run."
    )
actual_onset = t0  # safe fallback if Escape is pressed before any trial actually plays
next_planned_onset = t0
last_status_update = 0.0
rapid_qc_results = []
qc_intervals = []
extension_intervals = []


def draw_progress_bar(progress: float):
    """Draw a fixed-size, non-numeric task progress indicator."""
    fraction = float(np.clip(progress, 0.0, 1.0))
    fill_width = max(0.001, PROGRESS_BAR_WIDTH * fraction)
    progress_bar_fill.setWidth(fill_width)
    progress_bar_fill.setPos((
        -PROGRESS_BAR_WIDTH / 2.0 + fill_width / 2.0,
        -0.20,
    ))
    progress_bar_background.draw()
    progress_bar_fill.draw()


def draw_oddball_status(next_trial_idx: int):
    active_elapsed = min(next_trial_idx * SOA_SEC, DURATION_SEC)
    blocks_completed = min(total_blocks, int(active_elapsed // BREAK_INTERVAL_SEC))
    current_block = min(total_blocks, blocks_completed + 1)
    task_instruction = (
        "Press SPACE whenever you notice a change in the sound."
        if RESPONSE_ENABLED
        else "Listen quietly without responding."
    )
    recording_stim.setText(
        "\u25cf RECORDING\n\n"
        f"{task_instruction}\n\n"
        f"Block {current_block}/{total_blocks}"
    )
    recording_stim.setColor("red")
    recording_stim.draw()
    draw_progress_bar(next_trial_idx / max(1, len(stim_seq)))
    win.flip()


def harvest_runtime_keys(trial_idx: int):
    key_list = [RESPONSE_KEY, "escape"] if RESPONSE_ENABLED else ["escape"]
    new_keys = kb.getKeys(keyList=key_list, waitRelease=False, clear=True)
    if any(k.name == "escape" for k in new_keys):
        print(f"  [Escape pressed @ trial {trial_idx} -- stopping early]")
        raise KeyboardInterrupt
    for k in new_keys:
        if k.name != RESPONSE_KEY:
            continue
        pt = press_time_to_lsl(k.tDown)
        if not press_times:
            _rel = pt - t0
            if not (-1.0 < _rel < DURATION_SEC + 3600.0):
                print(f"\n[CRITICAL] First key press maps to t={_rel:.1f}s relative to session "
                      f"start -- outside the plausible range. The keyboard/LSL clock mapping "
                      f"is wrong, so every press would be scored as a false alarm and every "
                      f"deviant as a miss. Aborting.\n")
                raise RuntimeError("Keyboard/LSL clock domain mismatch detected at runtime.")
        press_times.append(pt)
        print(f"  [space detected @ trial {trial_idx}, t={pt - t0:6.1f}s]")


def save_completed_mmn_block(block_idx: int, checkpoint_label: str):
    block_trials = [
        row for row in trial_rows
        if int(row.get("block_idx", -1)) == int(block_idx)
    ]
    if not block_trials:
        print(f"  [WARNING] No trials found for checkpoint {checkpoint_label}.")
        return False
    recording_stim.setText(
        "BLOCK COMPLETE\n\nSaving EEG and behavioral data...\n\n"
        "Please remain relaxed."
    )
    recording_stim.setColor("white")
    recording_stim.draw()
    win.flip()
    segment_start = float(block_trials[0]["actual_onset_lsl"]) + QC_EPOCH_WINDOW[0]
    segment_end = float(block_trials[-1]["actual_onset_lsl"]) + max(
        POST_BLOCK_RECORDING_SEC,
        RESPONSE_WINDOW[1] if RESPONSE_ENABLED else 0.0,
    )
    saved = save_recording_checkpoint(
        checkpoint_label,
        trials=trial_rows,
        presses=press_times,
        segment_start=segment_start,
        segment_end=segment_end,
        segment_trials=block_trials,
        segment_filename=f"{checkpoint_label}_raw.fif",
        segment_sti_code=98,
    )
    if saved:
        completed_initial = sum(
            1 for row in trial_rows if row.get("segment") == "initial"
        )
        update_task_progress(
            OUT_DIR,
            completed_units=completed_initial,
            completed_blocks=block_idx,
            checkpoint={
                "label": checkpoint_label,
                "block_index": int(block_idx),
                "completed_units": completed_initial,
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                "segment_file": os.path.join(
                    "checkpoints", f"{checkpoint_label}_raw.fif"
                ),
            },
        )
    return saved


def run_scheduled_break(completed_blocks: int):
    marker_outlet.push_sample([f"BREAK_{completed_blocks}_START"])
    break_started = pylsl.local_clock()

    if BREAK_DURATION_SEC is None:
        demo_stim.setText(
            "BREAK\n\n"
            f"Block {completed_blocks}/{total_blocks} complete\n\n"
            "Take a short rest.\n\n"
            "Press SPACE when you are ready to continue.")
        demo_stim.setColor("white"); demo_stim.draw(); win.flip()
        wait_for_space_or_abort()
    else:
        t_end = break_started + BREAK_DURATION_SEC
        while pylsl.local_clock() < t_end:
            remaining = t_end - pylsl.local_clock()
            demo_stim.setText(
                "BREAK\n\n"
                f"Block {completed_blocks}/{total_blocks} complete\n\n"
                "Please remain relaxed.")
            demo_stim.setColor("white"); demo_stim.draw()
            draw_progress_bar(1.0 - remaining / BREAK_DURATION_SEC)
            win.flip()
            if "escape" in event.getKeys(["escape"]):
                raise KeyboardInterrupt
            time.sleep(0.25)
        demo_stim.setText("Press SPACE to continue.")
        demo_stim.draw(); win.flip()
        wait_for_space_or_abort()

    kb.clearEvents()
    marker_outlet.push_sample([f"BREAK_{completed_blocks}_END"])
    print(f"  break {completed_blocks}/{total_blocks}: {pylsl.local_clock() - break_started:.1f}s")
    draw_oddball_status(completed_blocks * trials_per_block)
    return pylsl.local_clock() + 1.0


def write_rapid_qc_log():
    try:
        with open(rapid_qc_json, "w", encoding="utf-8") as qc_file:
            json.dump(
                {
                    "method": {
                        "environment_id": ENVIRONMENT_ID,
                        "task_mode": TASK_MODE,
                        "cluster": list(QC_CLUSTER),
                        "filter_hz": [QC_L_FREQ, QC_H_FREQ],
                        "epoch_window_sec": list(QC_EPOCH_WINDOW),
                        "baseline_window_sec": list(QC_BASELINE_WINDOW),
                        "mmn_window_sec": list(QC_MMN_WINDOW),
                        "epoch_rejection_peak_to_peak_uV": QC_EPOCH_PTP_UV,
                        "sme_method": (
                            "Deviant minus all retained task standards; analytic SME combines "
                            "the variances of both MMN-window mean-amplitude estimates."
                        ),
                        "sme_criterion_uV": QC_SME_CRITERION_UV,
                        "minimum_accepted_trials_per_deviant": (
                            QC_MIN_ACCEPTED_PAIRS_PER_DEVIANT
                        ),
                        "interpretation": (
                            "SME quantifies score precision, not the presence of an MMN. "
                            "Effect polarity and precision are reported separately."
                        ),
                    },
                    "checkpoints": rapid_qc_results,
                    "qc_intervals": qc_intervals,
                    "extension_intervals": extension_intervals,
                },
                qc_file,
                indent=2,
            )
    except OSError as exc:
        print(f"  [WARNING] Could not update rapid MMN QC log: {exc}")


def run_rapid_qc_checkpoint(checkpoint_number: int) -> str:
    """Show rapid MMN results and return 'continue' or 'stop'."""
    qc_started = pylsl.local_clock()
    marker_outlet.push_sample([f"RAPID_QC_{checkpoint_number}_START"], timestamp=qc_started)
    recording_stim.setText(
        "QUALITY CHECK IN PROGRESS\n\n"
        "Please remain relaxed and still.\n\n"
        "The EEG recording is continuing."
    )
    recording_stim.setColor("white")
    recording_stim.draw()
    win.flip()
    kb.clearEvents()

    try:
        qc_data, qc_timestamps = snapshot_recorded_eeg()
        qc = compute_deviant_specific_rapid_mmn_qc(
            qc_data,
            qc_timestamps,
            trial_rows,
            ch_labels,
            CH_TYPES,
            fs_eeg,
            deviant_types=DEVIANT_TYPES,
            cluster=QC_CLUSTER,
            l_freq=QC_L_FREQ,
            h_freq=QC_H_FREQ,
            epoch_window=QC_EPOCH_WINDOW,
            baseline_window=QC_BASELINE_WINDOW,
            measurement_window=QC_MMN_WINDOW,
            rejection_peak_to_peak_uv=QC_EPOCH_PTP_UV,
            minimum_accepted_per_deviant=QC_MIN_ACCEPTED_PAIRS_PER_DEVIANT,
            sme_criterion_uv=QC_SME_CRITERION_UV,
            correction_factor=CORRECTION_FACTOR,
        )
    except Exception as exc:
        qc = {
            "available": False,
            "status": "ANALYSIS ERROR",
            "message": f"Rapid QC failed, but the EEG is still recording: {exc}",
        }
        print(f"  [WARNING] Rapid MMN QC failed: {exc}")
    plot_name = f"rapid_mmn_qc_{checkpoint_number:02d}.png"
    plot_path = os.path.join(OUT_DIR, plot_name)
    plot_available = True
    try:
        save_deviant_specific_rapid_mmn_qc_plot(qc, plot_path, checkpoint_number)
    except Exception as exc:
        plot_available = False
        print(f"  [WARNING] Could not save/display rapid MMN QC plot: {exc}")

    decision_stim = visual.TextStim(
        win,
        text=(
            "EXPERIMENTER DECISION:  [S] Stop and save    "
            f"[C] Continue for {QC_EXTENSION_SEC / 60.0:.0f} more minutes\n"
            "SME reports precision only; inspect each waveform and its effect assessment."
        ),
        color="white",
        height=0.027,
        wrapWidth=1.65,
        pos=(0, -0.455),
    )
    event.clearEvents()
    if plot_available:
        image_stim = visual.ImageStim(
            win,
            image=plot_path,
            size=(1.58, 0.78),
            pos=(0, 0.055),
        )
        image_stim.draw()
    else:
        recording_stim.setText(
            f"RAPID MMN QC: {qc['status']}\n\n{qc['message']}"
        )
        recording_stim.setColor("white")
        recording_stim.draw()
    decision_stim.draw()
    win.flip()
    choice = event.waitKeys(keyList=["s", "c", "escape"])[-1]
    decision = "continue" if choice == "c" else "stop"
    kb.clearEvents()
    event.clearEvents()

    qc_finished = pylsl.local_clock()
    marker_outlet.push_sample(
        [f"RAPID_QC_{checkpoint_number}_END_{decision.upper()}"],
        timestamp=qc_finished,
    )
    qc_record = serialize_deviant_specific_rapid_mmn_qc(qc)
    qc_record.update({
        "checkpoint_number": checkpoint_number,
        "plot_file": plot_name if plot_available else None,
        "decision": decision,
        "started_lsl": qc_started,
        "finished_lsl": qc_finished,
        "duration_sec": qc_finished - qc_started,
        "trials_available": len(trial_rows),
    })
    rapid_qc_results.append(qc_record)
    qc_intervals.append({
        "checkpoint_number": checkpoint_number,
        "start_lsl": qc_started,
        "end_lsl": qc_finished,
        "decision": decision,
    })
    write_rapid_qc_log()
    save_recording_checkpoint(
        f"rapid_qc_{checkpoint_number:02d}_{decision}",
        trials=trial_rows,
        presses=press_times,
    )
    print(
        f"  Rapid MMN QC {checkpoint_number}: {qc_record['status']} | "
        f"decision={decision} | plot={plot_path}"
    )
    return decision


def run_qc_extension(extension_number: int):
    """Present one additional oddball block and append it to the current run."""
    n_extension_trials = max(1, int(round(QC_EXTENSION_SEC / SOA_SEC)))
    extension_sequence, extension_habituation = build_blocked_trial_sequence(
        n_extension_trials,
        n_extension_trials,
        HABITUATION_STANDARDS,
        RUN_LENGTH_PROBS,
        DEVIANT_TYPES,
        DEVIANT_BLOCK_SIZE,
        rng,
    )
    recording_stim.setText(
        f"PREPARING EXTENSION {extension_number}\n\n"
        "Please remain relaxed and still."
    )
    recording_stim.setColor("white")
    recording_stim.draw()
    win.flip()
    extension_bursts = [
        make_burst(stim_type, FS_AUDIO, rng)
        for stim_type in extension_sequence
    ]

    kb.clearEvents()
    extension_started = pylsl.local_clock()
    marker_outlet.push_sample(
        [f"QC_EXTENSION_{extension_number}_START"],
        timestamp=extension_started,
    )
    next_onset = extension_started + 1.0
    extension_last_onset = extension_started
    status_updated = 0.0
    block_idx = total_blocks + extension_number

    for local_idx, stim_type in enumerate(extension_sequence):
        trial_idx = len(trial_rows)
        harvest_runtime_keys(trial_idx)
        try:
            win.winHandle.dispatch_events()
        except AttributeError:
            pass

        now = pylsl.local_clock()
        if STATUS_UPDATE_SEC is not None and now - status_updated >= STATUS_UPDATE_SEC:
            recording_stim.setText(
                "\u25cf RECORDING EXTENSION\n\n"
                + (
                    "Press SPACE whenever you notice a change in the sound.\n\n"
                    if RESPONSE_ENABLED
                    else "Listen quietly without responding.\n\n"
                )
                + f"Extension {extension_number}"
            )
            recording_stim.setColor("red")
            recording_stim.draw()
            draw_progress_bar(local_idx / max(1, len(extension_sequence)))
            win.flip()
            status_updated = pylsl.local_clock()

        nominal_onset = next_onset
        planned_onset = nominal_onset + stimulus_timing_offset(stim_type)
        while True:
            remaining = planned_onset - pylsl.local_clock()
            if remaining <= 0:
                break
            if remaining > 0.005:
                harvest_runtime_keys(trial_idx)
                try:
                    win.winHandle.dispatch_events()
                except AttributeError:
                    pass
                time.sleep(min(remaining - 0.003, 0.02))

        snd.setSound(value=extension_bursts[local_idx], hamming=False)
        snd.play()
        extension_last_onset = pylsl.local_clock() + AUDIO_LATENCY_SEC
        is_habituation = bool(extension_habituation[local_idx])
        marker_label = "habituation_standard" if is_habituation else stim_type
        marker_outlet.push_sample(
            [f"{trial_idx}:{marker_label}"],
            timestamp=extension_last_onset,
        )
        trial_rows.append({
            "trial_idx": trial_idx,
            "stim_type": stim_type,
            **stimulus_details(stim_type),
            "is_deviant": stim_type != "standard",
            "is_habituation": is_habituation,
            "gap_duration_sec": GAP_DURATIONS.get(stim_type, 0.0),
            "planned_onset_lsl": planned_onset,
            "actual_onset_lsl": extension_last_onset,
            "block_idx": block_idx,
            "segment": "qc_extension",
            "qc_extension_idx": extension_number,
            "task_mode": TASK_MODE,
        })
        next_onset = nominal_onset + SOA_SEC

    tail_end = extension_last_onset + max(
        POST_TASK_RECORDING_SEC,
        RESPONSE_WINDOW[1],
    )
    while pylsl.local_clock() < tail_end:
        harvest_runtime_keys(len(trial_rows))
        time.sleep(0.05)

    extension_finished = pylsl.local_clock()
    marker_outlet.push_sample(
        [f"QC_EXTENSION_{extension_number}_END"],
        timestamp=extension_finished,
    )
    extension_intervals.append({
        "extension_number": extension_number,
        "start_lsl": extension_started,
        "end_lsl": extension_finished,
        "active_duration_sec": QC_EXTENSION_SEC,
        "n_trials": len(extension_sequence),
        "block_idx": block_idx,
    })
    save_completed_mmn_block(
        block_idx,
        f"mmn_extension_{extension_number:02d}",
    )
    write_rapid_qc_log()


draw_oddball_status(0)
t0 = pylsl.local_clock()
actual_onset = t0
next_planned_onset = t0
last_status_update = t0

gc.disable()  # avoid GC pauses landing in the middle of a trial and causing jitter
print("Running... (do not close this window; Ctrl+C to abort)")
run_interrupted = False
try:
    completed_initial_trials = sum(
        1 for row in trial_rows if row.get("segment") == "initial"
    )
    for idx in range(completed_initial_trials, len(stim_seq)):
        stim_type = stim_seq[idx]
        # harvest any responses since the last trial. Doing this once per trial (every
        # ~600 ms, outside the tight busy-wait below) keeps the keyboard buffer serviced
        # over the whole session and gives live console feedback that presses are being
        # captured at all -- rather than relying on a single fetch after 10 minutes.
        # Escape is also checked here as a reliable abort key -- once PsychoPy/PTB own
        # the window and audio device, Ctrl+C in the terminal is not always delivered
        # promptly, so Escape is the recommended way to stop a session early.
        harvest_runtime_keys(idx)

        # lightweight OS event pump for the window (mouse/keyboard/window messages),
        # WITHOUT swapping buffers (unlike win.flip(), this does not wait for vsync).
        # This keeps macOS from flagging the window/process as "not responding"
        # between the scheduled status redraws.
        try:
            win.winHandle.dispatch_events()
        except AttributeError:
            pass

        if STATUS_UPDATE_SEC is not None:
            now = pylsl.local_clock()
            if now - last_status_update >= STATUS_UPDATE_SEC:
                draw_oddball_status(idx)
                last_status_update = pylsl.local_clock()

        nominal_onset = next_planned_onset
        planned_onset = nominal_onset + stimulus_timing_offset(stim_type)

        # hybrid wait: sleep coarsely while there's plenty of time left (to avoid
        # burning CPU), then busy-spin (no sleep) for the final ~3 ms, since
        # time.sleep() can overshoot by several ms depending on OS scheduling
        # granularity -- the spin gets us the last bit of precision back.
        # Keypresses are also harvested during the coarse-sleep portion (not
        # just once per trial) as extra insurance against dropped events.
        while True:
            remaining = planned_onset - pylsl.local_clock()
            if remaining <= 0:
                break
            elif remaining > 0.005:
                harvest_runtime_keys(idx)
                # keep the window's event queue serviced during the wait too
                try:
                    win.winHandle.dispatch_events()
                except AttributeError:
                    pass
                time.sleep(min(remaining - 0.003, 0.02))
            # else: busy-spin, no sleep (final few ms -- no polling here to preserve timing precision)

        snd.setSound(value=pregenerated_bursts[idx], hamming=False)
        snd.play()
        # trigger time + the (constant) hardware output latency = true acoustic onset
        actual_onset = pylsl.local_clock() + AUDIO_LATENCY_SEC

        is_habituation = bool(habituation_flags[idx])
        marker_label = "habituation_standard" if is_habituation else stim_type
        marker_outlet.push_sample([f"{idx}:{marker_label}"], timestamp=actual_onset)

        is_dev = stim_type != "standard"
        trial_rows.append({
            "trial_idx": idx,
            "stim_type": stim_type,
            **stimulus_details(stim_type),
            "is_deviant": is_dev,
            "is_habituation": is_habituation,
            "gap_duration_sec": GAP_DURATIONS.get(stim_type, 0.0),
            "planned_onset_lsl": planned_onset,
            "actual_onset_lsl": actual_onset,
            "block_idx": int(idx // trials_per_block) + 1,
            "segment": "initial",
            "qc_extension_idx": 0,
            "task_mode": TASK_MODE,
        })
        next_planned_onset = nominal_onset + SOA_SEC

        if (idx + 1) % 100 == 0:
            print(f"  trial {idx + 1}/{len(stim_seq)} | t={actual_onset - t0:6.1f}s")

        if (idx + 1) < len(stim_seq) and (idx + 1) % trials_per_block == 0:
            response_grace_end = actual_onset + max(
                POST_BLOCK_RECORDING_SEC,
                RESPONSE_WINDOW[1],
            )
            while pylsl.local_clock() < response_grace_end:
                harvest_runtime_keys(idx)
                time.sleep(0.02)
            completed_blocks = int((idx + 1) // trials_per_block)
            save_completed_mmn_block(
                completed_blocks,
                f"mmn_block_{completed_blocks:02d}",
            )
            next_planned_onset = run_scheduled_break(completed_blocks)
            last_status_update = pylsl.local_clock()

    # tail wait so the final deviant's response window can still be captured
    # (based on the actual last trial played, so an early Escape doesn't wait
    # out the rest of the full planned session length)
    end_time = actual_onset + max(
        POST_TASK_RECORDING_SEC,
        RESPONSE_WINDOW[1],
    )
    while pylsl.local_clock() < end_time:
        harvest_runtime_keys(len(trial_rows))
        time.sleep(0.05)

    save_completed_mmn_block(
        total_blocks,
        f"mmn_block_{total_blocks:02d}",
    )

    if RAPID_MMN_QC_ENABLED:
        checkpoint_number = 1
        extension_number = 0
        while run_rapid_qc_checkpoint(checkpoint_number) == "continue":
            extension_number += 1
            run_qc_extension(extension_number)
            checkpoint_number += 1
except KeyboardInterrupt:
    run_interrupted = True
    print("\nStopped by user.")
    save_recording_checkpoint(
        "aborted_partial",
        trials=trial_rows,
        presses=press_times,
    )
except Exception:
    mark_task_interrupted(OUT_DIR, reason="runtime_error")
    save_recording_checkpoint(
        "error_partial",
        trials=trial_rows,
        presses=press_times,
    )
    stop_event.set()
    eeg_thread.join(timeout=2.0)
    sound_recorder.stop()
    live_recorder.stop()
    raise
finally:
    gc.enable()

stop_event.set()
eeg_thread.join(timeout=2.0)
sound_recorder.stop()
save_recording_checkpoint(
    "interrupted_saved" if run_interrupted else "recording_complete",
    trials=trial_rows,
    presses=press_times,
)
live_recorder.stop()

# "done" screen
instructions_stim.setText("Thank you -- all done!")
instructions_stim.draw()
win.flip()
done_screen_start = pylsl.local_clock()
while pylsl.local_clock() - done_screen_start < 2.0:
    if "escape" in event.getKeys(["escape"]):
        break
    time.sleep(0.05)
win.close()


# =========================
# 9) Collect + classify keyboard responses
# =========================
# final harvest of anything captured since the last per-trial poll (including the
# tail-wait window after the last stimulus)
if RESPONSE_ENABLED:
    final_keys = kb.getKeys(keyList=[RESPONSE_KEY], waitRelease=False, clear=True)
    press_times.extend(press_time_to_lsl(k.tDown) for k in final_keys)
    print(f"Total space presses captured: {len(press_times)}")
else:
    print("Passive task: response capture and behavioral scoring were disabled.")
pd.DataFrame({
    "press_idx": range(len(press_times)),
    "press_time_lsl": sorted(press_times),
    "press_time_elapsed_sec": [pt - t0 for pt in sorted(press_times)],
}).to_csv(keypresses_csv, index=False)

trials_df = pd.DataFrame(trial_rows)

# --- stimulus timing quality report ---------------------------------------
# For an ERP study the SOA regularity is not a nicety: onset jitter smears the averaged
# waveform and inflates latency variance. These numbers tell you whether the run is usable.
if len(trials_df) > 1:
    onset_err_ms = (trials_df["actual_onset_lsl"] - trials_df["planned_onset_lsl"]) * 1000.0
    soa_ms = trials_df["actual_onset_lsl"].diff().dropna() * 1000.0
    print("\n--- Stimulus timing quality ---")
    print(f"  onset error vs schedule : mean {onset_err_ms.mean():+.2f} ms | "
          f"sd {onset_err_ms.std():.2f} ms | max {onset_err_ms.abs().max():.2f} ms")
    print(f"  realized SOA            : mean {soa_ms.mean():.2f} ms | "
          f"sd {soa_ms.std():.2f} ms | min {soa_ms.min():.2f} | max {soa_ms.max():.2f} "
          f"(target {SOA_SEC*1000:.0f} ms)")
    if onset_err_ms.abs().max() > 10.0:
        print("  [WARNING] onset error exceeds 10 ms on at least one trial. Close other "
              "applications, run outside the debugger, and re-check before collecting data.")
    trials_df["onset_error_ms"] = onset_err_ms

if RESPONSE_ENABLED:
    trials_df, false_alarms = classify_responses(press_times, trials_df, RESPONSE_WINDOW)
else:
    trials_df["responded"] = False
    trials_df["response_time_lsl"] = np.nan
    trials_df["rt_sec"] = np.nan
    trials_df["outcome"] = "not_applicable_passive"
    false_alarms = []

n_dev = int(trials_df["is_deviant"].sum())
n_hits = int((trials_df["outcome"] == "hit").sum())
hit_rate = (n_hits / n_dev) if RESPONSE_ENABLED and n_dev else np.nan
mean_rt = float(trials_df.loc[trials_df["outcome"] == "hit", "rt_sec"].mean()) if n_hits else np.nan
summary_outcome = (
    f"hit_rate={hit_rate:.3f};n_fa={len(false_alarms)}"
    if RESPONSE_ENABLED
    else "passive_no_response_scoring"
)

summary_row = {
    "trial_idx": np.nan, "stim_type": "SUMMARY", "is_deviant": np.nan,
    "is_habituation": np.nan, "gap_duration_sec": np.nan,
    "planned_onset_lsl": np.nan, "actual_onset_lsl": np.nan, "responded": np.nan,
    "response_time_lsl": np.nan, "rt_sec": mean_rt, "outcome": summary_outcome,
    "onset_error_ms": np.nan, "block_idx": np.nan,
    "segment": "summary", "qc_extension_idx": np.nan, "task_mode": TASK_MODE,
}
trials_df_out = pd.concat([trials_df, pd.DataFrame([summary_row])], ignore_index=True)
trials_df_out.to_csv(behavior_csv, index=False)

pd.DataFrame({"false_alarm_time_lsl": false_alarms}).to_csv(fa_csv, index=False)


# =========================
# 10) Save raw EEG
# =========================
eeg_data, eeg_ts = snapshot_recorded_eeg()
if not eeg_ts.size and os.path.isfile(live_eeg_sqlite):
    print("  [WARNING] In-memory EEG buffer is empty; recovering from the live recording.")
    eeg_data, eeg_ts = load_live_sqlite_recording(live_eeg_sqlite)

# sort by timestamp defensively (chunks should already arrive in order, but pull_chunk
# timing/threading jitter could in principle interleave them)
if eeg_ts.size:
    order = np.argsort(eeg_ts)
    eeg_ts = eeg_ts[order]
    eeg_data = eeg_data[order]

if eeg_ts.size > 1 and sound_recorder is not None:
    try:
        sound_result = sound_recorder.save_for_eeg(
            OUT_DIR,
            run_base,
            eeg_start_lsl=float(eeg_ts[0]),
            eeg_end_lsl=float(eeg_ts[-1]),
        )
        print(f"Environment sound WAV: {sound_result['wav_path']}")
        print(f"Sound-level spans: {len(sound_result['events'])}")
        if rest_timestamps is not None:
            rest_sound_result = sound_recorder.save_for_eeg(
                OUT_DIR,
                f"{run_base}_rest_pre",
                eeg_start_lsl=float(rest_timestamps[0]),
                eeg_end_lsl=float(rest_timestamps[1]),
            )
    except Exception as exc:
        sound_result = None
        print(f"  [WARNING] Could not save synchronized environment sound: {exc}")

eeg_data_uV = eeg_data * CORRECTION_FACTOR  # apply the same hardware calibration used in the baseline scripts
if eeg_ts.size > 1:
    fs_effective = timestamp_derived_sample_rate(eeg_ts, fs_eeg)
else:
    fs_effective = float("nan")

# --- 8a) numpy backup (units: uV, timestamps in pylsl local_clock domain) ---
np.savez(
    eeg_npz,
    environment_id=ENVIRONMENT_ID,
    subject_id=SUBJECT_ID,
    session_id=SESSION_ID,
    laptop_id=LAPTOP_ID,
    timestamps=eeg_ts,
    data=eeg_data_uV,
    channel_labels=np.array(ch_labels),
    channel_types=np.array(CH_TYPES),
    audio_device=REQUESTED_AUDIO_DEVICE or "system_default",
    audio_library=REQUESTED_AUDIO_LIBRARY or "automatic",
    audio_volume_pct=REQUESTED_AUDIO_VOLUME_PCT,
    audio_latency_correction_ms=AUDIO_LATENCY_SEC * 1000.0,
    audio_latency_calibration_file=(
        _audio_latency_calibration["path"]
        if _audio_latency_calibration is not None
        else ""
    ),
    audio_latency_audit_json=json.dumps(_audio_latency_audit, sort_keys=True),
    task_mode=TASK_MODE,
    task_parameters_json=json.dumps(PARAMETER_PROTOCOL, sort_keys=True),
    stimulus_normalization="rms_before_gap",
    noise_rms_target=NOISE_RMS_TARGET,
    fs_nominal=fs_eeg,
    fs_effective=fs_effective,
    t0_session=t0,
    rapid_mmn_qc_enabled=RAPID_MMN_QC_ENABLED,
    rapid_mmn_qc_json=json.dumps(rapid_qc_results),
    qc_intervals_json=json.dumps(qc_intervals),
    extension_intervals_json=json.dumps(extension_intervals),
    sound_recording_json=json.dumps(sound_result or {}),
    rest_sound_recording_json=json.dumps(rest_sound_result or {}),
)

# --- EEG data-integrity check (run BEFORE trusting any epoching) ---
if eeg_ts.size > 1:
    t_eeg_start, t_eeg_end = float(eeg_ts[0]), float(eeg_ts[-1])
    span = t_eeg_end - t_eeg_start
    dts = np.diff(eeg_ts)
    max_gap = float(np.max(dts))
    n_expected = int(round(span * fs_eeg)) + 1
    n_missing = n_expected - len(eeg_ts)
    rate_mismatch = abs(fs_effective - fs_eeg) / fs_eeg > 0.005

    print("\n--- EEG data integrity ---")
    print(f"  samples recorded : {len(eeg_ts)}  (expected ~{n_expected} at nominal {fs_eeg:.1f} Hz)")
    print(f"  effective fs     : {fs_effective:.3f} Hz  (nominal {fs_eeg:.1f} Hz)")
    print(f"  largest gap      : {max_gap*1000:.2f} ms  (nominal interval {1000.0/fs_eeg:.2f} ms)")
    if rate_mismatch:
        print(
            f"  [WARNING] effective sampling rate differs from nominal by "
            f"{100 * abs(fs_effective - fs_eeg) / fs_eeg:.2f}% -- check the "
            f"stream configuration. The FIF time axis will use the "
            f"timestamp-derived {fs_effective:.3f} Hz rate."
        )
    expected_interval = 1.0 / fs_effective if fs_effective > 0 else 1.0 / fs_eeg
    if max_gap > 5.0 * expected_interval:
        print(f"  [WARNING] gap of {max_gap*1000:.1f} ms detected -- samples were dropped. "
              f"Event alignment is still correct (events are snapped to real samples below), "
              f"but the continuous data has discontinuities.")
    if n_missing > 0 and not rate_mismatch:
        print(f"  [WARNING] ~{n_missing} sample(s) appear to be missing overall.")

# --- MNE/Brainstorm-ready FIF, with stimulus + response events embedded ---
if eeg_ts.size:
    t_eeg_start = float(eeg_ts[0])
    fs_fif = (
        fs_effective
        if np.isfinite(fs_effective) and fs_effective > 0
        else float(fs_eeg)
    )

    info = mne.create_info(ch_names=list(ch_labels), sfreq=fs_fif, ch_types=CH_TYPES)
    # MNE/FIF store EEG amplitude in volts; our data is in uV, so convert (1 uV = 1e-6 V)
    raw = mne.io.RawArray(eeg_data_uV.T * 1e-6, info)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"),
                    match_case=False, on_missing="ignore", verbose=False)
    raw.info["description"] = embed_audio_latency_audit((
        f"Environment: {ENVIRONMENT_ID}; "
        f"Hardware reference: {HARDWARE_REFERENCE}; BIAS OUT: {BIAS_LOCATION}; "
        f"Audio output: {REQUESTED_AUDIO_DEVICE or 'system_default'}; "
        f"Stream gain: {REQUESTED_AUDIO_VOLUME_PCT:g}%; "
        f"Laptop: {LAPTOP_ID}; audio latency correction: "
        f"{AUDIO_LATENCY_SEC * 1000.0:.3f} ms; "
        f"Environment microphone: {RECORDING_MICROPHONE or 'none'}; "
        f"Task mode: {TASK_MODE}; "
        f"LSL nominal rate: {fs_eeg:.6g} Hz; "
        f"timestamp-derived rate: {fs_fif:.6g} Hz"
    ), _audio_latency_audit)

    # Brainstorm's FIF reader (in_fopen_fif.m) calls MATLAB's datestr() on the measurement
    # date. mne.io.RawArray leaves meas_date = None, and Brainstorm then fails with
    # "Unrecognized second format" instead of importing. Writing a real, whole-second UTC
    # date makes the file import cleanly. (Microseconds are stripped: some MATLAB/Brainstorm
    # versions also trip over fractional seconds.)
    raw.info["description"] = embed_reference_audit(raw.info["description"], acquisition_reference_audit(HARDWARE_REFERENCE))
    raw.set_meas_date(datetime.now(timezone.utc).replace(microsecond=0))

    def lsl_time_to_annot_onset(t_event: float) -> float:
        """Map an LSL-domain event time onto the annotation timeline.

        Rather than assuming perfectly uniform sampling (onset = t - t_start), we find the
        index of the nearest actually recorded sample and convert that index back to seconds
        using the timestamp-derived rate stored in the FIF. This avoids compressing the
        EEG and event time axes when the LSL stream advertises the wrong nominal rate.
        """
        i = int(np.searchsorted(eeg_ts, t_event))
        i = int(np.clip(i, 0, len(eeg_ts) - 1))
        if i > 0 and abs(eeg_ts[i - 1] - t_event) < abs(eeg_ts[i] - t_event):
            i -= 1
        return i / fs_fif

    onsets, durations, descriptions = [], [], []

    # index of the standard immediately preceding each deviant -- the Protocol's planned
    # analysis contrasts deviants against exactly these matched standards (to control for
    # stimulus-specific refractoriness), so they get their own label for easy selection.
    dev_idx = set(trials_df.index[trials_df["is_deviant"]])
    pre_dev_idx = {i - 1 for i in dev_idx if (i - 1) >= 0 and (i - 1) not in dev_idx}

    for i, r in trials_df.iterrows():
        if r["is_habituation"]:
            desc = "HABITUATION_STANDARD"
        elif r["stim_type"] == "standard":
            desc = "STANDARD_PRE" if i in pre_dev_idx else "STANDARD"
        else:
            desc = r["stim_type"].upper()  # e.g. DEV5 / DEV10 / DEV15
        onsets.append(lsl_time_to_annot_onset(r["actual_onset_lsl"]))
        durations.append(0.0)
        descriptions.append(desc)

    hit_times = trials_df.loc[trials_df["outcome"] == "hit", "response_time_lsl"].tolist()
    for t in hit_times:
        onsets.append(lsl_time_to_annot_onset(t))
        durations.append(0.0)
        descriptions.append("HIT")

    for t in false_alarms:
        onsets.append(lsl_time_to_annot_onset(t))
        durations.append(0.0)
        descriptions.append("FALSE_ALARM")

    for qc_interval in qc_intervals:
        qc_onset = lsl_time_to_annot_onset(qc_interval["start_lsl"])
        qc_end = lsl_time_to_annot_onset(qc_interval["end_lsl"])
        onsets.append(qc_onset)
        durations.append(max(0.0, qc_end - qc_onset))
        descriptions.append(
            f"RAPID_QC_{qc_interval['checkpoint_number']}_"
            f"{qc_interval['decision'].upper()}"
        )

    for sound_event in (sound_result or {}).get("events", []):
        sound_onset = lsl_time_to_annot_onset(sound_event["timestamp_lsl"])
        sound_end = lsl_time_to_annot_onset(
            float(sound_event["timestamp_lsl"])
            + float(sound_event["duration_sec"])
        )
        onsets.append(sound_onset)
        durations.append(max(0.0, sound_end - sound_onset))
        descriptions.append(str(sound_event["label"]))

    raw.set_annotations(mne.Annotations(onset=onsets, duration=durations, description=descriptions))

    # STI 014 channel: Brainstorm reads events from this, not from MNE annotations.
    # Powers-of-two codes allow bitwise identification of simultaneous events.
    STIM_CODE = {
        "STANDARD": 1, "STANDARD_PRE": 2,
        "DEV5": 4, "DEV10": 8, "DEV15": 16,
        "HIT": 32, "FALSE_ALARM": 64,
        "HABITUATION_STANDARD": 128,
    }
    n_samp_total = eeg_data_uV.shape[0]
    sti_arr = np.zeros((1, n_samp_total), dtype=np.float64)
    for desc_lbl, onset_sec in zip(descriptions, onsets):
        code = STIM_CODE.get(desc_lbl)
        if code is None:
            continue
        sample_idx = int(round(onset_sec * fs_fif))
        sample_idx = int(np.clip(sample_idx, 0, n_samp_total - 1))
        sti_arr[0, sample_idx] += float(code)

    sti_raw_ch = mne.io.RawArray(
        sti_arr,
        mne.create_info(["STI 014"], fs_fif, ["stim"]),
        verbose=False)
    raw.add_channels([sti_raw_ch], force_update_info=True)
    raw.save(eeg_fif, overwrite=True)
    print(f"  STI 014 codes used: {STIM_CODE}")

    n_pre = sum(1 for d in descriptions if d == "STANDARD_PRE")
    print(f"  annotations written: {len(descriptions)} "
          f"(incl. {n_pre} STANDARD_PRE = standards immediately preceding a deviant)")
else:
    print("[WARNING] No EEG samples were recorded; skipping FIF export.")


# =========================
# 10b) Resting state FIF export
# =========================
if eeg_ts.size and rest_timestamps is not None:
    save_segment_as_fif(eeg_data, eeg_ts,
                        rest_timestamps[0], rest_timestamps[1],
                        rest_pre_fif, "REST", sti_code=90,
                        additional_annotations=(
                            rest_sound_result or sound_result or {}
                        ).get("events", []))

# =========================
# 11) Sub-block (attentional fatigue) summary + plot
# =========================
actual_duration_sec = float(trials_df["actual_onset_lsl"].max() - t0) if len(trials_df) else 0.0
sb_df = summarize_blocks(
    trials_df,
    false_alarms,
    t0,
    actual_duration_sec,
    SUBBLOCK_SEC,
    SOA_SEC,
)

fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
if RESPONSE_ENABLED:
    axes[0].plot(sb_df["t_start_sec"] / 60.0, sb_df["hit_rate"], "o-", label="Hit rate")
    axes[0].set_ylabel("Hit rate")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, ls="--", alpha=0.4)
    ax0b = axes[0].twinx()
    ax0b.bar(sb_df["t_start_sec"] / 60.0, sb_df["n_false_alarms"], width=SUBBLOCK_SEC / 60.0 * 0.6,
             alpha=0.3, color="gray", label="False alarms")
    ax0b.set_ylabel("False alarms (count)")
    axes[0].set_title("Attentional fatigue: hit rate & false alarms per sub-block")
    axes[1].plot(sb_df["t_start_sec"] / 60.0, sb_df["mean_rt_sec"] * 1000.0, "o-", color="steelblue")
    axes[1].set_ylabel("Mean RT (ms)")
    axes[1].set_xlabel("Time-on-task (min)")
    axes[1].grid(True, ls="--", alpha=0.4)
else:
    block_counts = trials_df.groupby("block_idx").size()
    deviant_counts = trials_df[trials_df["is_deviant"]].groupby("block_idx").size()
    x = np.arange(len(block_counts))
    axes[0].bar(x, block_counts.values, color="steelblue", label="All trials")
    axes[0].bar(x, deviant_counts.reindex(block_counts.index, fill_value=0).values,
                color="firebrick", label="Deviants")
    axes[0].set_ylabel("Trial count")
    axes[0].set_title("Passive presentation counts by block")
    axes[0].legend()
    axes[1].axis("off")

fig.tight_layout()
fig.savefig(summary_pdf, bbox_inches="tight")

if run_interrupted:
    mark_task_interrupted(OUT_DIR, reason="operator_abort")
else:
    mark_task_completed(OUT_DIR)


# =========================
# Console summary
# =========================
print("\n=== SAVED FOR RESUME ===" if run_interrupted else "\n=== DONE ===")
print(f"Behavioral CSV: {behavior_csv}")
print(f"Raw keypress log: {keypresses_csv}")
print(f"False alarms CSV: {fa_csv}")
print(f"Raw EEG backup (.npz): {eeg_npz}  ({eeg_data.shape[0]} samples, {n_ch} channels)")
print(f"Live recoverable EEG: {live_eeg_sqlite}")
print(f"Raw EEG for Brainstorm (.fif): {eeg_fif}")
print(f"Rest-PRE  FIF: {rest_pre_fif}")
print(f"Summary plot: {summary_pdf}")
print(f"Recovery checkpoints: {checkpoint_dir} ({len(checkpoint_history)} saved)")
if rapid_qc_results:
    print(f"Rapid MMN QC: {rapid_qc_json} ({len(rapid_qc_results)} checkpoint(s))")
if RESPONSE_ENABLED:
    print(f"\nOverall: {n_dev} deviants | {n_hits} hits (hit rate={hit_rate:.3f}) | "
          f"{len(false_alarms)} false alarms | mean RT={mean_rt*1000:.1f} ms" if n_hits else
          f"\nOverall: {n_dev} deviants | 0 hits | {len(false_alarms)} false alarms")
else:
    print(f"\nPassive recording: {len(trials_df)} trials | {n_dev} deviants | no responses requested")
