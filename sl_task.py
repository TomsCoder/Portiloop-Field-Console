# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""
Sensation-Level (SL) Calibration Task
======================================
pip install numpy psychopy

Run this script BEFORE the main oddball session (oddball_paradigm_with_lsl.py).
It saves one calibration per subject and environment at
Database/<EnvironmentID>/<SubjectID>/sl_calibration.json. All sessions for that
subject in the same environment reuse it.

Method: participant adjusts the noise level with UP/DOWN arrows until they can
just barely hear it (detection threshold), then confirms with SPACE. The task
amplitude is set to SL_DB dB above that threshold in digital units.

NOTE: select the audio output and stream gain in the experiment console. Do not
change the system volume, stream gain, or headphone gain between this script
and the main session. The calibration is only valid while all remain fixed.

Folder: Database/<EnvironmentID>/<SubjectID>/sl_calibration.json
"""

import os
import json
import time
import argparse
from datetime import datetime, timezone

import numpy as np
from psychopy import prefs
from tmda_pav.audio.output import (
    audio_volume_factor,
    configure_psychopy_audio,
    requested_audio_device,
    requested_audio_library,
    requested_audio_volume_pct,
)
from tmda_pav.audio.stimuli import make_noise_burst
from tmda_pav.config.database import (
    calibration_file,
    requested_database_dir,
    subject_directory,
)
from tmda_pav.experiment.session import clean_identifier
from tmda_pav.experiment.task_session import (
    build_task_run_name,
    clean_optional_suffix,
    next_task_iteration,
)

REQUESTED_AUDIO_DEVICE = requested_audio_device()
REQUESTED_AUDIO_LIBRARY = requested_audio_library()
REQUESTED_AUDIO_VOLUME_PCT = requested_audio_volume_pct()
AUDIO_VOLUME_FACTOR = audio_volume_factor(REQUESTED_AUDIO_VOLUME_PCT)
configure_psychopy_audio(prefs, REQUESTED_AUDIO_DEVICE, REQUESTED_AUDIO_LIBRARY)
from psychopy import sound, visual, event, gui


# =========================
# Settings
# =========================
SL_DB            = 40.0   # dB above threshold to set the task amplitude (digital units)
SL_STEP_DB       = 2.0    # step size per UP/DOWN key press (dB)
SL_DB_MIN        = -100.0 # lowest level the participant can dial in (dBFS)
SL_DB_MAX        = 0.0    # highest level = full scale (0 dBFS); above this the signal clips
SL_START_DB      = -60.0  # starting level (dBFS)
FS_AUDIO         = 44100.0
STIM_DUR_SEC     = 0.200  # same as the main task (200 ms noise bursts)
NOISE_TYPE       = "white"
NOISE_RMS_TARGET = 0.20    # matches pre-gap token normalization in the MMN task
RAMP_MS          = 2.0    # cosine ramp on burst onset/offset (ms)
SOA_PREVIEW      = 1.0    # inter-burst interval in the SL task preview (s)
WINDOW_SIZE      = (900, 650)

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))


def make_burst(amplitude: float, rng: np.random.Generator) -> np.ndarray:
    """Apply SL settings to the same waveform builder used by MMN."""
    if globals().get("SL_STIMULUS_SPEC") is not None:
        from tmda_pav.audio.generation import generate_sound
        return generate_sound(SL_STIMULUS_SPEC, sample_rate=FS_AUDIO, rng=rng, amplitude=amplitude)
    return make_noise_burst(
        noise_type=NOISE_TYPE,
        duration_sec=STIM_DUR_SEC,
        sample_rate=FS_AUDIO,
        rng=rng,
        target_rms=NOISE_RMS_TARGET,
        amplitude=amplitude,
        outer_ramp_ms=RAMP_MS,
    )


# =========================
# Main
# =========================

def main():
    rng = np.random.default_rng()

    # ── Subject / Session dialog ─────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="Run the FatigueMMN SL calibration task.")
    parser.add_argument("--database-dir", default=requested_database_dir(script_dir=SCRIPT_DIR))
    parser.add_argument("--environment-id", default="", help="Environment ID, passed by the launcher.")
    parser.add_argument("--subject-id", default="", help="Subject ID, passed by the launcher.")
    parser.add_argument("--session-id", default="", help="Session ID, passed by the launcher.")
    parser.add_argument("--suffix", default="", help="Optional output label from the launcher.")
    parser.add_argument("--laptop-id", default="", help="Laptop ID, passed by the launcher.")
    parser.add_argument("--audio-device", default=REQUESTED_AUDIO_DEVICE,
                        help="PsychoPy output device name, passed by the launcher.")
    parser.add_argument("--audio-library", default=REQUESTED_AUDIO_LIBRARY,
                        help="PsychoPy audio backend selected by the launcher.")
    parser.add_argument("--audio-volume-pct", default=REQUESTED_AUDIO_VOLUME_PCT, type=float,
                        help="PsychoPy stream gain percentage, passed by the launcher.")
    from tmda_pav.experiment.parameters import parse_task_arguments, sl_settings
    args = parse_task_arguments(parser, "sl")
    globals().update(sl_settings(args.task_protocol))

    info = {"Environment ID": args.environment_id, "Subject ID": args.subject_id}
    if not args.environment_id or not args.subject_id:
        dlg = gui.DlgFromDict(dictionary=info, title="SL Calibration - Subject Info",
                              order=["Environment ID", "Subject ID"], sortKeys=False)
        if not dlg.OK:
            raise SystemExit("Cancelled.")

    database_dir = os.path.abspath(os.path.expanduser(args.database_dir))
    environment_id = clean_identifier(info["Environment ID"])
    subject_id = clean_identifier(info["Subject ID"])
    suffix = clean_optional_suffix(args.suffix)
    subject_dir = subject_directory(database_dir, environment_id, subject_id)
    os.makedirs(subject_dir, exist_ok=True)
    cal_path = calibration_file(database_dir, environment_id, subject_id)

    # ── Warn if calibration already exists ───────────────────────────────────
    if os.path.isfile(cal_path):
        with open(cal_path) as f:
            existing = json.load(f)
        legacy_normalization = (
            existing.get("normalization") != "rms"
            or existing.get("noise_rms_target") != NOISE_RMS_TARGET
        )
        saved_stimulus = existing.get("task_parameters", {}).get("parameters", {})
        current_stimulus = args.task_protocol["parameters"]
        stimulus_keys = ("stimulus_type", "noise_type", "stimulus_wav", "frequency_hz",
                         "duration_sec", "target_rms", "ramp_ms", "sl_db")
        from tmda_pav.config.task_protocols import default_task_protocol
        stimulus_defaults = default_task_protocol("sl")["parameters"]
        stimulus_mismatch = any(saved_stimulus.get(key, stimulus_defaults[key]) != current_stimulus[key]
                                for key in stimulus_keys)
        existing_audio_device = str(existing.get("audio_device", "")).strip()
        existing_audio_library = str(existing.get("audio_library", "")).strip()
        audio_device_mismatch = bool(
            REQUESTED_AUDIO_DEVICE
            and existing_audio_device
            and existing_audio_device != REQUESTED_AUDIO_DEVICE
        )
        audio_library_mismatch = bool(
            REQUESTED_AUDIO_LIBRARY
            and existing_audio_library
            and existing_audio_library != REQUESTED_AUDIO_LIBRARY
        )
        existing_audio_volume_pct = float(existing.get("audio_volume_pct", 100.0))
        audio_volume_mismatch = not np.isclose(
            existing_audio_volume_pct,
            REQUESTED_AUDIO_VOLUME_PCT,
        )
        print(f"\nExisting calibration found for {environment_id} / {subject_id}:")
        print(f"  threshold={existing['threshold_amplitude']:.5f}  "
              f"task_amp={existing['task_amplitude']:.5f}  ({existing['sl_db']:.0f} dB SL)")
        reuse_dialog = gui.Dlg(title="Existing SL Calibration")
        reuse_dialog.addText(
            f"A calibration already exists for subject {subject_id} in "
            f"environment {environment_id}.\n\n"
            f"Threshold: {existing['threshold_amplitude']:.5f}\n"
            f"Task amplitude: {existing['task_amplitude']:.5f} "
            f"({existing['sl_db']:.0f} dB SL)\n\n"
            + (
                "This calibration predates RMS-normalized stimuli. Redoing it is "
                "recommended before running the updated MMN task.\n\n"
                if legacy_normalization else ""
            )
            + (
                f"This calibration used '{existing_audio_device}', but the selected "
                f"output is '{REQUESTED_AUDIO_DEVICE}'. Redo the calibration for the "
                "selected output.\n\n"
                if audio_device_mismatch else ""
            )
            + (
                f"This calibration used the '{existing_audio_library}' audio backend, "
                f"but '{REQUESTED_AUDIO_LIBRARY}' is selected. Redo the calibration "
                "for the selected backend.\n\n"
                if audio_library_mismatch else ""
            )
            + (
                f"This calibration used {existing_audio_volume_pct:g}% stream gain, "
                f"but {REQUESTED_AUDIO_VOLUME_PCT:g}% is selected. Redo the calibration "
                "at the selected stream gain.\n\n"
                if audio_volume_mismatch else ""
            )
            + ("The selected calibration stimulus or target SL differs. Redo calibration "
               "for the new settings.\n\n" if stimulus_mismatch else "")
            + "Choose whether to keep it or perform the hearing-level check again."
        )
        reuse_dialog.addField(
            "Action",
            choices=["Use existing calibration", "Redo calibration"],
            initial=(
                "Redo calibration"
                if (
                    legacy_normalization
                    or stimulus_mismatch
                    or audio_device_mismatch
                    or audio_library_mismatch
                    or audio_volume_mismatch
                )
                else "Use existing calibration"
            ),
        )
        selection = reuse_dialog.show()
        if not reuse_dialog.OK or selection[0] != "Redo calibration":
            print("Using existing calibration. Done.")
            return

    # ── PsychoPy window ──────────────────────────────────────────────────────
    win = visual.Window(size=WINDOW_SIZE, color="black", units="height",
                        fullscr=True, allowGUI=False)
    try:
        win.winHandle.activate()
    except AttributeError:
        pass

    hdr      = visual.TextStim(win, text="", color="white", height=0.045,
                                wrapWidth=1.6, pos=(0, 0.25))
    bar_bg   = visual.Rect(win, width=0.8, height=0.07, pos=(0, -0.05),
                            fillColor="darkgray", lineColor="white")
    bar_fill = visual.Rect(win, width=0.001, height=0.055, pos=(-0.4, -0.05),
                            fillColor="deepskyblue", lineColor=None)
    # left edge of the bar background (bar_bg is centred at x=0, width 0.8)
    BAR_LEFT_X = -0.4
    note     = visual.TextStim(win, text="", color="orange", height=0.035,
                                wrapWidth=1.6, pos=(0, -0.20))

    # ── Instructions ─────────────────────────────────────────────────────────
    hdr.setText(
        f"HEARING LEVEL CHECK\n"
        f"Environment: {environment_id}   Subject: {subject_id}\n\n"
        "You will hear a series of brief noise bursts.\n\n"
        "\u2191 UP arrow   = louder\n"
        "\u2193 DOWN arrow = softer\n"
        "SPACE         = confirm: this is the quietest level I can hear\n\n"
        "Press SPACE to begin."
    )
    hdr.setPos((0, 0))
    hdr.draw(); win.flip()
    if event.waitKeys(keyList=["space", "escape"])[-1] == "escape":
        win.close()
        raise SystemExit("SL task aborted.")

    # ── Create the one persistent Sound object ───────────────────────────────
    snd = sound.Sound(value=make_burst(10.0 ** (SL_START_DB / 20.0), rng),
                      sampleRate=FS_AUDIO, stereo=False, hamming=False,
                      volume=AUDIO_VOLUME_FACTOR)
    hdr.setPos((0, 0.25))

    # ── Adjustment loop ───────────────────────────────────────────────────────
    # The LEVEL (in dBFS) is the single source of truth. It is hard-clamped to
    # [SL_DB_MIN, SL_DB_MAX], and BOTH the audio amplitude and the on-screen bar
    # are derived from it every frame. This makes it impossible for the display
    # and the audio to diverge (the earlier bug: the bar/readout kept moving past
    # the amplitude floor while the sound stayed put).
    level_db   = SL_START_DB
    confirmed  = False

    def amp_from_db(db):
        return 10.0 ** (db / 20.0)   # dBFS -> linear amplitude (0..1)

    while not confirmed:
        level_db = float(np.clip(level_db, SL_DB_MIN, SL_DB_MAX))
        cur_amp  = amp_from_db(level_db)

        snd.setSound(value=make_burst(cur_amp, rng), hamming=False)
        snd.play()

        at_floor = level_db <= SL_DB_MIN + 1e-9
        at_ceil  = level_db >= SL_DB_MAX - 1e-9
        hdr.setText(
            "HEARING LEVEL CHECK\n\n"
            "\u2191 UP = louder      \u2193 DOWN = softer\n"
            "SPACE = confirm when you can JUST barely hear it\n\n"
            f"Level: {level_db:+.0f} dBFS"
            + ("   (minimum)" if at_floor else "")
            + ("   (maximum)" if at_ceil else "")
        )
        # bar fill maps the CLAMPED level linearly across [SL_DB_MIN, SL_DB_MAX].
        # Because level_db is already clamped, the bar can never show a level the
        # audio can't reach.
        frac   = (level_db - SL_DB_MIN) / (SL_DB_MAX - SL_DB_MIN)
        fill_w = max(0.001, min(0.8, 0.8 * frac))
        bar_fill.setWidth(fill_w)
        bar_fill.setPos((BAR_LEFT_X + fill_w / 2.0, -0.05))
        if at_floor:
            note.setColor("orange"); note.setText("At minimum level (floored).")
        elif at_ceil:
            note.setColor("orange"); note.setText("At maximum level (full scale).")
        else:
            note.setText("")
        hdr.draw(); bar_bg.draw(); bar_fill.draw(); note.draw()
        win.flip()

        # wait up to SOA_PREVIEW seconds for a key
        t_end = time.time() + SOA_PREVIEW
        while time.time() < t_end:
            keys = event.getKeys(["up", "down", "space", "escape"])
            if "escape" in keys:
                win.close(); raise SystemExit("SL task aborted.")
            if "up" in keys:
                level_db = min(SL_DB_MAX, level_db + SL_STEP_DB); break
            if "down" in keys:
                level_db = max(SL_DB_MIN, level_db - SL_STEP_DB); break
            if "space" in keys:
                confirmed = True; break
            time.sleep(0.005)

    # ── Confirm & compute task amplitude ─────────────────────────────────────
    threshold_db  = level_db
    threshold_amp = amp_from_db(threshold_db)
    task_db_raw   = threshold_db + SL_DB          # +SL_DB dB above threshold
    clipped       = task_db_raw > SL_DB_MAX
    task_db       = min(task_db_raw, SL_DB_MAX)   # clamp to full scale
    task_amp      = amp_from_db(task_db)

    msg = (
        f"Threshold confirmed at {threshold_db:+.0f} dBFS.\n\n"
        f"Task level will be set to +{SL_DB:.0f} dB above threshold "
        f"({task_db:+.0f} dBFS).\n"
    )
    if clipped:
        msg += (f"\n[WARNING] +{SL_DB:.0f} dB above threshold ({task_db_raw:+.0f} dBFS)\n"
                "would exceed full scale. Clamped to 0 dBFS.\n"
                "Consider raising system volume and re-running the SL task\n"
                "so the +{:.0f} dB headroom fits below full scale.\n".format(SL_DB))
    msg += "\nPress SPACE to save and exit."

    hdr.setPos((0, 0)); hdr.setText(msg); hdr.draw(); win.flip()
    if event.waitKeys(keyList=["space", "escape"])[-1] == "escape":
        win.close()
        raise SystemExit("SL task aborted.")
    win.close()

    # ── Save JSON ─────────────────────────────────────────────────────────────
    cal = {
        "subject_id":          subject_id,
        "environment_id":      environment_id,
        "session_id":          args.session_id,
        "suffix":              suffix,
        "laptop_id":           clean_identifier(args.laptop_id) if args.laptop_id else "",
        "timestamp":           datetime.now(timezone.utc).isoformat(),
        "noise_type":          NOISE_TYPE,
        "task_parameters":     args.task_protocol,
        "normalization":       "rms",
        "noise_rms_target":    NOISE_RMS_TARGET,
        "stim_dur_sec":        STIM_DUR_SEC,
        "sl_db":               SL_DB,
        "sl_step_db":          SL_STEP_DB,
        "sl_db_min":           SL_DB_MIN,
        "sl_db_max":           SL_DB_MAX,
        "threshold_db_fs":     float(threshold_db),
        "task_db_fs":          float(task_db),
        "threshold_amplitude": float(threshold_amp),
        "task_amplitude":      float(task_amp),
        "clipped":             clipped,
        "audio_device":        REQUESTED_AUDIO_DEVICE or "system_default",
        "audio_library":       REQUESTED_AUDIO_LIBRARY or "automatic",
        "audio_volume_pct":    REQUESTED_AUDIO_VOLUME_PCT,
    }
    history_parent = os.path.join(subject_dir, "_calibration_runs")
    os.makedirs(history_parent, exist_ok=True)
    iteration = next_task_iteration(
        history_parent,
        task_key="sl_calibration",
        suffix=suffix,
    )
    run_name = build_task_run_name(
        "sl_calibration",
        suffix=suffix,
        iteration=iteration,
    )
    history_dir = os.path.join(history_parent, run_name)
    os.makedirs(history_dir, exist_ok=False)
    cal["run_name"] = run_name

    for destination in (
        os.path.join(history_dir, "sl_calibration.json"),
        cal_path,
    ):
        temporary_path = f"{destination}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as calibration_file_handle:
            json.dump(cal, calibration_file_handle, indent=2)
            calibration_file_handle.flush()
            os.fsync(calibration_file_handle.fileno())
        os.replace(temporary_path, destination)

    print(f"\nSL calibration saved to: {cal_path}")
    print(f"Calibration history: {history_dir}")
    print(f"  threshold = {threshold_db:+.0f} dBFS  (amp {threshold_amp:.5f})")
    print(f"  task      = {task_db:+.0f} dBFS  (amp {task_amp:.5f})  [+{SL_DB:.0f} dB SL]"
          + ("  [CLIPPED]" if clipped else ""))
    print("\nReady to run oddball_paradigm_with_lsl.py")


if __name__ == "__main__":
    main()
