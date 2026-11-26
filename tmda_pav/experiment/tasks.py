# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Task definitions displayed by the experimenter console."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os


@dataclass(frozen=True)
class TaskDefinition:
    key: str
    label: str
    script: str
    process_group: str = "task"
    needs_audio: bool = False
    records_eeg: bool = False
    records_sound: bool = False
    requires_calibration: bool = False
    requires_setup_report: bool = False
    uses_audio_latency: bool = False
    supports_resume: bool = False
    requires_parameter_file: bool = False
    parameter_kind: str = ""


TASKS = (
    TaskDefinition(
        "setup", "Portiloop signal check", "portiloop_setup.py", process_group="setup"
    ),
    TaskDefinition("sl", "SL calibration", "sl_task.py", needs_audio=True),
    TaskDefinition(
        "rest",
        "Resting-state recording",
        "resting_state.py",
        needs_audio=True,
        records_eeg=True,
        records_sound=True,
        requires_calibration=True,
        requires_setup_report=True,
        supports_resume=True,
    ),
    TaskDefinition(
        "active_training",
        "Active MMN training",
        "oddball_active_training.py",
        needs_audio=True,
        requires_calibration=True,
    ),
    TaskDefinition(
        "active",
        "Active MMN",
        "oddball_active.py",
        needs_audio=True,
        records_eeg=True,
        records_sound=True,
        requires_calibration=True,
        requires_setup_report=True,
        uses_audio_latency=True,
        supports_resume=True,
    ),
    TaskDefinition(
        "passive",
        "Passive MMN",
        "oddball_passive.py",
        needs_audio=True,
        records_eeg=True,
        records_sound=True,
        requires_calibration=True,
        requires_setup_report=True,
        uses_audio_latency=True,
        supports_resume=True,
    ),
    TaskDefinition(
        "audio_latency",
        "Computer audio latency calibration",
        "audio_latency_task.py",
        needs_audio=True,
        records_eeg=True,
        supports_resume=True,
    ),
)


TASKS = tuple(replace(task, parameter_kind=task.key) if not task.parameter_kind and task.process_group != "setup" else task for task in TASKS)
TASKS_BY_LABEL = {task.label: task for task in TASKS}


def build_task_command(
    task: TaskDefinition,
    *,
    python_executable: str,
    script_dir: str,
    database_dir: str,
    environment_id: str,
    subject_id: str,
    session_id: str,
    suffix: str = "",
    laptop_id: str = "",
    microphone: str = "",
    audio_device: str = "",
    audio_library: str = "",
    audio_gain_pct: float = 50.0,
    parameter_file: str = "",
    resume: bool = True,
) -> list[str]:
    """Build the consistent identity/audio command used by every task."""
    command = [
        python_executable,
        os.path.join(script_dir, task.script),
        "--database-dir",
        database_dir,
        "--environment-id",
        environment_id,
        "--subject-id",
        subject_id,
        "--session-id",
        session_id,
    ]
    if suffix:
        command.extend(["--suffix", suffix])
    if laptop_id:
        command.extend(["--laptop-id", laptop_id])
    if task.records_sound and microphone:
        command.extend(["--microphone", microphone])
    if task.needs_audio and audio_device:
        command.extend(["--audio-device", audio_device])
        if audio_library:
            command.extend(["--audio-library", audio_library])
        command.extend(["--audio-volume-pct", f"{float(audio_gain_pct):g}"])
    if task.requires_parameter_file:
        if not parameter_file:
            raise ValueError(f"{task.label} requires a parameter file.")
    if parameter_file:
        command.extend(["--parameter-file", parameter_file])
    if task.supports_resume:
        command.append("--resume" if resume else "--no-resume")
    return command
