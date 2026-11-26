# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Offline analysis definitions displayed by the experimenter console."""

from __future__ import annotations

from dataclasses import dataclass
import os


ANALYSIS_SCOPE_PICK = "pick"
ANALYSIS_SCOPE_SESSION = "session"
ANALYSIS_SCOPE_DATABASE = "database"
VALID_ANALYSIS_SCOPES = {
    ANALYSIS_SCOPE_PICK,
    ANALYSIS_SCOPE_SESSION,
    ANALYSIS_SCOPE_DATABASE,
}


@dataclass(frozen=True)
class AnalysisDefinition:
    """One derivative-generating command exposed in the console."""

    key: str
    label: str
    script: str
    description: str
    arguments: tuple[str, ...] = ()


ANALYSES = (
    AnalysisDefinition(
        "mmn",
        "MMN ERP and time-frequency",
        "mne_analysis.py",
        "Creates recording QC, ERPs, deviant difference waves, time-frequency "
        "figures, behavioral summaries, and aggregate MMN tables.",
    ),
    AnalysisDefinition(
        "mmn_standard_erp",
        "MMN P1-N1-P2: standards and pooled stimuli",
        "mmn_standard_erp_analysis.py",
        "Measures amplitudes, signed AUC, local peaks, and peak-to-peak values for standards and all stimuli, with within-recording permutation tests and participant-weighted group traces per stimulus condition and suffix.",
    ),
    AnalysisDefinition(
        "mmn_behavior",
        "Active MMN behavior: hit rate, RT, and d-prime",
        "mmn_behavior_analysis.py",
        "Exports hit rates, reaction times, and log-linear d-prime overall and per block, "
        "with per-deviant scores and a trial-based false-alarm audit.",
    ),
    AnalysisDefinition(
        "rest",
        "Resting-state spectral analysis",
        "mne_analysis.py",
        "Creates filtered recording QC, band-power figures and tables, and "
        "within-subject pre/post comparisons, with periodic band power and aperiodic 1/f fits.",
        ("--rest",),
    ),
    AnalysisDefinition(
        "eeg_montage", "EEG utility: montage and reference", "eeg_montage.py",
        "Inspects saved channels and reference, restores an omitted original reference electrode, "
        "and writes rereferenced FIF copies beside the source files with an audit trail.",
    ),
    AnalysisDefinition(
        "apply_audio_latency",
        "EEG utility: apply laptop audio latency",
        "update_audio_latency.py",
        "Creates corrected copies of selected FIF recordings using the saved "
        "calibration for a selected laptop. Original recordings are preserved, "
        "and every output records the previous correction and applied change.",
    ),
)


def build_analysis_command(
    analysis: AnalysisDefinition,
    *,
    python_executable: str,
    script_dir: str,
    database_dir: str,
    output_dir: str,
    scope: str,
    session_dir: str = "",
    analysis_parameters_file: str = "",
) -> list[str]:
    """Build a consistent offline-analysis command for the selected scope."""
    if scope not in VALID_ANALYSIS_SCOPES:
        raise ValueError(f"Unknown analysis scope: {scope}")
    if scope == ANALYSIS_SCOPE_SESSION and not session_dir:
        raise ValueError("A session directory is required for session analysis.")

    command = [
        python_executable,
        os.path.join(script_dir, analysis.script),
        "--database-dir",
        database_dir,
        "--output-dir",
        output_dir,
        *analysis.arguments,
        "--select",
    ]
    if scope in {ANALYSIS_SCOPE_SESSION, ANALYSIS_SCOPE_DATABASE}:
        command.append("--all")
    if scope == ANALYSIS_SCOPE_SESSION:
        command.extend(["--search-dir", session_dir])
    if analysis_parameters_file:
        if analysis.key != "mmn_standard_erp":
            raise ValueError("ERP scoring parameters do not apply to this analysis.")
        command.extend(["--analysis-parameters", analysis_parameters_file])
    return command
