# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Small entry-point adapters for independently launched experiment phases."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def run_oddball_component(component: str, task_mode: str = "active") -> None:
    """Run one phase through the shared persistent recording engine.

    The named scripts remain easy to launch, while LSL acquisition, checkpoints,
    audio routing, and rapid QC continue to have only one implementation.
    """
    engine = Path(__file__).resolve().parents[2] / "oddball_paradigm_with_lsl.py"
    original_argv = list(sys.argv)
    original_arguments = original_argv[1:]
    sys.argv = [
        str(engine),
        *original_arguments,
        "--component",
        component,
        "--task-mode",
        task_mode,
    ]
    try:
        runpy.run_path(str(engine), run_name="__main__")
    finally:
        sys.argv = original_argv
