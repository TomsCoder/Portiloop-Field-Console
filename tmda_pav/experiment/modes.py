# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Define which phases and response rules each task entry point enables."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OddballMode:
    """Resolved runtime behavior for one independently launched component."""

    component: str
    task_mode: str
    run_rest: bool
    run_training: bool
    run_oddball: bool
    response_enabled: bool
    break_interval_sec: float


def resolve_oddball_mode(
    component: str,
    task_mode: str,
    *,
    demo_only: bool = False,
    active_break_interval_sec: float = 180.0,
) -> OddballMode:
    """Translate command-line choices into explicit phase and break behavior."""
    if demo_only:
        component = "training"
    if component not in {"full", "rest", "training", "task"}:
        raise ValueError(f"Unknown oddball component: {component}")
    if task_mode not in {"active", "passive"}:
        raise ValueError(f"Unknown oddball task mode: {task_mode}")
    run_oddball = component in {"full", "task"}
    return OddballMode(
        component=component,
        task_mode=task_mode,
        run_rest=component in {"full", "rest"},
        run_training=component in {"full", "training"} and task_mode == "active",
        run_oddball=run_oddball,
        response_enabled=run_oddball and task_mode == "active",
        break_interval_sec=(
            300.0 if task_mode == "passive" else float(active_break_interval_sec)
        ),
    )

