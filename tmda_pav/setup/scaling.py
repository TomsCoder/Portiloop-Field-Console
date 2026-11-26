# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Adaptive vertical scaling for live physiological traces."""

from __future__ import annotations

import numpy as np


def adaptive_axis_limits(
    values: np.ndarray,
    previous: tuple[float, float] | None,
    *,
    shrink_fraction: float = 0.45,
    center_fraction: float = 0.45,
    minimum_half_range: float = 1.0,
) -> tuple[float, float] | None:
    """Return a robust center/range that expands now and contracts promptly."""
    finite = np.asarray(values, dtype=float).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return previous

    low, high = np.percentile(finite, [1.0, 99.0])
    target_center = float(np.median(finite))
    target_half_range = max(
        float(high - low) * 0.7,
        float(minimum_half_range),
    )
    if previous is None:
        return target_center, target_half_range

    previous_center, previous_half_range = previous
    center = previous_center + center_fraction * (target_center - previous_center)
    if target_half_range >= previous_half_range:
        half_range = target_half_range
    else:
        half_range = previous_half_range + shrink_fraction * (
            target_half_range - previous_half_range
        )
    return float(center), float(half_range)
