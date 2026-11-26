# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Plot windowed band estimates without filling gaps in measured data."""

from __future__ import annotations

import math

import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from tmda_pav.analysis.oscillations import BAND_COLORS


def window_lines(starts, ends, values, *, break_before=None):
    """Join adjacent estimates at their centers, breaking at missing windows.

    Each continuous run extends to its outer window edges. NaNs separate runs,
    so the filled areas cannot bridge rejected windows or acquisition breaks.
    """
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    values = np.asarray(values, dtype=float)
    if not len(starts):
        return starts.copy(), values.copy()
    centers = (starts + ends) / 2
    finite = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    valid = finite & np.isfinite(starts) & np.isfinite(ends) & (ends >= starts)
    breaks = np.zeros(len(starts), dtype=bool) if break_before is None else np.asarray(break_before, dtype=bool)
    joined = valid[:-1] & valid[1:] & ~breaks[1:]
    joined &= (starts[1:] <= ends[:-1] + 1e-9) & (centers[1:] > centers[:-1])
    first = np.flatnonzero(valid & ~np.r_[False, joined])
    last = np.flatnonzero(valid & ~np.r_[joined, False])
    times, measurements = [], []
    for begin, finish in zip(first, last):
        times.append(np.r_[starts[begin], centers[begin:finish + 1], ends[finish], np.nan])
        measurements.append(np.concatenate([
            values[begin:begin + 1], values[begin:finish + 1], values[finish:finish + 1],
            np.full((1, *values.shape[1:]), np.nan),
        ]))
    if not times:
        return np.empty(0), values[:0].copy()
    return np.concatenate(times), np.concatenate(measurements)


def plot_band_areas(axis, starts, ends, values, bands, *, break_before=None):
    """Stack RMS band amplitudes; unavailable bands are explicitly omitted.

    Stack height is the sum of band RMS values, not the broadband EEG RMS.
    If an otherwise available band is missing in a window, leave a gap in the
    entire stack so unknown amplitudes cannot look like measured zeros.
    """
    values = np.asarray(values, dtype=float).reshape(len(starts), len(bands))
    available = np.any(np.isfinite(values), axis=0)
    if not np.any(available):
        axis.text(.5, .5, "No usable band values", transform=axis.transAxes, ha="center")
        return []
    selected = values[:, available].copy()
    valid = np.all(np.isfinite(selected) & (selected >= 0), axis=1)
    selected[~valid] = np.nan
    x, y = window_lines(starts, ends, selected, break_before=break_before)
    definitions = [(name, limits) for present, (name, limits) in zip(available, bands.items()) if present]
    colors = [BAND_COLORS.get(name, "#808080") for name, _ in definitions]
    areas = axis.stackplot(
        x, y.T, colors=colors,
        labels=[f"{name.title()} {low:g}-{high:g} Hz" for name, (low, high) in definitions],
        linewidth=0, alpha=.8,
    )
    cumulative = np.cumsum(y, axis=1)
    for index, color in enumerate(colors):
        axis.plot(x, cumulative[:, index], color=color, linewidth=.9)
    unavailable = [name.title() for present, name in zip(available, bands) if not present]
    if unavailable:
        axis.text(.01, .96, "Unavailable: " + ", ".join(unavailable),
                  transform=axis.transAxes, va="top", fontsize=8)
    return areas


def plot_power_ratio(axis, starts, ends, ratios):
    """Use reciprocal log limits about unity (0.5 and 2 are equally distant)."""
    ratios = np.asarray(ratios, dtype=float)
    positive = np.isfinite(ratios) & (ratios > 0)
    values = np.where(positive, ratios, np.nan)
    x, y = window_lines(starts, ends, values)
    axis.plot(x, y, color="#505050", linewidth=1.3)
    axis.axhline(1, color="#a04b39", linestyle="--", linewidth=1, label="Equal power (1)")
    axis.set_yscale("log", base=2)
    extent = max(1, math.ceil(float(np.max(np.abs(np.log2(ratios[positive])))))) if positive.any() else 1
    extent = min(extent, 1022)
    tick_step = max(1, math.ceil(extent / 4))
    exponents = np.arange(-(extent // tick_step), extent // tick_step + 1) * tick_step
    axis.yaxis.set_major_locator(FixedLocator(np.exp2(exponents.astype(float))))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_ylim(2. ** -extent, 2. ** extent)
    zero = np.isfinite(ratios) & (ratios == 0)
    if zero.any():
        axis.scatter((np.asarray(starts)[zero] + np.asarray(ends)[zero]) / 2,
                     np.full(zero.sum(), axis.get_ylim()[0]), marker="v", s=16,
                     color="#505050", clip_on=False, zorder=3)
        axis.text(.01, .03, "Zero ratios: triangles at lower edge", transform=axis.transAxes, fontsize=8)
    axis.set_ylabel("Power ratio (unitless; log scale)")
    axis.legend(fontsize=8, loc="upper right")
