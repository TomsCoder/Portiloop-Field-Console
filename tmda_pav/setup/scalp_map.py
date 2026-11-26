# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Sparse scalp interpolation for the live EEG monitor."""

from functools import lru_cache

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QVBoxLayout, QWidget
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

from tmda_pav.recording.band_power import DEFAULT_BANDS


@lru_cache(maxsize=1)
def standard_positions():
    from mne.channels import read_layout

    layout = read_layout("EEG1005", scale=False)
    return {name.casefold(): point / (np.pi / 2) for name, point in zip(layout.names, layout.pos[:, :2])}


def scalp_grid(points, values, x, y):
    """Leave everything outside the measured sensors' convex hull blank."""
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        return None
    try:
        return LinearNDInterpolator(points, values)(x, y)
    except QhullError:
        return None


class ScalpMap(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.names = []
        self.values = {}
        self.physical_names = set()
        self.colors = {}
        layout = QVBoxLayout(self)
        heading = QLabel("Scalp topography")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)
        controls = QFormLayout()
        self.band = QComboBox()
        self.band.setAccessibleName("Scalp map band")
        for name, (low, high) in DEFAULT_BANDS.items():
            self.band.addItem(f"{name.title()} ({low:g}-{high:g} Hz)", name)
        self.band.setCurrentIndex(self.band.findData("alpha"))
        controls.addRow("Band", self.band)
        self.component = QComboBox()
        self.component.setAccessibleName("Scalp map component")
        controls.addRow("Component", self.component)
        layout.addLayout(controls)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.figure = Figure(figsize=(3.5, 4), layout="constrained")
        grid = self.figure.add_gridspec(2, 1, height_ratios=(16, 1))
        self.axis = self.figure.add_subplot(grid[0])
        self.scale = self.figure.add_subplot(grid[1])
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(250, 250)
        layout.addWidget(self.canvas, 1)
        self.band.currentIndexChanged.connect(self.redraw)
        self.component.currentIndexChanged.connect(self.redraw)
        self.set_separate(False)

    def set_separate(self, enabled):
        self.component.blockSignals(True)
        self.component.clear()
        if enabled:
            self.component.addItem("Periodic excess", "periodic_rms_uV")
            self.component.addItem("Aperiodic", "aperiodic_rms_uV")
        else:
            self.component.addItem("Total", "rms_uV")
        self.component.setEnabled(enabled)
        self.component.blockSignals(False)
        self.values = {}
        self.redraw()

    def set_data(self, names, physical_names, values):
        self.names = list(names)
        self.physical_names = set(physical_names)
        self.values = values
        self.redraw()

    def redraw(self, *_args):
        ax = self.axis
        ax.clear()
        self.scale.clear()
        self.scale.set_visible(False)
        ax.set_axis_off()
        foreground = self.colors.get("text", "#222222")
        ax.add_patch(Circle((0, 0), 1, fill=False, ec=foreground, lw=1.1))
        ax.add_line(Line2D([-.13, 0., .13], [.99, 1.14, .99], color=foreground, lw=1.1))
        ax.set(aspect="equal", xlim=(-1.5, 1.5), ylim=(-1.38, 1.43))
        if not self.values:
            self.status.setText("Waiting for a complete 1 s window")
            self.canvas.draw_idle()
            return
        try:
            positions = standard_positions()
        except ImportError:
            self.status.setText("Scalp map requires MNE.")
            self.canvas.draw_idle()
            return
        data = self.values.get(self.component.currentData())
        if data is None:
            self.status.setText("No available band estimate")
            self.canvas.draw_idle()
            return
        band = self.band.currentIndex()
        sensors, points, readings, unknown = [], [], [], []
        for index, name in enumerate(self.names):
            if name not in self.physical_names:
                continue
            point = positions.get(name.casefold())
            if point is None:
                unknown.append(name)
                continue
            sensors.append(name)
            points.append(point)
            readings.append(data[index, band])
        points = np.asarray(points).reshape(-1, 2)
        readings = np.asarray(readings)
        extent = max(1.31, np.max(np.abs(points), initial=0.) + .08)
        ax.set(xlim=(-extent - .18, extent + .18), ylim=(-extent - .06, extent + .12))
        valid = np.isfinite(readings)
        if valid.any():
            norm = Normalize(0., max(float(readings[valid].max()), .001))
            x, y = np.meshgrid(*(np.linspace(-extent, extent, 80),) * 2)
            surface = scalp_grid(points[valid], readings[valid], x, y)
            if surface is not None:
                surface[x*x + y*y > 1.] = np.nan
                ax.pcolormesh(x, y, surface, cmap="viridis", norm=norm, shading="auto", zorder=0)
            dots = ax.scatter(*points[valid].T, c=readings[valid], cmap="viridis",
                              norm=norm, edgecolors="white", linewidths=.8, s=38, zorder=3)
            self.scale.set_visible(True)
            bar = self.figure.colorbar(dots, cax=self.scale, orientation="horizontal")
            bar.set_label("Band RMS (uV)", color=foreground, fontsize=9)
            self.scale.tick_params(labelsize=8, colors=foreground)
        for (x, y), name, available in zip(points, sensors, valid):
            if not available:
                ax.scatter(x, y, facecolors="none", edgecolors=foreground, s=28, zorder=3)
            ax.annotate(name, (x, y), xytext=(4, 4), textcoords="offset points",
                        fontsize=8, color=foreground, zorder=4,
                        bbox=dict(facecolor=self.colors.get("surface", "white"), alpha=.82, edgecolor="none", pad=.3))
        message = f"Latest 1 s | {int(valid.sum())}/{len(sensors)} mapped sensors" if sensors else "No standard electrode names found"
        if unknown:
            message += "\nUnmapped: " + ", ".join(unknown)
        self.status.setText(message)
        self.canvas.draw_idle()

    def style(self, colors):
        if self.colors != colors:
            self.colors = colors
            self.figure.set_facecolor(colors["surface"])
            self.redraw()
