# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Live one-second band amplitudes from the setup window's existing stream."""

from collections import deque
from textwrap import fill

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QScrollArea, QSplitter, QVBoxLayout, QWidget

from tmda_pav.recording.band_power import BAND_COLORS, DEFAULT_BANDS
from tmda_pav.setup.scalp_map import ScalpMap


def mean_band_amplitudes(values):
    """Average channel RMS values, leaving a gap when none are valid."""
    values = np.asarray(values)
    valid = np.isfinite(values)
    counts = valid.sum(axis=1)
    sums = np.where(valid, values, 0.).sum(axis=1)
    return np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)


class OscillationPanel(QWidget):
    HISTORY_SECONDS = 60

    def __init__(self, parent=None):
        super().__init__(parent)
        self.history = deque(maxlen=self.HISTORY_SECONDS + 1)
        self.names = []
        self.physical_names = []
        self.separate = False
        self.colors = None
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Electrode"))
        self.channel = QComboBox()
        self.channel.setAccessibleName("Oscillation electrode")
        self.channel.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.channel.setMinimumContentsLength(18)
        self.channel.setMinimumWidth(175)
        self.channel.addItem("All electrodes", None)
        controls.addWidget(self.channel)
        controls.addStretch(1)
        controls.addWidget(QLabel("1 s windows"))
        layout.addLayout(controls)
        self.status = QLabel("Waiting for EEG")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.figure = Figure(figsize=(8, 4), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.canvas)
        self.topography = ScalpMap()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(scroll)
        splitter.addWidget(self.topography)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([520, 340])
        layout.addWidget(splitter, 1)
        self.channel.currentIndexChanged.connect(self.rebuild)
        self.rebuild()

    def set_separate(self, enabled):
        self.separate = enabled
        self.history.clear()
        self.status.setText("Waiting for a complete 1 s window")
        self.topography.set_separate(enabled)
        self.rebuild()

    def rebuild(self, *_args):
        index = self.channel.currentData()
        components = (("periodic_rms_uV", "Periodic excess"), ("aperiodic_rms_uV", "Aperiodic")) if self.separate else (("rms_uV", "Total"),)
        panels = [(index, key, label) for key, label in components]
        rows = len(panels)
        self.figure.clear()
        axes = self.figure.subplots(rows, 1, squeeze=False)
        self.panels = []
        self.canvas.setMinimumHeight(max(290, rows * 210))
        for axis, (i, key, label) in zip(axes.flat, panels):
            title = self.names[i] if i is not None else "Average of visible EEG electrodes"
            title = fill(title, width=24)
            axis.set(title=f"{title}\n{label}" if self.separate else title,
                     xlim=(-self.HISTORY_SECONDS, 0), xlabel="Seconds before latest window",
                     ylabel="RMS (uV)", ylim=(0, 1))
            axis.title.set_fontsize(10)
            axis.grid(alpha=.2)
            lines = [axis.plot([], [], marker=".", markersize=3, lw=1.2,
                               color=BAND_COLORS[band], label=f"{band.title()} {low:g}-{high:g} Hz")[0]
                     for band, (low, high) in DEFAULT_BANDS.items()]
            self.panels.append((axis, i, key, lines))
        for axis in list(axes.flat)[len(panels):]:
            axis.set_visible(False)
        self.lines = self.panels[0][3]
        self.legend = self.figure.legend(handles=self.lines, loc="outside upper center", ncol=3,
                                         fontsize=8, frameon=False)
        if self.colors:
            self.style(self.colors)
        self.redraw()

    def reset(self, message="Waiting for a complete 1 s window"):
        self.history.clear()
        self.status.setText(message)
        self.topography.set_data(self.names, self.physical_names, {})
        self.redraw()

    def set_electrodes(self, names, physical_names=None):
        physical_names = list(names if physical_names is None else physical_names)
        if names != self.names or physical_names != self.physical_names:
            previous = self.channel.currentText() if self.channel.currentData() is not None else None
            self.names = list(names)
            self.physical_names = physical_names
            self.history.clear()
            self.channel.blockSignals(True)
            self.channel.clear()
            self.channel.addItem("All electrodes", None)
            for index, name in enumerate(names):
                self.channel.addItem(name, index)
            if previous in names:
                self.channel.setCurrentIndex(names.index(previous) + 1)
            self.channel.blockSignals(False)
            self.topography.set_data(self.names, self.physical_names, {})
            self.rebuild()

    def append(self, names, result, physical_names=None):
        self.set_electrodes(names, physical_names)
        if not names:
            self.reset("No visible EEG electrodes")
            return
        end = result["window_end_lsl"]
        empty = np.full((len(names), len(DEFAULT_BANDS)), np.nan)
        if self.history:
            previous = self.history[-1][0]
            if end <= previous:
                return
            for missing in range(max(int(previous) + 1, int(end) - self.HISTORY_SECONDS), int(end)):
                self.history.append((missing, {}))
        keys = ("rms_uV", "periodic_rms_uV", "aperiodic_rms_uV")
        self.history.append((end, {key: np.asarray(result.get(key, empty)) for key in keys}))
        self.topography.set_data(self.names, self.physical_names, self.history[-1][1])
        reason = result["reason"]
        notch = result.get("notch_hz", 0)
        basis = f"{notch:g} Hz notch" if notch else "No notch"
        self.status.setText(reason or f"{result['sfreq_hz']:.1f} Hz sampling | {basis}")
        self.redraw()

    def redraw(self, *_args):
        for axis, index, key, lines in self.panels:
            for line in lines:
                line.set_data([], [])
            axis.set_ylim(0, 1)
            if not self.history:
                continue
            ends, values = zip(*self.history)
            x = np.asarray(ends) - ends[-1]
            empty = np.full((len(self.names), len(DEFAULT_BANDS)), np.nan)
            traces = np.stack([item.get(key, empty) for item in values])
            if index is None:
                physical = [i for i, name in enumerate(self.names) if name in self.physical_names]
                series = mean_band_amplitudes(traces[:, physical, :])
            else:
                series = traces[:, index, :]
            for line, y in zip(lines, series.T):
                line.set_data(x, y)
            finite = series[(x >= -self.HISTORY_SECONDS) & np.isfinite(series).any(axis=1)]
            if finite.size:
                axis.set_ylim(0, max(.1, float(np.nanmax(finite)) * 1.12))
        self.canvas.draw_idle()

    def style(self, colors):
        self.colors = colors
        self.topography.style(colors)
        self.figure.set_facecolor(colors["surface"])
        for axis, *_ in self.panels:
            axis.set_facecolor(colors["surface"])
            axis.tick_params(colors=colors["label"])
            axis.xaxis.label.set_color(colors["label"])
            axis.yaxis.label.set_color(colors["label"])
            axis.title.set_color(colors["text"])
            for spine in axis.spines.values():
                spine.set_color(colors["border"])
        for label in self.legend.get_texts():
            label.set_color(colors["text"])
        self.canvas.draw_idle()
