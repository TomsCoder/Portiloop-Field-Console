# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Inspect FIF montage provenance and choose a new EEG reference without blocking Qt."""

from __future__ import annotations

import os

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QProgressBar,
    QPushButton, QSplitter, QStyle, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from tmda_pav.ui.theme import apply_theme
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from tmda_pav.analysis.rereference import inspect_montage, rereference_fif
from tmda_pav.recording.reference_metadata import reference_label


class Signals(QObject):
    finished = Signal(object)


class ReferenceJob(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = Signals()

    def run(self):
        try:
            result = {"result": self.function()}
        except Exception as exc:
            result = {"error": str(exc)}
        self.signals.finished.emit(result)


class EEGReferenceDialog(QDialog):
    def __init__(self, paths, parent=None):
        super().__init__(parent)
        apply_theme(self)
        self.setWindowTitle("EEG Montage And Reference")
        self.resize(1100, 800)
        self.setMinimumSize(800, 620)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.jobs = set()
        self.busy = False
        self.montage = None
        self.outputs = []
        layout = QVBoxLayout(self)
        self.files = QComboBox()
        self.files.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.files.setMinimumContentsLength(35)
        for path in paths:
            self.files.addItem(os.path.basename(path), str(path))
            self.files.setItemData(self.files.count() - 1, str(path), Qt.ItemDataRole.ToolTipRole)
        layout.addWidget(self.files)
        self.identity = QLabel()
        self.identity.setTextFormat(Qt.TextFormat.PlainText)
        self.identity.setWordWrap(True)
        layout.addWidget(self.identity)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Order", "Electrode", "Type", "Bad", "X (m)", "Y (m)", "Z (m)"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        split.addWidget(self.table)
        self.figure = Figure(figsize=(4, 4), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        split.addWidget(self.canvas)
        split.setSizes([620, 400])
        layout.addWidget(split, 1)
        self.options = QWidget()
        form = QFormLayout(self.options)
        form.setContentsMargins(0, 0, 0, 0)
        self.override = QCheckBox("Correct / specify the current reference electrode")
        self.source_reference = QLineEdit()
        self.source_reference.setPlaceholderText("For example Cz")
        self.source_reference.setToolTip("Only identify the real current reference. This is not a channel rename and cannot reconstruct an arbitrary unmeasured electrode.")
        self.confirm = QCheckBox("I confirm the current reference matches the recording's physical wiring / provenance")
        form.addRow(self.override, self.source_reference)
        form.addRow(self.confirm)
        self.mode = QComboBox()
        self.mode.addItem("Selected electrode(s), averaged", "selected")
        self.mode.addItem("Average of non-bad EEG channels", "average")
        form.addRow("New reference", self.mode)
        self.references = QListWidget()
        self.references.setMaximumHeight(110)
        form.addRow("Reference electrodes", self.references)
        layout.addWidget(self.options)
        commands = QHBoxLayout()
        self.save = QPushButton("Save New FIF Copy")
        self.save.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self.save.clicked.connect(self.save_copy)
        commands.addWidget(self.save)
        commands.addStretch()
        close = QPushButton("Close")
        close.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCloseButton))
        close.clicked.connect(self.reject)
        commands.addWidget(close)
        layout.addLayout(commands)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(8)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.files.currentIndexChanged.connect(self.load_current)
        self.override.toggled.connect(self._override_changed)
        self.source_reference.textChanged.connect(self._source_changed)
        self.confirm.toggled.connect(self.update_save)
        self.mode.currentIndexChanged.connect(self.update_save)
        self.references.itemChanged.connect(self.update_save)
        self.load_current()

    def submit(self, function, callback):
        self.busy = True
        self.files.setEnabled(False)
        self.options.setEnabled(False)
        self.save.setEnabled(False)
        self.progress.show()
        job = ReferenceJob(function)
        self.jobs.add(job)
        def finished(payload):
            self.jobs.discard(job)
            self.busy = False
            self.files.setEnabled(True)
            self.options.setEnabled(True)
            self.progress.hide()
            if "error" in payload:
                self.status.setText(payload["error"])
            else:
                callback(payload["result"])
            self.update_save()
        job.signals.finished.connect(finished)
        self.pool.start(job)

    def load_current(self, *_):
        path = self.files.currentData()
        if not path:
            return
        self.montage = None
        self.identity.setText(path)
        self.summary.clear()
        self.table.setRowCount(0)
        self.figure.clear()
        self.canvas.draw_idle()
        self.status.setText("Reading FIF header...")
        self.submit(lambda: inspect_montage(path), self.show_montage)

    def show_montage(self, montage):
        self.montage = montage
        self.identity.setText(montage["path"])
        self.summary.setText(f"Saved reference: {montage['reference']} | Saved hardware REF: {montage['hardware_reference'] or 'Unknown'}\n"
                             f"{montage['reference_source']} | {montage['sfreq']:g} Hz")
        self.table.setRowCount(len(montage["channels"]))
        for index, row in enumerate(montage["channels"]):
            values = [str(index + 1), row["name"], row["type"], "Yes" if row["bad"] else ""]
            values += [f"{value:.4f}" for value in row["position_m"]] if row["position_m"] else ["-", "-", "-"]
            for column, value in enumerate(values):
                self.table.setItem(index, column, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()
        self.source_reference.clear()
        self.override.setChecked(montage["current_reference"] is None)
        self.source_reference.setEnabled(self.override.isChecked())
        self.confirm.setChecked(False)
        self.populate_references()
        self.draw_montage()
        self.status.setText("Original files are preserved. Only EEG channels change reference; other signals and events are retained.")

    def populate_references(self):
        checked = {self.references.item(i).text() for i in range(self.references.count())
                   if self.references.item(i).checkState() == Qt.CheckState.Checked}
        self.references.blockSignals(True)
        self.references.clear()
        if self.montage:
            names = [row["name"] for row in self.montage["channels"] if row["type"] == "eeg" and not row["bad"]]
            current = ([self.source_reference.text().strip()] if self.override.isChecked() else self.montage["current_reference"])
            if isinstance(current, list) and len(current) == 1 and current[0] and current[0].casefold() not in {n.casefold() for n in names}:
                names.append(current[0])
            for name in names:
                item = QListWidgetItem(name, self.references)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if name in checked or not checked and name in {"TP9", "TP10"} else Qt.CheckState.Unchecked)
        self.references.blockSignals(False)
        self.update_save()

    def _override_changed(self, checked):
        self.source_reference.setEnabled(checked)
        self._source_changed()

    def _source_changed(self, *_):
        self.confirm.setChecked(False)
        self.populate_references()
        if self.montage:
            self.draw_montage()

    def update_save(self, *_):
        selected = any(self.references.item(i).checkState() == Qt.CheckState.Checked for i in range(self.references.count()))
        self.references.setEnabled(self.mode.currentData() == "selected")
        known = self.montage and (self.montage["current_reference"] is not None or self.override.isChecked() and bool(self.source_reference.text().strip()))
        self.save.setEnabled(bool(not self.busy and known and self.confirm.isChecked() and
                                  (self.mode.currentData() == "average" or selected)))

    def draw_montage(self):
        import mne
        self.figure.clear()
        axis = self.figure.subplots()
        layout = mne.channels.read_layout("EEG1005", scale=False)
        locations = {name.casefold(): xy[:2] for name, xy in zip(layout.names, layout.pos)}
        axis.add_patch(Circle((0, 0), 1.57, fill=False, edgecolor="#777777", linewidth=1))
        axis.plot([-.15, 0, .15], [1.57, 1.77, 1.57], color="#777777", linewidth=1)
        for row in self.montage["channels"]:
            if row["type"] != "eeg" or row["name"].casefold() not in locations:
                continue
            x, y = locations[row["name"].casefold()]
            axis.scatter(x, y, color="#177e89", s=35)
            axis.annotate(row["name"], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=9)
        refs = ([self.source_reference.text().strip()] if self.override.isChecked() else self.montage["current_reference"])
        if isinstance(refs, list):
            for name in refs:
                if name.casefold() in locations:
                    x, y = locations[name.casefold()]
                    axis.scatter(x, y, color="#bf3157", marker="*", s=130)
                    axis.annotate("REF " + name, (x, y), xytext=(4, -14), textcoords="offset points", fontsize=9)
        axis.set(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), aspect="equal", title="Standard locations (schematic)")
        axis.axis("off")
        self.canvas.draw_idle()

    def save_copy(self):
        selected = ([self.references.item(i).text() for i in range(self.references.count())
                     if self.references.item(i).checkState() == Qt.CheckState.Checked]
                    if self.mode.currentData() == "selected" else "average")
        source = self.source_reference.text().strip() if self.override.isChecked() else None
        if QMessageBox.question(self, "Save Rereferenced Copy",
                               f"New reference: {reference_label(selected)}\n"
                               f"Current reference: {source or self.montage['reference']}\n\n"
                               "Keep the original and save a new FIF beside it?",
                               QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                               QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        path = self.files.currentData()
        self.status.setText("Writing new FIF and reference audit...")
        def saved(result):
            self.outputs.append(result)
            self.status.setText("Saved: " + result["fif_path"])
            self.files.addItem(os.path.basename(result["fif_path"]), result["fif_path"])
            self.files.setItemData(self.files.count() - 1, result["fif_path"], Qt.ItemDataRole.ToolTipRole)
            self.files.setCurrentIndex(self.files.count() - 1)
        self.submit(lambda: rereference_fif(path, reference_channels=selected,
                                           source_reference=source, confirm_source_reference=bool(source)), saved)

    def reject(self):
        if self.busy:
            self.status.setText("Please wait for the current header read or file save to finish.")
            return
        super().reject()
