# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Reusable PySide6 recording table with cancellable background discovery."""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, QRunnable, QSortFilterProxyModel, QThreadPool, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QFileDialog,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QProgressBar, QPushButton, QTableView, QVBoxLayout, QWidget,
)
from tmda_pav.ui.theme import apply_theme

from tmda_pav.analysis.recordings import COLUMNS, discover_recordings, natural_text_key, source_for


LABELS = ("Use", "Environment ID", "Subject ID", "Session ID", "Suffix", "Run", "Task", "Mode", "File type", "Date", "File", "Status", "Event timing", "Applied delay", "Laptop", "EEG reference")


@dataclass(frozen=True)
class RecordingSelection:
    paths: tuple[str, ...] = ()
    grand_average: bool = False
    database_dir: str = ""
    rest_suffix_pair: tuple[str, str] | None = None


class RecordingTableModel(QAbstractTableModel):
    checked_changed = Signal()

    def __init__(self, rows=(), parent=None):
        super().__init__(parent)
        self.rows = list(rows)
        self.checked = set()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return len(LABELS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return LABELS[section]
        if role == Qt.ItemDataRole.ToolTipRole and orientation == Qt.Orientation.Horizontal and section == COLUMNS.index("event_timing") + 1:
            return "Unknown latency metadata does not prove events were uncorrected."
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = self.rows[index.row()]
        if role == Qt.ItemDataRole.UserRole:
            return row
        if role == Qt.ItemDataRole.CheckStateRole and index.column() == 0:
            return Qt.CheckState.Checked if row["path"] in self.checked else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.DisplayRole and index.column():
            return str(row.get(COLUMNS[index.column() - 1], ""))
        if role == Qt.ItemDataRole.ToolTipRole:
            reference = ("\nReference: " + row.get("reference_source", "Unknown") +
                         "\nHardware REF: " + row.get("hardware_reference", "Unknown")) if index.column() == COLUMNS.index("reference") + 1 else ""
            return row["path"] + ("\n" + row["issue"] if row.get("issue") else "") + reference
        return None

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if index.column() == 0 and self.rows[index.row()].get("eligible", True):
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.CheckStateRole or index.column() or not index.isValid():
            return False
        row = self.rows[index.row()]
        if not row.get("eligible", True):
            return False
        if value in (Qt.CheckState.Checked, Qt.CheckState.Checked.value):
            self.checked.add(row["path"])
        else:
            self.checked.discard(row["path"])
        self.dataChanged.emit(index, index, [Qt.ItemDataRole.CheckStateRole])
        self.checked_changed.emit()
        return True

    def set_checked(self, paths):
        eligible = {row["path"] for row in self.rows if row.get("eligible", True)}
        self.checked = set(paths) & eligible
        if self.rows:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.rows) - 1, 0), [Qt.ItemDataRole.CheckStateRole])
        self.checked_changed.emit()

    def append_rows(self, rows):
        if rows:
            self.beginInsertRows(QModelIndex(), len(self.rows), len(self.rows) + len(rows) - 1)
            self.rows.extend(rows)
            self.endInsertRows()

    def clear(self):
        self.beginResetModel()
        self.rows = []
        self.checked = set()
        self.endResetModel()
        self.checked_changed.emit()


class RecordingFilter(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.query = ""
        self.criteria = {}
        self.setDynamicSortFilter(True)

    def filterAcceptsRow(self, source_row, parent):
        row = self.sourceModel().rows[source_row]
        if any(value and str(row.get(key, "")) != ("" if value == "__empty__" else value) for key, value in self.criteria.items()):
            return False
        searchable = " ".join(str(row.get(key, "")) for key in (*COLUMNS, "path", "issue")).casefold()
        return all(token in searchable for token in self.query.casefold().split())

    def lessThan(self, left, right):
        first, second = self.sourceModel().rows[left.row()], self.sourceModel().rows[right.row()]
        column = left.column()
        key = COLUMNS[column - 1] if column else "environment"
        if key == "delay":
            a, b = first.get("delay_ms"), second.get("delay_ms")
            if a is None or b is None:
                if a is None and b is None:
                    return first["path"] < second["path"]
                return (a is None) == (self.sortOrder() == Qt.SortOrder.DescendingOrder)
            return a < b
        a, b = natural_text_key(first.get(key)), natural_text_key(second.get(key))
        if a != b:
            return a < b
        return tuple(natural_text_key(first.get(k)) for k in ("environment", "subject", "session", "run", "recording")) < tuple(natural_text_key(second.get(k)) for k in ("environment", "subject", "session", "run", "recording"))


class ScanSignals(QObject):
    batch = Signal(int, object)
    done = Signal(int, str)


class RecordingScan(QRunnable):
    def __init__(self, generation, analysis_key, database_dir, search_dir, cancelled):
        super().__init__()
        self.signals = ScanSignals()
        self.generation = generation
        self.arguments = analysis_key, database_dir, search_dir
        self.cancelled = cancelled

    def run(self):
        error = ""
        try:
            key, database, search = self.arguments
            discover_recordings(key, database, search_dir=search, cancelled=self.cancelled,
                                on_batch=lambda batch: self.signals.batch.emit(self.generation, batch))
        except Exception as exc:
            error = str(exc)
        self.signals.done.emit(self.generation, error)


class RecordingSelector(QDialog):
    """One selection UI for EEG, behavioral CSVs, and latency correction."""

    def __init__(self, analysis_key, database_dir, *, search_dir=None, initial_paths=(),
                 allow_grand_average=False, rest_suffix_pair=("pre", "post"), parent=None, auto_scan=True):
        super().__init__(parent)
        apply_theme(self)
        self.analysis_key = analysis_key
        self.database_dir = os.path.abspath(os.path.expanduser(database_dir))
        self.search_dir = os.path.abspath(os.path.expanduser(search_dir or database_dir))
        self.initial_paths = set(map(os.path.abspath, initial_paths))
        self.allow_grand_average = allow_grand_average
        self.initial_rest_suffix_pair = rest_suffix_pair
        self.selection = RecordingSelection()
        self.generation = 0
        self.workers = {}
        self.cancelled = threading.Event()
        self.scanning = False
        self.setWindowTitle(source_for(analysis_key).title)
        self.resize(1400, 720)
        self.setMinimumSize(850, 430)
        layout = QVBoxLayout(self)
        paths = QHBoxLayout()
        paths.addWidget(QLabel("Data folder"))
        self.database_label = QLineEdit(self.database_dir)
        self.database_label.setReadOnly(True)
        paths.addWidget(self.database_label, 1)
        browse = QPushButton("Choose folder...")
        browse.clicked.connect(self.choose_database)
        paths.addWidget(browse)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        paths.addWidget(refresh)
        layout.addLayout(paths)
        scope = QHBoxLayout()
        self.scope_label = QLabel(self.search_dir)
        self.scope_label.setWordWrap(True)
        scope.addWidget(QLabel("Search folder"))
        scope.addWidget(self.scope_label, 1)
        self.all_data_button = QPushButton("All Data")
        self.all_data_button.clicked.connect(self.search_all_data)
        scope.addWidget(self.all_data_button)
        layout.addLayout(scope)
        filters = QGridLayout()
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        filters.addWidget(QLabel("Search"), 0, 0)
        filters.addWidget(self.search, 0, 1, 1, 5)
        self.filters = {}
        for index, (key, label) in enumerate((("environment", "Environment ID"), ("subject", "Subject ID"), ("session", "Session ID"), ("suffix", "Suffix"), ("mode", "Mode"), ("event_timing", "Event timing"), ("reference", "EEG reference"))):
            combo = QComboBox()
            combo.addItem("All", "")
            combo.setMinimumContentsLength(8)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.filters[key] = combo
            row, column = 1 + index // 3, 2 * (index % 3)
            filters.addWidget(QLabel(label), row, column)
            filters.addWidget(combo, row, column + 1)
            combo.currentIndexChanged.connect(self.apply_filters)
        self.search.textChanged.connect(self.apply_filters)
        layout.addLayout(filters)
        self.model = RecordingTableModel(parent=self)
        self.proxy = RecordingFilter(self)
        self.proxy.setSourceModel(self.model)
        self.model.checked_changed.connect(self.update_counts)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.sortByColumn(1, Qt.SortOrder.AscendingOrder)
        self.table.doubleClicked.connect(self.toggle_row)
        for column, width in enumerate((45, 115, 95, 95, 80, 75, 70, 85, 70, 100, 250, 110, 170, 100, 90, 155)):
            self.table.setColumnWidth(column, width)
        layout.addWidget(self.table, 1)
        self.progress = QProgressBar()
        self.progress.setMaximumHeight(10)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.count_label = QLabel()
        self.count_label.setWordWrap(True)
        layout.addWidget(self.count_label)
        self.grand_average = QCheckBox("Create MMN grand average and matched pre/post CI95 plots")
        self.grand_average.setVisible(allow_grand_average)
        layout.addWidget(self.grand_average)
        self.rest_comparison_row = QWidget()
        rest_options = QHBoxLayout(self.rest_comparison_row)
        rest_options.setContentsMargins(0, 0, 0, 0)
        self.compare_rest = QCheckBox("Compare resting suffixes")
        self.compare_rest.setChecked(rest_suffix_pair is not None)
        self.compare_rest.setEnabled(False)
        self.rest_reference = QComboBox()
        self.rest_comparison = QComboBox()
        for combo in (self.rest_reference, self.rest_comparison):
            combo.setMinimumContentsLength(10)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        rest_options.addWidget(self.compare_rest)
        rest_options.addWidget(QLabel("Reference"))
        rest_options.addWidget(self.rest_reference, 1)
        rest_options.addWidget(QLabel("Comparison"))
        rest_options.addWidget(self.rest_comparison, 1)
        self.rest_comparison_row.setVisible(analysis_key == "rest")
        layout.addWidget(self.rest_comparison_row)
        self.compare_rest.toggled.connect(self.update_counts)
        self.rest_reference.currentIndexChanged.connect(self.update_counts)
        self.rest_comparison.currentIndexChanged.connect(self.update_counts)
        commands = QHBoxLayout()
        select_visible = QPushButton("Select visible")
        select_visible.clicked.connect(self.select_visible)
        clear = QPushButton("Clear selection")
        clear.clicked.connect(lambda: self.model.set_checked(()))
        reset = QPushButton("Clear filters")
        reset.clicked.connect(self.clear_filters)
        for button in (select_visible, clear, reset):
            commands.addWidget(button)
        commands.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        commands.addWidget(cancel)
        self.analyze_button = QPushButton("Use recordings" if analysis_key in {"apply_audio_latency", "eeg_montage"} else "Analyze")
        self.analyze_button.clicked.connect(self.accept_selection)
        self.analyze_button.setDefault(True)
        commands.addWidget(self.analyze_button)
        layout.addLayout(commands)
        self.update_counts()
        if auto_scan:
            self.refresh()

    def refresh(self):
        self.cancelled.set()
        self.cancelled = threading.Event()
        if self.generation:
            self.initial_paths = set(self.model.checked)
        self.generation += 1
        self.model.clear()
        self.scanning = True
        self.progress.setRange(0, 0)
        self.progress.show()
        self.scope_label.setText(self.search_dir)
        self.database_label.setText(self.database_dir)
        worker = RecordingScan(self.generation, self.analysis_key, self.database_dir, self.search_dir, self.cancelled)
        self.workers[self.generation] = worker
        worker.signals.batch.connect(self.receive_batch)
        worker.signals.done.connect(self.scan_finished)
        self.update_counts()
        QThreadPool.globalInstance().start(worker)

    @Slot(int, object)
    def receive_batch(self, generation, rows):
        if generation == self.generation and not self.cancelled.is_set():
            self.model.append_rows(rows)
            self.model.set_checked(self.model.checked | self.initial_paths)
            self.update_counts()

    @Slot(int, str)
    def scan_finished(self, generation, error):
        self.workers.pop(generation, None)
        if generation != self.generation or self.cancelled.is_set():
            return
        self.scanning = False
        self.progress.hide()
        self.initial_paths = set(self.model.checked)
        self.populate_filters()
        self.update_counts()
        if error:
            self.count_label.setText("Could not scan Data: " + error)
            self.analyze_button.setEnabled(False)

    def populate_filters(self):
        for key, combo in self.filters.items():
            current = combo.currentData()
            values = sorted({str(row.get(key, "")) for row in self.model.rows}, key=natural_text_key)
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("All", "")
            for value in values:
                combo.addItem(value or "(none)", value or "__empty__")
            index = combo.findData(current)
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)
        self.populate_rest_suffixes()
        self.apply_filters()

    def populate_rest_suffixes(self):
        if self.analysis_key != "rest":
            return
        values = sorted({str(row.get("suffix") or "") for row in self.model.rows
                         if row.get("eligible", True)}, key=natural_text_key)
        preferred = self.initial_rest_suffix_pair or ("pre", "post")
        for index, combo in enumerate((self.rest_reference, self.rest_comparison)):
            current = combo.currentData() if combo.count() >= 3 else preferred[index]
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("Choose suffix", None)
            for value in values:
                combo.addItem(value or "(no suffix)", value)
            desired = combo.findData(current)
            combo.setCurrentIndex(max(0, desired))
            combo.blockSignals(False)
        self.compare_rest.setEnabled(len(values) >= 2)

    def selected_rest_suffix_pair(self):
        if self.analysis_key != "rest" or not self.compare_rest.isEnabled() or not self.compare_rest.isChecked():
            return None
        return self.rest_reference.currentData(), self.rest_comparison.currentData()

    def apply_filters(self, *_):
        self.proxy.query = self.search.text()
        self.proxy.criteria = {key: str(combo.currentData() or "") for key, combo in self.filters.items()}
        self.proxy.invalidate()
        self.update_counts()

    def clear_filters(self):
        self.search.clear()
        for combo in self.filters.values():
            combo.setCurrentIndex(0)
        self.apply_filters()

    def visible_paths(self):
        return {self.proxy.index(index, 0).data(Qt.ItemDataRole.UserRole)["path"] for index in range(self.proxy.rowCount())}

    def select_visible(self):
        self.model.set_checked(self.model.checked | self.visible_paths())

    def toggle_row(self, index):
        source = self.proxy.mapToSource(index).siblingAtColumn(0)
        path = self.model.rows[source.row()]["path"]
        self.model.setData(source, Qt.CheckState.Unchecked if path in self.model.checked else Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)

    def update_counts(self, *_):
        visible = self.visible_paths()
        hidden = len(self.model.checked - visible)
        self.count_label.setText(("Scanning Data... | " if self.scanning else "") +
                                 f"{len(visible)} of {len(self.model.rows)} files | {len(self.model.checked)} selected ({hidden} hidden)")
        pair = self.selected_rest_suffix_pair()
        valid_pair = pair is None or (None not in pair and pair[0] != pair[1])
        if not valid_pair:
            self.count_label.setText(self.count_label.text() + " | Choose two different comparison suffixes")
        for combo in (self.rest_reference, self.rest_comparison):
            combo.setEnabled(self.compare_rest.isEnabled() and self.compare_rest.isChecked() and not self.scanning)
        self.analyze_button.setEnabled(bool(self.model.checked) and not self.scanning and valid_pair)

    def choose_database(self):
        path = QFileDialog.getExistingDirectory(self, "Choose Data folder", self.database_dir)
        if path:
            self.database_dir = self.search_dir = path
            self.initial_paths.clear()
            self.model.set_checked(())
            self.clear_filters()
            self.refresh()

    def search_all_data(self):
        self.search_dir = self.database_dir
        self.refresh()

    def accept_selection(self):
        pair = self.selected_rest_suffix_pair()
        if not self.scanning and self.model.checked and (pair is None or (None not in pair and pair[0] != pair[1])):
            self.selection = RecordingSelection(tuple(row["path"] for row in self.model.rows if row["path"] in self.model.checked),
                                                 self.allow_grand_average and self.grand_average.isChecked(), self.database_dir, pair)
            self.accept()

    def done(self, result):
        self.cancelled.set()
        super().done(result)


_APPLICATION = None


def select_recordings(analysis_key, database_dir, *, search_dir=None, initial_paths=(),
                      allow_grand_average=False, rest_suffix_pair=("pre", "post"), parent=None):
    """Open the shared selector; cancellation never falls back to automatic analysis."""
    global _APPLICATION
    _APPLICATION = QApplication.instance() or QApplication([])
    dialog = RecordingSelector(analysis_key, database_dir, search_dir=search_dir,
                               initial_paths=initial_paths, allow_grand_average=allow_grand_average,
                               rest_suffix_pair=rest_suffix_pair, parent=parent)
    try:
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.selection
        return RecordingSelection()
    finally:
        dialog.deleteLater()
