# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Task parameter forms and common editor dispatch for console/sequence steps."""

from __future__ import annotations

from copy import deepcopy
import os

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
    QSpinBox, QVBoxLayout, QWidget,
)
from tmda_pav.ui.theme import apply_theme

from tmda_pav.config.task_protocols import (
    FIELDS, MMN_KEYS, default_task_protocol, load_task_protocol,
    save_task_protocol, validate_task_protocol,
)


def create_protocol_editor(task_key, *, initial_path="", initial_protocol=None,
                           default_directory="", in_memory=False, parent=None):
    return TaskProtocolEditor(task_key, initial_path=initial_path, initial_protocol=initial_protocol,
                              default_directory=default_directory, in_memory=in_memory, parent=parent)


def edit_protocol_parameters(task_key, protocol, *, parent=None, directory=""):
    """Edit a private snapshot; accepting does not overwrite its source preset."""
    editor = create_protocol_editor(task_key, initial_protocol=deepcopy(protocol), in_memory=True,
                                    default_directory=directory, parent=parent)
    while editor.exec() == QDialog.DialogCode.Accepted:
        try:
            return validate_task_protocol(task_key, editor.protocol())
        except (ValueError, TypeError) as exc:
            QMessageBox.warning(editor, "Invalid parameters", str(exc))
    return None


class TaskProtocolEditor(QDialog):
    def __init__(self, task_key, *, initial_path="", initial_protocol=None,
                 default_directory="", in_memory=False, parent=None):
        super().__init__(parent)
        apply_theme(self)
        self.task_key = task_key
        self.saved_path = initial_path
        self.default_directory = default_directory or os.getcwd()
        self.in_memory = in_memory
        self.fields = {}
        self.setWindowTitle(task_key.replace("_", " ").title() + " Parameters")
        self.resize(740, 680)
        self.payload = load_task_protocol(task_key, initial_path) if initial_path else default_task_protocol(task_key)
        if initial_protocol is not None:
            self.payload = validate_task_protocol(task_key, initial_protocol)
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        open_button = QPushButton("Open...")
        open_button.clicked.connect(self._open)
        toolbar.addWidget(open_button)
        if not in_memory:
            save_button, save_as = QPushButton("Save"), QPushButton("Save as...")
            save_button.clicked.connect(self._save)
            save_as.clicked.connect(lambda: self._save(save_as=True))
            toolbar.addWidget(save_button)
            toolbar.addWidget(save_as)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        scroll.setWidget(content)
        form = QFormLayout(content)
        self.name_edit = QLineEdit()
        form.addRow("Preset name", self.name_edit)
        for field in FIELDS[task_key]:
            if field.kind in {"int", "float"}:
                widget = QSpinBox() if field.kind == "int" else QDoubleSpinBox()
                if field.kind == "float":
                    widget.setDecimals(6 if field.minimum and field.minimum < .001 else 3)
                widget.setRange(field.minimum, field.maximum) if field.kind == "float" else widget.setRange(int(field.minimum), int(field.maximum))
                widget.setKeyboardTracking(False)
            elif field.kind == "choice":
                widget = QComboBox()
                widget.addItems(field.choices)
            else:
                widget = QLineEdit()
                if field.kind == "seed":
                    widget.setPlaceholderText("Random")
            self.fields[field.key] = widget
            if field.help:
                widget.setToolTip(field.help)
            if field.kind == "file":
                row = QHBoxLayout()
                row.addWidget(widget, 1)
                button = QPushButton("Choose...")
                button.clicked.connect(lambda _=False, target=widget: self._choose_wav(target))
                row.addWidget(button)
                form.addRow(field.label, row)
            else:
                form.addRow(field.label, widget)
        if task_key in MMN_KEYS:
            button = QPushButton("MMN timing, stimulus and deviants...")
            button.clicked.connect(self._edit_mmn)
            form.addRow(button)
        layout.addWidget(scroll, 1)
        self.path_label = QLabel()
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Use parameters" if in_memory else "Close")
        buttons.accepted.connect(self._accept_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.set_protocol(self.payload)

    def protocol(self):
        payload = deepcopy(self.payload)
        payload["name"] = self.name_edit.text().strip()
        for definition in FIELDS[self.task_key]:
            field = self.fields[definition.key]
            if definition.kind in {"int", "float"}:
                value = field.value()
            elif definition.kind == "choice":
                value = field.currentText()
            else:
                value = field.text().strip()
            payload["parameters"][definition.key] = value
        return validate_task_protocol(self.task_key, payload,
                                      source_dir=os.path.dirname(self.saved_path) if self.saved_path else self.default_directory)

    def set_protocol(self, payload):
        self.payload = validate_task_protocol(self.task_key, payload)
        self.name_edit.setText(self.payload["name"])
        for definition in FIELDS[self.task_key]:
            widget, value = self.fields[definition.key], self.payload["parameters"][definition.key]
            if definition.kind in {"int", "float"}:
                widget.setValue(value)
            elif definition.kind == "choice":
                widget.setCurrentText(value)
            else:
                widget.setText("" if value is None else str(value))
        self.path_label.setText(self.saved_path or "Unsaved parameters")

    def _choose_wav(self, field):
        path, _ = QFileDialog.getOpenFileName(self, "Choose audio stimulus", self.default_directory, "WAV (*.wav)")
        if path:
            field.setText(path)

    def _edit_mmn(self):
        from .multifeature_editor import MultiFeatureProtocolEditor
        editor = MultiFeatureProtocolEditor(initial_protocol=deepcopy(self.payload["parameters"]["mmn"]),
                                            in_memory=True, default_directory=self.default_directory, parent=self)
        editor.mode_combo.setEnabled(False)
        if self.task_key == "active_training":
            for field in (editor.duration_spin, editor.trial_count_spin, editor.block_spin,
                          editor.qc_enabled, editor.extension_spin, editor.habituation_spin):
                field.setEnabled(False)
        while editor.exec() == QDialog.DialogCode.Accepted:
            try:
                self.payload["parameters"]["mmn"] = editor.protocol()
                break
            except ValueError as exc:
                QMessageBox.warning(editor, "Invalid MMN parameters", str(exc))

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open task parameters", self.saved_path or self.default_directory, "JSON (*.json)")
        if path:
            try:
                payload = load_task_protocol(self.task_key, path)
                self.saved_path = path
                self.set_protocol(payload)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Invalid parameters", str(exc))

    def _save(self, _checked=False, *, save_as=False):
        path = self.saved_path
        if not path or save_as:
            path, _ = QFileDialog.getSaveFileName(self, "Save parameters", os.path.join(self.default_directory, self.task_key + ".json"), "JSON (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            self.saved_path = save_task_protocol(self.task_key, path, self.protocol())
            self.path_label.setText(self.saved_path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save parameters", str(exc))

    def _accept_valid(self):
        try:
            self.protocol()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid parameters", str(exc))
            return
        self.accept()
