# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Edit electrode assignments in fixed physical Portiloop input order."""

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QGroupBox,
    QLabel, QLineEdit, QMessageBox, QStyle, QToolButton, QVBoxLayout,
)
from tmda_pav.ui.theme import apply_theme

from tmda_pav.config.montage import (
    BIAS_LOCATION, CHANNEL_NAMES, CHANNEL_TYPES, HARDWARE_REFERENCE,
    VALID_CHANNEL_TYPES, validate_channel_map,
    reference_electrode,
)


class MontageEditor(QDialog):
    def __init__(self, current, parent=None):
        super().__init__(parent)
        apply_theme(self)
        self.setWindowTitle("EEG Montage")
        self.resize(540, 450)
        self.mapping = None
        layout = QVBoxLayout(self)
        self.use_console_mapping = QCheckBox("Use one mapping for all EEG tasks")
        self.use_console_mapping.setChecked(True)
        layout.addWidget(self.use_console_mapping)

        inputs = QGroupBox("Physical Portiloop inputs (LSL order)")
        grid = QGridLayout(inputs)
        for column, text in enumerate(("Input", "Electrode", "Signal type", "Move assignment")):
            grid.addWidget(QLabel(text), 0, column, 1, 2 if column == 3 else 1)
        grid.setColumnStretch(1, 1)
        self.names, self.types = [], []
        for index, (name, kind) in enumerate(zip(current["channel_names"], current["channel_types"])):
            slot = f"CH{index + 1}"
            row = index + 1
            grid.addWidget(QLabel(slot), row, 0)
            field = QLineEdit(name)
            field.setAccessibleName(f"{slot} electrode")
            self.names.append(field)
            grid.addWidget(field, row, 1)
            combo = QComboBox()
            combo.addItems(VALID_CHANNEL_TYPES)
            combo.setCurrentText(kind)
            combo.setAccessibleName(f"{slot} signal type")
            self.types.append(combo)
            grid.addWidget(combo, row, 2)
            for column, offset, icon in (
                (3, -1, QStyle.StandardPixmap.SP_ArrowUp),
                (4, 1, QStyle.StandardPixmap.SP_ArrowDown),
            ):
                target = index + offset
                button = QToolButton()
                button.setIcon(self.style().standardIcon(icon))
                description = f"Swap CH{row} and CH{target + 1} assignments"
                button.setToolTip(description)
                button.setAccessibleName(description)
                button.setEnabled(0 <= target < len(CHANNEL_NAMES))
                button.clicked.connect(lambda checked=False, a=index, b=target: self.swap(a, b))
                grid.addWidget(button, row, column)
        self.use_console_mapping.toggled.connect(inputs.setEnabled)
        layout.addWidget(inputs)
        reference_row = QGridLayout()
        self.reference = QLineEdit(reference_electrode(current.get("hardware_reference", HARDWARE_REFERENCE)))
        self.reference.setToolTip("Physical REF connection, not a recorded input and not a software rereference. Saved into new EEG recordings.")
        reference_row.addWidget(QLabel("Hardware REF electrode"), 0, 0)
        reference_row.addWidget(self.reference, 0, 1)
        reference_row.addWidget(QLabel(f"BIAS: {BIAS_LOCATION}"), 1, 0, 1, 2)
        self.use_console_mapping.toggled.connect(self.reference.setEnabled)
        layout.addLayout(reference_row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        reset = buttons.addButton("Restore default inputs", QDialogButtonBox.ButtonRole.ResetRole)
        reset.clicked.connect(self.restore_defaults)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def swap(self, first, second):
        if not 0 <= second < len(self.names):
            return
        name, kind = self.names[first].text(), self.types[first].currentText()
        self.names[first].setText(self.names[second].text())
        self.types[first].setCurrentText(self.types[second].currentText())
        self.names[second].setText(name)
        self.types[second].setCurrentText(kind)

    def restore_defaults(self):
        self.use_console_mapping.setChecked(True)
        self.reference.setText(reference_electrode(HARDWARE_REFERENCE))
        for index, (name, kind) in enumerate(zip(CHANNEL_NAMES, CHANNEL_TYPES)):
            self.names[index].setText(name)
            self.types[index].setCurrentText(kind)

    def save(self):
        if self.use_console_mapping.isChecked():
            try:
                self.mapping = validate_channel_map({
                    "channel_names": [field.text() for field in self.names],
                    "channel_types": [field.currentText() for field in self.types],
                })
                reference = reference_electrode(self.reference.text())
                if reference.casefold() in {name.casefold() for name in self.mapping["channel_names"]}:
                    raise ValueError("Hardware REF is not a recorded input. Update the input labels to match the physical wiring.")
                if reference != reference_electrode(HARDWARE_REFERENCE):
                    self.mapping["hardware_reference"] = reference
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid Montage", str(exc))
                return
        else:
            self.mapping = None
        self.accept()
