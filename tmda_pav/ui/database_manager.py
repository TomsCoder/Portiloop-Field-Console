# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""PySide database manager for correcting one task recording's identity."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from tmda_pav.ui.theme import apply_theme

from tmda_pav.config.database import IDRegistry
from tmda_pav.config.database_management import (
    RelocationPlan,
    inspect_recording_folder,
    plan_recording_relocation,
    relocate_recording,
)


class DatabaseManagerDialog(QDialog):
    """Preview and apply a collision-checked task-run relocation."""

    def __init__(
        self,
        database_dir: str,
        registry: IDRegistry,
        parent=None,
    ):
        super().__init__(parent)
        apply_theme(self)
        self.database_dir = os.path.abspath(database_dir)
        self.registry = registry
        self.source_path = ""
        self.plan: RelocationPlan | None = None
        self.changed = False
        self.setWindowTitle("Database Management")
        self.resize(860, 620)
        self.setMinimumSize(720, 520)
        self.setModal(True)
        self._build_ui()

    @staticmethod
    def _editable_combo(values) -> QComboBox:
        combo = QComboBox()
        combo.setEditable(True)
        combo.addItems(list(values))
        combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        return combo

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        title = QLabel("Correct Recording Identity")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        explanation = QLabel(
            "Select one task-run folder. The recording can be moved to another "
            "Environment, Subject, or Session and its optional suffix can be corrected. "
            "Task type, iteration, and recording date are preserved."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        source_group = QGroupBox("Recording folder")
        source_layout = QGridLayout(source_group)
        self.source_edit = QLineEdit()
        self.source_edit.setReadOnly(True)
        self.source_edit.setPlaceholderText("Select a folder such as activemmn_post_002_2026-09-27")
        source_layout.addWidget(self.source_edit, 0, 0)
        browse_button = QPushButton("Select...")
        browse_button.clicked.connect(self._select_folder)
        source_layout.addWidget(browse_button, 0, 1)
        self.source_summary = QLabel("No recording selected.")
        self.source_summary.setObjectName("mutedLabel")
        self.source_summary.setWordWrap(True)
        source_layout.addWidget(self.source_summary, 1, 0, 1, 2)
        layout.addWidget(source_group)

        destination_group = QGroupBox("Corrected identity")
        form = QFormLayout(destination_group)
        self.environment_combo = self._editable_combo(self.registry.environments())
        self.subject_combo = self._editable_combo(self.registry.subjects())
        self.session_combo = self._editable_combo(self.registry.sessions())
        self.suffix_combo = self._editable_combo(["", *self.registry.suffixes()])
        form.addRow("Environment ID", self.environment_combo)
        form.addRow("Subject ID", self.subject_combo)
        form.addRow("Session ID", self.session_combo)
        form.addRow("Save suffix", self.suffix_combo)
        self.fixed_fields = QLabel("Task, iteration, and date will appear after selection.")
        self.fixed_fields.setObjectName("mutedLabel")
        self.fixed_fields.setWordWrap(True)
        form.addRow("Preserved", self.fixed_fields)
        layout.addWidget(destination_group)

        for combo in (
            self.environment_combo,
            self.subject_combo,
            self.session_combo,
            self.suffix_combo,
        ):
            combo.currentTextChanged.connect(self._refresh_preview)
            if combo.lineEdit() is not None:
                combo.lineEdit().textChanged.connect(self._refresh_preview)

        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        self.destination_label = QLabel("Select a recording to preview its destination.")
        self.destination_label.setWordWrap(True)
        self.destination_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        preview_layout.addWidget(self.destination_label)
        warning = QLabel(
            "This moves only the selected task run. Subject-level SL calibration, "
            "environment baselines, laptop calibration, and existing analysis derivatives "
            "are not moved. Scientific samples and existing FIF descriptive headers are "
            "not rewritten. Regenerate derivatives after correcting a recording."
        )
        warning.setObjectName("mutedLabel")
        warning.setWordWrap(True)
        preview_layout.addWidget(warning)
        layout.addWidget(preview_group)
        layout.addStretch(1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        self.apply_button = QPushButton("Apply changes")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self._apply)
        buttons.addButton(self.apply_button, QDialogButtonBox.ButtonRole.AcceptRole)
        layout.addWidget(buttons)

    def _select_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select a task recording folder",
            self.source_path or self.database_dir,
        )
        if not selected:
            return
        try:
            recording = inspect_recording_folder(self.database_dir, selected)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid Recording Folder", str(exc))
            return
        self.source_path = recording.path
        self.source_edit.setText(recording.path)
        self.source_summary.setText(
            f"{recording.task_key} | status {recording.status} | "
            f"{recording.environment_id} / {recording.subject_id} / "
            f"{recording.session_id} / {recording.run_name}"
        )
        combos_and_values = (
            (self.environment_combo, recording.environment_id),
            (self.subject_combo, recording.subject_id),
            (self.session_combo, recording.session_id),
            (self.suffix_combo, recording.suffix),
        )
        for combo, value in combos_and_values:
            combo.blockSignals(True)
            combo.setCurrentText(value)
            combo.blockSignals(False)
        self.fixed_fields.setText(
            f"Task {recording.task_key}; iteration {recording.iteration:03d}; "
            f"date {recording.run_date}"
        )
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        self.plan = None
        self.apply_button.setEnabled(False)
        if not self.source_path:
            return
        try:
            plan = plan_recording_relocation(
                self.database_dir,
                self.source_path,
                environment_id=self.environment_combo.currentText(),
                subject_id=self.subject_combo.currentText(),
                session_id=self.session_combo.currentText(),
                suffix=self.suffix_combo.currentText(),
            )
        except (OSError, ValueError) as exc:
            self.destination_label.setText(f"Cannot apply: {exc}")
            return
        self.plan = plan
        if not plan.changed:
            self.destination_label.setText("No changes entered.")
            return
        self.destination_label.setText(plan.destination_path)
        self.apply_button.setEnabled(True)

    def _apply(self) -> None:
        if self.plan is None:
            return
        answer = QMessageBox.question(
            self,
            "Move Recording?",
            "Move this recording and update its identity metadata?\n\n"
            f"From:\n{self.plan.source.path}\n\n"
            f"To:\n{self.plan.destination_path}\n\n"
            "The destination must not already exist.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.plan.source.status == "in_progress":
            active_answer = QMessageBox.warning(
                self,
                "Recording Marked In Progress",
                "This recording is marked in progress. Moving it while another process "
                "is writing would corrupt the recording. Continue only if the task is "
                "definitely no longer running.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if active_answer != QMessageBox.StandardButton.Yes:
                return
        try:
            result = relocate_recording(self.plan)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Move Recording", str(exc))
            return
        self.changed = True
        details = (
            f"Recording moved to:\n{result.destination_path}\n\n"
            f"Renamed artifacts: {result.renamed_paths}\n"
            f"Updated JSON files: {result.updated_json_files}\n"
            f"Updated SQLite files: {result.updated_sqlite_files}"
        )
        if result.warnings:
            details += "\n\nWarnings:\n" + "\n".join(result.warnings)
            QMessageBox.warning(self, "Recording Moved With Warnings", details)
        else:
            QMessageBox.information(self, "Recording Moved", details)
        self.accept()
