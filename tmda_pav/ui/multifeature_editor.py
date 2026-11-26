# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""PySide6 editor for reusable multi-feature MMN protocol files."""

from __future__ import annotations

import os

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from tmda_pav.ui.theme import apply_theme

from tmda_pav.config.multifeature import (
    PARADIGM_SOUND_TYPES,
    SOUND_DEVIANCE_TYPES,
    TIMBRES,
    default_multifeature_protocol,
    load_multifeature_protocol,
    save_multifeature_protocol,
    validate_multifeature_protocol,
)


DEVIANT_COLUMNS = (
    "ID",
    "Label",
    "Intensity dB",
    "Gap ms",
    "Gap onset ms",
    "Pitch semitones",
    "Duration delta ms",
    "Jitter ms",
    "Omission 0/1",
    "Timbre or token WAV",
    "Rhythm delta ms",
)
FEATURE_COLUMNS = {
    "intensity": 2,
    "gap": 3,
    "pitch": 5,
    "duration": 6,
    "jitter": 7,
    "omission": 8,
    "timbre": 9,
    "rhythm": 10,
}


class MultiFeatureProtocolEditor(QDialog):
    """Edit, validate, load, and save one protocol preset."""

    def __init__(self, *, initial_path: str = "", default_directory: str = "", initial_protocol=None, in_memory=False, parent=None):
        super().__init__(parent)
        apply_theme(self)
        self.saved_path = ""
        self.in_memory = in_memory
        self.default_directory = os.path.abspath(
            os.path.expanduser(default_directory or os.getcwd())
        )
        self.setWindowTitle("Multi-feature MMN Protocol")
        self.resize(1280, 850)
        self.setMinimumSize(1000, 700)
        self._build_ui()
        protocol = default_multifeature_protocol()
        if initial_path:
            try:
                protocol = load_multifeature_protocol(initial_path)
                self.saved_path = os.path.abspath(initial_path)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Could Not Load Protocol", str(exc))
        self.set_protocol(initial_protocol if initial_protocol is not None else protocol)

    @staticmethod
    def _float_spin(minimum, maximum, value, suffix="", decimals=1):
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        toolbar = QHBoxLayout()
        title = QLabel("Multi-feature MMN protocol")
        title.setObjectName("dialogTitle")
        toolbar.addWidget(title)
        toolbar.addStretch(1)
        open_button = QPushButton("Open...")
        open_button.clicked.connect(self._open)
        save_button = QPushButton("Save")
        save_button.clicked.connect(self._save)
        save_as_button = QPushButton("Save as...")
        save_as_button.clicked.connect(lambda: self._save(save_as=True))
        toolbar.addWidget(open_button)
        if not self.in_memory:
            toolbar.addWidget(save_button)
            toolbar.addWidget(save_as_button)
        root.addLayout(toolbar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        root.addWidget(scroll, 1)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        identity_group = QGroupBox("Paradigm")
        identity = QGridLayout(identity_group)
        self.name_edit = QLineEdit()
        self.paradigm_combo = QComboBox()
        self.paradigm_combo.addItems(PARADIGM_SOUND_TYPES)
        self.paradigm_combo.currentTextChanged.connect(self._update_sound_types)
        self.sound_combo = QComboBox()
        self.sound_combo.currentTextChanged.connect(self._update_deviance_help)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(("passive", "active"))
        identity.addWidget(QLabel("Protocol name"), 0, 0)
        identity.addWidget(self.name_edit, 0, 1, 1, 3)
        identity.addWidget(QLabel("Paradigm"), 1, 0)
        identity.addWidget(self.paradigm_combo, 1, 1)
        identity.addWidget(QLabel("Sound type"), 1, 2)
        identity.addWidget(self.sound_combo, 1, 3)
        identity.addWidget(QLabel("Mode"), 2, 0)
        identity.addWidget(self.mode_combo, 2, 1)
        self.deviance_help = QLabel("")
        self.deviance_help.setWordWrap(True)
        identity.addWidget(self.deviance_help, 2, 2, 1, 2)
        layout.addWidget(identity_group)

        timing_group = QGroupBox("Timing and rapid QC")
        timing = QGridLayout(timing_group)
        self.duration_spin = self._float_spin(10, 7200, 900, " s", 0)
        self.soa_spin = self._float_spin(100, 5000, 600, " ms", 0)
        self.block_spin = self._float_spin(10, 1800, 300, " s", 0)
        self.habituation_spin = QSpinBox()
        self.habituation_spin.setRange(0, 100)
        self.habituation_spin.setValue(10)
        self.trial_count_spin = QSpinBox()
        self.trial_count_spin.setRange(0, 1000000)
        self.trial_count_spin.setSpecialValueText("Use duration")
        self.seed_edit = QLineEdit()
        self.seed_edit.setPlaceholderText("Random seed (optional)")
        self.qc_enabled = QCheckBox("Run rapid QC after the initial recording")
        self.qc_enabled.setChecked(True)
        self.extension_spin = self._float_spin(10, 1800, 180, " s", 0)
        self.sme_spin = self._float_spin(0.01, 20, 0.5, " uV", 2)
        self.minimum_pairs_spin = QSpinBox()
        self.minimum_pairs_spin.setRange(2, 1000)
        self.minimum_pairs_spin.setValue(10)
        self.window_start_spin = self._float_spin(0, 1000, 100, " ms", 0)
        self.window_end_spin = self._float_spin(1, 1000, 250, " ms", 0)
        fields = (
            ("Initial duration", self.duration_spin),
            ("Stimulus onset interval", self.soa_spin),
            ("Break interval", self.block_spin),
            ("Habituation standards per block", self.habituation_spin),
            ("Extension duration", self.extension_spin),
            ("SME precision criterion", self.sme_spin),
            ("Minimum clean trials / deviant", self.minimum_pairs_spin),
            ("MMN window start", self.window_start_spin),
            ("MMN window end", self.window_end_spin),
        )
        for index, (label, widget) in enumerate(fields):
            row, column = divmod(index, 2)
            timing.addWidget(QLabel(label), row, column * 2)
            timing.addWidget(widget, row, column * 2 + 1)
        timing.addWidget(self.qc_enabled, 5, 0, 1, 4)
        timing.addWidget(QLabel("Trial count (overrides duration)"), 6, 0)
        timing.addWidget(self.trial_count_spin, 6, 1)
        timing.addWidget(QLabel("Random seed"), 6, 2)
        timing.addWidget(self.seed_edit, 6, 3)
        layout.addWidget(timing_group)

        standard_group = QGroupBox("Standard sound")
        standard = QGridLayout(standard_group)
        self.standard_duration_spin = self._float_spin(10, 5000, 200, " ms", 1)
        self.pitch_spin = self._float_spin(20, 20000, 1000, " Hz", 1)
        self.bandwidth_spin = self._float_spin(1, 10000, 300, " Hz", 1)
        self.noise_combo = QComboBox()
        self.noise_combo.addItems(("pink", "white"))
        self.timbre_combo = QComboBox()
        self.timbre_combo.addItems(TIMBRES)
        self.note_edit = QLineEdit("A4")
        self.rms_spin = self._float_spin(0.001, 0.7, 0.2, " RMS", 3)
        self.ramp_spin = self._float_spin(0, 100, 2, " ms", 1)
        self.token_edit = QLineEdit()
        token_button = QPushButton("Choose WAV...")
        token_button.clicked.connect(self._choose_token)
        standard_fields = (
            ("Duration", self.standard_duration_spin),
            ("Pitch / center frequency", self.pitch_spin),
            ("Narrow-band width", self.bandwidth_spin),
            ("Noise color", self.noise_combo),
            ("Timbre", self.timbre_combo),
            ("Music note", self.note_edit),
            ("Pre-deviance target RMS", self.rms_spin),
            ("Outer ramp", self.ramp_spin),
        )
        for index, (label, widget) in enumerate(standard_fields):
            row, column = divmod(index, 2)
            standard.addWidget(QLabel(label), row, column * 2)
            standard.addWidget(widget, row, column * 2 + 1)
        standard.addWidget(QLabel("Speech token"), 4, 0)
        standard.addWidget(self.token_edit, 4, 1, 1, 2)
        standard.addWidget(token_button, 4, 3)
        layout.addWidget(standard_group)

        probability_group = QGroupBox("Pseudo-randomization")
        probability_layout = QVBoxLayout(probability_group)
        probability_layout.addWidget(QLabel(
            "Define the percentage chance of each number of standards before a deviant. "
            "Percentages must total 100%."
        ))
        self.probability_table = QTableWidget(0, 2)
        self.probability_table.setHorizontalHeaderLabels(("Standards before deviant", "Chance %"))
        self.probability_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        probability_layout.addWidget(self.probability_table)
        probability_buttons = QHBoxLayout()
        add_probability = QPushButton("Add run length")
        add_probability.clicked.connect(lambda: self._add_probability_row(1, 0))
        remove_probability = QPushButton("Remove selected")
        remove_probability.clicked.connect(lambda: self._remove_selected(self.probability_table))
        probability_buttons.addWidget(add_probability)
        probability_buttons.addWidget(remove_probability)
        probability_buttons.addStretch(1)
        probability_layout.addLayout(probability_buttons)
        layout.addWidget(probability_group)

        deviant_group = QGroupBox("Deviant stimuli")
        deviant_layout = QVBoxLayout(deviant_group)
        deviant_note = QLabel(
            "One row is one deviant. Enter values in several feature columns to combine "
            "deviances. Zero or blank means that feature is unchanged."
        )
        deviant_note.setWordWrap(True)
        deviant_layout.addWidget(deviant_note)
        self.deviant_table = QTableWidget(0, len(DEVIANT_COLUMNS))
        self.deviant_table.setHorizontalHeaderLabels(DEVIANT_COLUMNS)
        self.deviant_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.deviant_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.deviant_table.setMinimumHeight(260)
        deviant_layout.addWidget(self.deviant_table)
        deviant_buttons = QHBoxLayout()
        add_deviant = QPushButton("Add deviant")
        add_deviant.clicked.connect(lambda: self._add_deviant_row())
        remove_deviant = QPushButton("Remove selected")
        remove_deviant.clicked.connect(lambda: self._remove_selected(self.deviant_table))
        deviant_buttons.addWidget(add_deviant)
        deviant_buttons.addWidget(remove_deviant)
        deviant_buttons.addStretch(1)
        deviant_layout.addLayout(deviant_buttons)
        layout.addWidget(deviant_group)

        footer = QHBoxLayout()
        self.path_label = QLabel("Unsaved protocol")
        self.path_label.setWordWrap(True)
        footer.addWidget(self.path_label, 1)
        close_button = QPushButton("Use parameters" if self.in_memory else "Close")
        close_button.clicked.connect(self.accept)
        footer.addWidget(close_button)
        if self.in_memory:
            cancel_button = QPushButton("Cancel")
            cancel_button.clicked.connect(self.reject)
            footer.addWidget(cancel_button)
        root.addLayout(footer)

    def _update_sound_types(self):
        current = self.sound_combo.currentText()
        self.sound_combo.clear()
        self.sound_combo.addItems(PARADIGM_SOUND_TYPES[self.paradigm_combo.currentText()])
        index = self.sound_combo.findText(current)
        if index >= 0:
            self.sound_combo.setCurrentIndex(index)
        self._update_deviance_help()

    def _update_deviance_help(self):
        sound_type = self.sound_combo.currentText()
        available = SOUND_DEVIANCE_TYPES.get(sound_type, ())
        self.deviance_help.setText(
            "Available deviances: " + ", ".join(available) if available else ""
        )
        for feature, column in FEATURE_COLUMNS.items():
            self.deviant_table.setColumnHidden(column, feature not in available)
        self.deviant_table.setColumnHidden(4, "gap" not in available)
        self.pitch_spin.setEnabled(sound_type in {"narrowband_noise", "tones"})
        self.bandwidth_spin.setEnabled(sound_type == "narrowband_noise")
        self.noise_combo.setEnabled(sound_type in {"broadband_noise", "narrowband_noise"})
        self.timbre_combo.setEnabled(sound_type in {"tones", "music_notes"})
        self.note_edit.setEnabled(sound_type == "music_notes")
        self.token_edit.setEnabled(sound_type == "speech_tokens")

    def _choose_token(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose speech-token WAV", self.default_directory, "WAV files (*.wav)"
        )
        if path:
            self.token_edit.setText(path)

    @staticmethod
    def _remove_selected(table):
        rows = sorted({index.row() for index in table.selectedIndexes()}, reverse=True)
        for row in rows:
            table.removeRow(row)

    @staticmethod
    def _item_text(table, row, column, default=""):
        item = table.item(row, column)
        return item.text().strip() if item is not None else default

    def _add_probability_row(self, length, percentage):
        row = self.probability_table.rowCount()
        self.probability_table.insertRow(row)
        self.probability_table.setItem(row, 0, QTableWidgetItem(str(length)))
        self.probability_table.setItem(row, 1, QTableWidgetItem(f"{float(percentage):g}"))

    def _add_deviant_row(self, deviant=None):
        deviant = deviant or {"id": f"deviant_{self.deviant_table.rowCount() + 1}", "label": "", "features": {}}
        features = deviant.get("features", {})
        timbre = features.get("timbre", {})
        values = (
            deviant.get("id", ""),
            deviant.get("label", ""),
            features.get("intensity", {}).get("delta_db", 0),
            features.get("gap", {}).get("duration_ms", 0),
            features.get("gap", {}).get("onset_ms", 0),
            features.get("pitch", {}).get("semitones", 0),
            features.get("duration", {}).get("delta_ms", 0),
            features.get("jitter", {}).get("offset_ms", 0),
            1 if features.get("omission", {}).get("enabled") else 0,
            timbre.get("token_path", timbre.get("value", "")),
            features.get("rhythm", {}).get("soa_delta_ms", 0),
        )
        row = self.deviant_table.rowCount()
        self.deviant_table.insertRow(row)
        for column, value in enumerate(values):
            self.deviant_table.setItem(row, column, QTableWidgetItem(str(value)))

    def protocol(self) -> dict:
        probabilities = {}
        for row in range(self.probability_table.rowCount()):
            probabilities[self._item_text(self.probability_table, row, 0)] = float(
                self._item_text(self.probability_table, row, 1, "0")
            )
        deviants = []
        for row in range(self.deviant_table.rowCount()):
            features = {}
            numeric_columns = {
                "intensity": (2, "delta_db"),
                "gap": (3, "duration_ms"),
                "pitch": (5, "semitones"),
                "duration": (6, "delta_ms"),
                "jitter": (7, "offset_ms"),
                "rhythm": (10, "soa_delta_ms"),
            }
            for feature, (column, key) in numeric_columns.items():
                value = float(self._item_text(self.deviant_table, row, column, "0") or 0)
                if value:
                    features[feature] = {key: value}
            if "gap" in features:
                default_onset = float(self.standard_duration_spin.value()) / 2.0
                features["gap"]["onset_ms"] = float(
                    self._item_text(self.deviant_table, row, 4, str(default_onset))
                    or default_onset
                )
            omission = self._item_text(self.deviant_table, row, 8, "0").lower()
            if omission in {"1", "yes", "true", "on"}:
                features["omission"] = {"enabled": True}
            timbre = self._item_text(self.deviant_table, row, 9)
            if timbre:
                if self.sound_combo.currentText() == "speech_tokens":
                    features["timbre"] = {"token_path": timbre}
                else:
                    features["timbre"] = {"value": timbre}
            deviants.append({
                "id": self._item_text(self.deviant_table, row, 0),
                "label": self._item_text(self.deviant_table, row, 1),
                "features": features,
            })
        return validate_multifeature_protocol({
            "schema_version": 1,
            "name": self.name_edit.text(),
            "paradigm": self.paradigm_combo.currentText(),
            "sound_type": self.sound_combo.currentText(),
            "task_mode": self.mode_combo.currentText(),
            "duration_sec": self.duration_spin.value(),
            "trial_count": self.trial_count_spin.value(),
            "random_seed": int(self.seed_edit.text()) if self.seed_edit.text().strip() else None,
            "soa_ms": self.soa_spin.value(),
            "block_duration_sec": self.block_spin.value(),
            "habituation_standards": self.habituation_spin.value(),
            "standard": {
                "duration_ms": self.standard_duration_spin.value(),
                "pitch_hz": self.pitch_spin.value(),
                "bandwidth_hz": self.bandwidth_spin.value(),
                "noise_color": self.noise_combo.currentText(),
                "timbre": self.timbre_combo.currentText(),
                "token_path": self.token_edit.text(),
                "music_note": self.note_edit.text(),
                "target_rms": self.rms_spin.value(),
                "outer_ramp_ms": self.ramp_spin.value(),
            },
            "standard_run_probabilities": probabilities,
            "deviants": deviants,
            "rapid_qc": {
                "enabled": self.qc_enabled.isChecked(),
                "extension_sec": self.extension_spin.value(),
                "measurement_window_ms": [
                    self.window_start_spin.value(), self.window_end_spin.value()
                ],
                "sme_criterion_uV": self.sme_spin.value(),
                "minimum_clean_pairs_per_deviant": self.minimum_pairs_spin.value(),
            },
        }, source_dir=os.path.dirname(self.saved_path) if self.saved_path else self.default_directory)

    def set_protocol(self, protocol):
        self.name_edit.setText(protocol["name"])
        self.paradigm_combo.setCurrentText(protocol["paradigm"])
        self._update_sound_types()
        self.sound_combo.setCurrentText(protocol["sound_type"])
        self.mode_combo.setCurrentText(protocol["task_mode"])
        self.duration_spin.setValue(protocol["duration_sec"])
        self.trial_count_spin.setValue(int(protocol.get("trial_count", 0)))
        self.seed_edit.setText(str(protocol["random_seed"]) if protocol.get("random_seed") is not None else "")
        self.soa_spin.setValue(protocol["soa_ms"])
        self.block_spin.setValue(protocol["block_duration_sec"])
        self.habituation_spin.setValue(protocol["habituation_standards"])
        standard = protocol["standard"]
        self.standard_duration_spin.setValue(standard["duration_ms"])
        self.pitch_spin.setValue(standard["pitch_hz"])
        self.bandwidth_spin.setValue(standard["bandwidth_hz"])
        self.noise_combo.setCurrentText(standard["noise_color"])
        self.timbre_combo.setCurrentText(standard["timbre"])
        self.token_edit.setText(standard["token_path"])
        self.note_edit.setText(standard["music_note"])
        self.rms_spin.setValue(standard["target_rms"])
        self.ramp_spin.setValue(standard["outer_ramp_ms"])
        self.probability_table.setRowCount(0)
        for length, percentage in protocol["standard_run_probabilities"].items():
            self._add_probability_row(length, percentage)
        self.deviant_table.setRowCount(0)
        for deviant in protocol["deviants"]:
            self._add_deviant_row(deviant)
        qc = protocol["rapid_qc"]
        self.qc_enabled.setChecked(qc["enabled"])
        self.extension_spin.setValue(qc["extension_sec"])
        self.sme_spin.setValue(qc["sme_criterion_uV"])
        self.minimum_pairs_spin.setValue(qc["minimum_clean_pairs_per_deviant"])
        self.window_start_spin.setValue(qc["measurement_window_ms"][0])
        self.window_end_spin.setValue(qc["measurement_window_ms"][1])
        self.path_label.setText(self.saved_path or "Unsaved protocol")

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open multi-feature protocol", self.default_directory, "JSON (*.json)"
        )
        if not path:
            return
        try:
            protocol = load_multifeature_protocol(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid Protocol", str(exc))
            return
        self.saved_path = path
        self.set_protocol(protocol)

    def _save(self, _checked=False, *, save_as=False):
        path = self.saved_path
        if save_as or not path:
            suggested = os.path.join(self.default_directory, "multifeature_protocol.json")
            path, _ = QFileDialog.getSaveFileName(
                self, "Save multi-feature protocol", suggested, "JSON (*.json)"
            )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            save_multifeature_protocol(path, self.protocol())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Save Protocol", str(exc))
            return
        self.saved_path = path
        self.path_label.setText(path)
        QMessageBox.information(self, "Protocol Saved", path)
